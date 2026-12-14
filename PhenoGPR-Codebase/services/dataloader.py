import os
import re
import warnings
from collections import Counter
import numpy as np
import torch
import pandas as pd
from scipy.ndimage import convolve, distance_transform_cdt
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm


def patient_id(path):
    # "IN Brain-0004(a)" and "IN Brain-0004(b)" are slides of the same patient.
    # Works on paths and bare slide names (Path.stem would cut names containing dots).
    name = Path(path).name.strip()
    if name.lower().endswith(".pth"):
        name = name[:-4]
    return re.sub(r"\([^)]*\)$", "", name).strip()


def parse_coordinates(patch_names):
    # Patch names are "x_y.png" in level-0 pixels.
    return torch.from_numpy(np.array([n.rsplit(".", 1)[0].split("_")[-2:] for n in patch_names], dtype=np.float32))


def cap_patches(coordinates, patch_size, max_instances):
    """Indices of the max_instances patches deepest inside the tissue, or None if the slide has no more.

    The tissue is peeled from its border inwards: depth is the chessboard distance (in patches) to the
    nearest empty grid cell. Within a ring, patches with fewer of their 8 neighbours present go first
    (corners, spurs, thin strips, specks: partly blank, crushed or folded), then a fixed random order.
    """
    n = len(coordinates)
    if not max_instances or n <= max_instances:
        return None
    grid = (coordinates // patch_size).long().numpy()
    grid -= grid.min(0) - 1  # one empty cell of padding on every side
    occupied = np.zeros(grid.max(0) + 2, dtype=np.uint8)
    occupied[grid[:, 0], grid[:, 1]] = 1
    depth = distance_transform_cdt(occupied, metric="chessboard")[grid[:, 0], grid[:, 1]]
    neighbours = convolve(occupied, np.ones((3, 3), np.uint8), mode="constant")[grid[:, 0], grid[:, 1]]
    tie = np.random.default_rng(0).random(n)
    order = np.lexsort((tie, -neighbours.astype(int), -depth.astype(int)))  # last key sorts first
    return torch.from_numpy(np.sort(order[:max_instances]))


def load_proteins(path, coordinates, columns):
    """The slide's GigaTIME-flash protein values [N, len(columns)] (gigatime-channel-summary.py output, [N, 42]:
    0-20 mean over cells of the mean channels, 21-41 max over cells of the max channels), in the order of the
    GigaPath-flash patches `coordinates` [N, 2] (matched by coordinates; every patch must be present)."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    theirs = (data["coordinates"] if "coordinates" in data else parse_coordinates(data["patch_names"])).long()
    keys = lambda c: c[:, 0] * (1 << 32) + c[:, 1]
    order = torch.argsort(keys(theirs))
    sorted_keys = keys(theirs)[order]
    wanted = keys(coordinates.long())
    position = torch.searchsorted(sorted_keys, wanted).clamp_max(len(sorted_keys) - 1)
    if not torch.equal(sorted_keys[position], wanted):
        raise ValueError(f"{path}: GigaTIME patches do not cover every GigaPath-flash patch")
    return data["embeddings"][order[position]][:, columns].float()


class SlideDataset(Dataset):
    """[(embedding_path, label)] -> slide dict, capped at max_instances patches (cap_patches; 0 = all).

    gigatime_path: each patch's GigaTIME protein values (load_proteins, columns `protein_columns`) are appended to
    its GigaPath-flash embedding: embeddings [N, 384 + proteins] (pheno_gpr splits them again).

    preload=True keeps every slide in memory (embeddings as float16) after its first read, so later
    epochs skip the disk. It needs num_workers=0 (worker processes would each hold their own copy).
    """

    _memory = {}

    def __init__(self, datapoints, preload=False, patch_size=256, max_instances=0, gigatime_path=None,
                 protein_columns=(0, 21)):
        self.datapoints = datapoints
        self.gigatime_path = gigatime_path
        self.protein_columns = slice(*protein_columns)
        self.preload = preload
        self.patch_size = patch_size
        self.max_instances = max_instances

    def __len__(self):
        return len(self.datapoints)

    def __getitem__(self, idx):
        path, label = self.datapoints[idx]
        if self.preload and path in self._memory:
            embeddings, coordinates = self._memory[path]
            embeddings = embeddings.float()
        else:
            data = torch.load(path, map_location="cpu", weights_only=True)
            coordinates = data["coordinates"] if "coordinates" in data else parse_coordinates(data["patch_names"])
            embeddings, coordinates = data["embeddings"].float(), coordinates.float()
            if len(embeddings) == 0 or coordinates.shape != (len(embeddings), 2):
                raise ValueError(f"{path}: expected nonempty embeddings with one (x, y) per patch")
            if self.gigatime_path:
                proteins = load_proteins(Path(self.gigatime_path) / Path(path).name, coordinates, self.protein_columns)
                embeddings = torch.cat([embeddings, proteins], 1)
            keep = cap_patches(coordinates, self.patch_size, self.max_instances)
            if keep is not None:
                embeddings, coordinates = embeddings[keep], coordinates[keep]
            if self.preload:
                self._memory[path] = (embeddings.half(), coordinates)
        slide = {"embeddings": embeddings, "coordinates": coordinates, "slide_name": Path(path).stem}
        return slide, torch.tensor(label, dtype=torch.float32)


class _SlideMoments(Dataset):
    """Per slide: sum of its patch embeddings, sum of squares (float64) and patch count. Computed in the
    DataLoader workers; only small tensors return."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x = self.dataset[idx][0]["embeddings"].double()
        return x.sum(0), (x * x).sum(0), len(x)


def training_statistics(dataset, num_workers=4, cache=None):
    """Per-dimension mean and std over every patch of these (training) slides. One parallel pass over
    the slides; cache ({path: per-slide moments}) lets later folds reuse slides already read."""
    cache = {} if cache is None else cache
    missing = [i for i, (path, _) in enumerate(dataset.datapoints) if path not in cache]
    if missing:
        loader = DataLoader(torch.utils.data.Subset(_SlideMoments(dataset), missing), batch_size=None,
                            num_workers=num_workers, **(dict(multiprocessing_context="spawn") if num_workers else {}))
        for i, moments in zip(missing, tqdm(loader, desc="Training-slide statistics", total=len(missing))):
            cache[dataset.datapoints[i][0]] = moments
    total = total_sq = 0
    count = 0
    for path, _ in dataset.datapoints:
        slide_sum, slide_sq, n = cache[path]
        total, total_sq, count = total + slide_sum, total_sq + slide_sq, count + int(n)
    mean = total / count
    std = (total_sq / count - mean * mean).clamp_min(0).sqrt()
    return mean.float(), std.float()


def protein_thresholds(dataset, mean, std, in_dim=384, quantile=0.9, patches=3000, seed=0):
    """b_k of pheno_gpr: per protein, the `quantile` of the standardised GigaTIME values over `patches` random
    patches of every slide of dataset (the fold's training slides; only the small GigaTIME summaries are read).
    -> [proteins]."""
    generator = torch.Generator().manual_seed(seed)
    sample = []
    for path, _ in tqdm(dataset.datapoints, desc="Protein thresholds"):
        data = torch.load(Path(dataset.gigatime_path) / Path(path).name, map_location="cpu", weights_only=True)
        x = data["embeddings"][:, dataset.protein_columns].float()
        sample.append(x[torch.randperm(len(x), generator=generator)[:patches]])
    z = (torch.cat(sample) - mean[in_dim:]) / std[in_dim:].clamp_min(1e-4)
    return torch.from_numpy(np.quantile(z.numpy(), quantile, axis=0)).float()


def holdout_fold(paths, labels, seed):
    """Indices of one of 5 patient groups (about 20%), stratified by label."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    _, held = next(splitter.split(paths, [labels[Path(p).stem] for p in paths], [patient_id(p) for p in paths]))
    return held


def make_folds(paths, labels, n_folds=5, seed=42, test=None, trials=200):
    """make_folds_once for `trials` seeds (seed * 1000 + t), keeping the split whose worst part (test or a
    fold) is closest to the overall distribution of `labels` (total variation distance between that part's
    and all slides' label frequencies). StratifiedGroupKFold only balances roughly when it must keep
    patients together, and with the IDH1R132H / ATRX / p53 combination as label one arrangement can be far
    off (one seed gave test 25% and a fold 48% p53-positive)."""
    names = [Path(p).stem for p in paths]
    overall = pd.Series([labels[n] for n in names]).value_counts(normalize=True)

    def worst(folds):
        parts = pd.Series([labels[n] for n in names]).groupby(folds.fold.values)
        return max(0.5 * p.value_counts(normalize=True).reindex(overall.index, fill_value=0).sub(overall).abs().sum()
                   for _, p in parts)

    # some IDH1/ATRX/p53 combinations have fewer slides than n_folds; StratifiedGroupKFold warns about it on
    # every trial, but those slides are still placed (just not in every fold), so the warning is silenced
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class", category=UserWarning)
        candidates = [make_folds_once(paths, labels, n_folds, seed * 1000 + t, test) for t in range(trials)]
    return min(candidates, key=worst)


def make_folds_once(paths, labels, n_folds=5, seed=42, test=None):
    """fold per slide: -1 = test, 0..n_folds-1 = cross-validation fold. Test is the slide names in `test`,
    or 20% of patients; the rest are split into n_folds folds, stratified by label, grouped by patient."""
    names = [Path(p).stem for p in paths]
    if test is None:
        test = {names[i] for i in holdout_fold(paths, labels, seed)}
    fold = np.full(len(paths), -1)
    dev = [i for i, name in enumerate(names) if name not in test]
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    groups = [patient_id(paths[i]) for i in dev]
    for k, (_, held) in enumerate(splitter.split(dev, [labels[names[i]] for i in dev], groups)):
        fold[np.array(dev)[held]] = k
    return pd.DataFrame({"embedding_path": [Path(p).name for p in paths], "fold": fold})  # file names: portable


def read_labels(gt_csv_path, biomarker):
    """{slide name: 0/1}. Missing or invalid labels and conflicting labels within a patient are errors."""
    gt = pd.read_csv(gt_csv_path, dtype={"Case Number": str})
    cases = gt["Case Number"].str.strip()
    values = pd.to_numeric(gt[biomarker], errors="coerce")
    if cases.duplicated().any():
        raise ValueError("Duplicate slide names in the ground truth")
    if not values.isin([0, 1]).all():
        raise ValueError(f"{biomarker}: every label must be 0 or 1")
    labels = dict(zip(cases, values.astype(int)))
    by_patient = {}
    for slide, label in labels.items():
        if by_patient.setdefault(patient_id(slide), label) != label:
            raise ValueError(f"Conflicting labels for patient {patient_id(slide)}")
    return labels


def validate_folds(folds, labels, data_path):
    """Every slide labelled and present, no patient in two folds (or fold and test), both classes in each."""
    names = folds.embedding_path.map(lambda p: Path(p).stem)
    patients = {}
    for name, fold in zip(names, folds.fold):
        if name not in labels:
            raise ValueError(f"Folds reference a slide without a label in the ground truth: {name}")
        if not (Path(data_path) / f"{name}.pth").is_file():
            raise ValueError(f"Folds reference a missing embedding: {Path(data_path) / f'{name}.pth'}")
        if patients.setdefault(patient_id(name), fold) != fold:
            raise ValueError(f"Patient in folds {patients[patient_id(name)]} and {fold}: {patient_id(name)}")
    for fold in sorted(set(folds.fold)):
        if {labels[n] for n in names[folds.fold == fold]} != {0, 1}:
            raise ValueError(f"Fold {fold} must contain both classes")


def make_loader(dataset, training=False, num_workers=4, seed=42):
    """Training draws slides so that both classes are equally likely (about 50/50 per epoch)."""
    sampler = None
    if training:
        classes = Counter(label for _, label in dataset.datapoints)  # slides per class
        weights = [1 / classes[label] for _, label in dataset.datapoints]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))
    kwargs = dict(batch_size=1, num_workers=num_workers, sampler=sampler,
                  generator=torch.Generator().manual_seed(seed), pin_memory=torch.cuda.is_available())
    if num_workers:
        kwargs.update(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=1)
    return DataLoader(dataset, **kwargs)


def print_split(title, parts):
    """Slides, patients and classes per part, parts = {name: [(path, label)]}."""
    print(f"\n{title}:")
    print(f"{'split':<6} {'slides':>6} {'patients':>8} {'positive':>8} {'negative':>8} {'% pos':>6}")
    for name, dps in parts.items():
        positives = sum(label for _, label in dps)
        patients = len({patient_id(path) for path, _ in dps})
        print(f"{name:<6} {len(dps):>6} {patients:>8} {positives:>8} {len(dps) - positives:>8} {100 * positives / len(dps):>5.1f}%")
    print()


STRATIFY_BY = ("IDH1R132H", "ATRX", "p53")


def read_strata(gt_csv_path):
    """{slide name: "IDH1R132H/ATRX/p53" label combination}, the key the test set and the folds are stratified
    on, so every split has the same IDH1 / ATRX case mix as well as the same p53 rate (with p53 alone, val
    was 60% IDH1-wildtype ATRX-retained slides and test 34%). The other markers only shape the split; they
    are never model inputs or targets."""
    gt = pd.read_csv(gt_csv_path, dtype={"Case Number": str})
    return dict(zip(gt["Case Number"].str.strip(), gt[list(STRATIFY_BY)].astype(str).agg("/".join, axis=1)))


def load_folds(gt_csv_path, data_path, biomarker, folds_path, n_folds=5, seed=42, test_from=None, show=True,
               holdout=True):
    """Patient-level cross-validation folds plus a held-out test set, created once and saved to folds_path.
    test_from: an existing train/val/test split CSV whose test slides are kept as the test set.
    holdout=False: no held-out test set, every slide in one of the n_folds folds (mode "rotate").
    Returns ([datapoints of fold k], test datapoints, [] without a test set). show: print the slides per fold."""
    labels = read_labels(gt_csv_path, biomarker)
    exists = os.path.exists(folds_path)
    if exists:
        folds = pd.read_csv(folds_path)
    else:
        paths = sorted(str(p) for p in Path(data_path).glob("*.pth") if p.stem in labels)
        test = None if holdout else set()
        if test_from:
            split = pd.read_csv(test_from)
            test = {Path(p).stem for p in split.embedding_path[split.split == "test"]}
        folds = make_folds(paths, read_strata(gt_csv_path), n_folds, seed, test)  # stratified on STRATIFY_BY
    validate_folds(folds, labels, data_path)
    if not exists:
        os.makedirs(os.path.dirname(folds_path) or ".", exist_ok=True)
        folds.to_csv(folds_path, index=False)

    # Paths are re-rooted at data_path, so the folds work on any machine.
    parts = {fold: [] for fold in sorted(set(folds.fold))}
    for path, fold in zip(folds.embedding_path, folds.fold):
        parts[fold].append((str(Path(data_path) / Path(path).name), labels[Path(path).stem]))
    if show:
        print_split(f"{biomarker} folds ({folds_path})",
                    {("test" if fold == -1 else str(fold)): dps for fold, dps in parts.items()})
    test = parts.pop(-1, [])
    return [parts[k] for k in sorted(parts)], test


def fold_split(folds, k, **dataset_kwargs):
    """(train, val) SlideDatasets of fold k: val is fold k, train the other folds."""
    train = [dp for j, fold in enumerate(folds) if j != k for dp in fold]
    return SlideDataset(train, **dataset_kwargs), SlideDataset(folds[k], **dataset_kwargs)
