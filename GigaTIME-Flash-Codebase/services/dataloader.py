import os
import re
import warnings
import zlib
from collections import Counter
import numpy as np
import torch
import pandas as pd
from scipy.ndimage import convolve, distance_transform_cdt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, get_worker_info
from tqdm import tqdm
from utils.nas_fs_adaptor import PthFile, listdir


def patient_id(path):
    # "IN Brain-0004(a)" and "IN Brain-0004(b)" are slides of the same patient.
    # Works on paths and bare slide names (Path.stem would cut names containing dots).
    name = Path(path).name.strip()
    if name.lower().endswith(".pth"):
        name = name[:-4]
    return re.sub(r"\([^)]*\)$", "", name).strip()


def parse_coordinates(patch_names):
    # Patch names are "x_y.png" in level-0 pixels.
    return torch.tensor([[float(v) for v in Path(name).stem.split("_")[-2:]] for name in patch_names])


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


# The 8 neighbouring grid cells of a patch.
OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def cluster(coordinates, keep, patches, patch_size, rng):
    """`patches` of the patches keep (indices) that form connected tissue on the 8-neighbour grid: the
    ClusterGCN-style training subgraph of the graph model (a graph on random patches would have almost no
    edges). Breadth-first from a random patch; while its tissue piece has fewer patches, again from a random
    patch not yet reached. -> sorted indices."""
    g = torch.round(coordinates[keep] / patch_size).long().numpy()
    g -= g.min(0) - 1  # one empty cell of padding on every side
    index = np.full(g.max(0) + 2, -1)
    index[g[:, 0], g[:, 1]] = np.arange(len(g))
    rows, cols = [], []
    for dx, dy in OFFSETS:
        neighbour = index[g[:, 0] + dx, g[:, 1] + dy]
        rows.append(np.flatnonzero(neighbour >= 0))
        cols.append(neighbour[neighbour >= 0])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    adjacency = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(g), len(g)))
    reached = np.zeros(len(g), dtype=bool)
    order = []
    for seed in rng.permutation(len(g)):
        if len(order) >= patches:
            break
        if not reached[seed]:
            piece = breadth_first_order(adjacency, seed, return_predecessors=False)
            reached[piece] = True
            order.extend(piece[:patches - len(order)])
    return keep[torch.from_numpy(np.sort(np.asarray(order, dtype=np.int64)))]


def draw(path, n, keep, patches, fixed, coordinates=None, patch_size=256):
    """keep (indices, None = all n) narrowed to `patches` random ones (0 = all); fixed=True: the same ones at
    every read (seeded from the slide name). coordinates given: `patches` connected ones instead (cluster)."""
    if patches and (n if keep is None else len(keep)) > patches:
        keep = torch.arange(n) if keep is None else keep
        seed = zlib.crc32(Path(path).stem.encode()) if fixed else None
        if coordinates is not None:
            return cluster(coordinates, keep, patches, patch_size, np.random.default_rng(seed))
        generator = torch.Generator().manual_seed(seed) if fixed else None
        keep = keep[torch.randperm(len(keep), generator=generator)[:patches]].sort().values
    return keep


class SlideDataset(Dataset):
    """[(embedding_path, label)] -> slide dict, capped at max_instances patches (cap_patches; 0 = all).

    The .pth files are on the NAS (~2 GB per slide), so only the rows used are read (utils/nas_fs_adaptor).
    patches > 0 (training): a fresh random `patches` of the capped patches at every read, the same draw
    DTFD makes per step (train_patches), so the rest of the slide is never transferred. Embeddings come
    back as stored (float16); the encoder casts them.
    fixed=True: the same `patches` of a slide at every read (drawn with a seed from the slide name), for the
    per-epoch validation: comparable across epochs, and ~170 MB read per slide instead of ~2 GB.
    eval_patches (not None): the slide also holds "eval_embeddings" / "eval_coordinates", its fixed
    eval_patches patches (0 = all), from the same open (the read-once rotation trains on the first draw and
    validates / tests on the second).
    connected=True (the graph model): both draws are connected patches (cluster) instead of random ones.
    """

    def __init__(self, datapoints, patch_size=256, max_instances=0, patches=0, fixed=False, eval_patches=None,
                 connected=False):
        self.datapoints = datapoints
        self.patch_size = patch_size
        self.max_instances = max_instances
        self.patches = patches
        self.fixed = fixed
        self.eval_patches = eval_patches
        self.connected = connected

    def __len__(self):
        return len(self.datapoints)

    def __getitem__(self, idx):
        path, label = self.datapoints[idx]
        with PthFile(path) as pth:
            data = pth.data
            coordinates = data["coordinates"].rows() if "coordinates" in data else parse_coordinates(data["patch_names"])
            coordinates = coordinates.float()
            n = len(data["embeddings"])
            if n == 0 or coordinates.shape != (n, 2):
                raise ValueError(f"{path}: expected nonempty embeddings with one (x, y) per patch")
            capped = cap_patches(coordinates, self.patch_size, self.max_instances)
            graph = dict(coordinates=coordinates, patch_size=self.patch_size) if self.connected else {}
            views = {"": draw(path, n, capped, self.patches, self.fixed, **graph)}
            if self.eval_patches is not None:
                views["eval_"] = draw(path, n, capped, self.eval_patches, True, **graph)
            slide = {"slide_name": Path(path).stem}
            for prefix, keep in views.items():
                slide[f"{prefix}embeddings"] = data["embeddings"].rows(keep, shared=get_worker_info() is not None)
                slide[f"{prefix}coordinates"] = coordinates if keep is None else coordinates[keep]
        return slide, torch.tensor(label, dtype=torch.float32)


class _SlideMoments(Dataset):
    """Per slide: sum of its patch embeddings, sum of squares (float64) and patch count. Computed in the
    DataLoader workers; only small tensors return."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x = self.dataset[idx][0]["embeddings"]
        x = x.reshape(-1, x.shape[-1]).double()  # one row per patch cell
        return x.sum(0), (x * x).sum(0), len(x)


def training_statistics(dataset, num_workers=4, cache=None):
    """Per-channel mean and std over the patches these (training) slides yield: with the training
    dataset, one random train_patches draw per slide (~2M patches; reading every patch would move the
    whole ~650 GB training set once). One parallel pass over the slides; cache ({path: per-slide moments})
    lets later fold models reuse slides already read, so each slide is read once for all of them."""
    cache = {} if cache is None else cache
    missing = [i for i, (path, _) in enumerate(dataset.datapoints) if path not in cache]
    if missing:
        loader = DataLoader(torch.utils.data.Subset(_SlideMoments(dataset), missing), batch_size=None,
                            num_workers=num_workers, **(dict(multiprocessing_context="spawn") if num_workers else {}))
        for i, moments in zip(missing, tqdm(loader, desc="Training-slide statistics", total=len(missing))):
            # Copies: a tensor from a worker stays in shared memory and holds an open file descriptor while it
            # lives, so ~480 cached slides x 2 tensors ran out of open files ("Too many open files").
            cache[dataset.datapoints[i][0]] = tuple(m.clone() if torch.is_tensor(m) else m for m in moments)
    total = total_sq = 0
    count = 0
    for path, _ in dataset.datapoints:
        slide_sum, slide_sq, n = cache[path]
        total, total_sq, count = total + slide_sum, total_sq + slide_sq, count + int(n)
    mean = total / count
    std = (total_sq / count - mean * mean).clamp_min(0).sqrt()
    return mean.float(), std.float()


def make_folds(paths, labels, n_folds=10, seed=42, trials=200):
    """make_folds_once for `trials` seeds (seed * 1000 + t), keeping the split whose worst fold is closest to the
    overall distribution of `labels` (total variation distance between that fold's and all slides' label
    frequencies). StratifiedGroupKFold only balances roughly when it must keep patients together, and with the
    IDH1R132H / ATRX / p53 combination as label one arrangement can be far off."""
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
        candidates = [make_folds_once(paths, labels, n_folds, seed * 1000 + t) for t in range(trials)]
    return min(candidates, key=worst)


def make_folds_once(paths, labels, n_folds=10, seed=42):
    """fold per slide, 0..n_folds-1, over all slides: stratified by label, grouped by patient."""
    names = [Path(p).stem for p in paths]
    fold = np.full(len(paths), -1)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, held) in enumerate(splitter.split(paths, [labels[n] for n in names], [patient_id(p) for p in paths])):
        fold[held] = k
    return pd.DataFrame({"embedding_path": [Path(p).name for p in paths], "fold": fold})  # file names: portable


STRATIFY_BY = ("IDH1R132H", "ATRX", "p53")


def read_strata(gt_csv_path):
    """{slide name: "IDH1R132H/ATRX/p53" label combination}, the key the folds are stratified on, so every fold
    has the same IDH1 / ATRX case mix as well as the same p53 rate. The other markers only shape the split;
    they are never model inputs or targets."""
    gt = pd.read_csv(gt_csv_path, dtype={"Case Number": str})
    return dict(zip(gt["Case Number"].str.strip(), gt[list(STRATIFY_BY)].astype(str).agg("/".join, axis=1)))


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
    """Every slide labelled and present, no patient in two folds, both classes in each fold."""
    names = folds.embedding_path.map(lambda p: Path(p).stem)
    present = set(listdir(data_path))
    patients = {}
    for name, fold in zip(names, folds.fold):
        if name not in labels or f"{name}.pth" not in present:
            raise ValueError(f"Folds reference a missing label or embedding: {name}")
        if patients.setdefault(patient_id(name), fold) != fold:
            raise ValueError(f"Patient in folds {patients[patient_id(name)]} and {fold}: {patient_id(name)}")
    for fold in sorted(set(folds.fold)):
        if {labels[n] for n in names[folds.fold == fold]} != {0, 1}:
            raise ValueError(f"Fold {fold} must contain both classes")


def one_slide(batch):
    """batch_size=1 without default_collate's copy (a full slide is ~4.3 GB): views with a batch dim of 1."""
    (slide, label), = batch
    return {k: v.unsqueeze(0) if torch.is_tensor(v) else [v] for k, v in slide.items()}, label.view(1)


def make_loader(dataset, training=False, num_workers=4, seed=42):
    """Training draws slides so that both classes are equally likely (about 50/50 per epoch).

    Memory: a slide goes from the worker's shared memory to the model without copies (one_slide, no
    pin_memory: pinning would copy it again, and the NAS, not the host-to-GPU copy, is the bottleneck).
    Peak host memory is about (num_workers + 1) slides: ~22 GB for 4 workers on 200k-patch slides."""
    sampler = None
    if training:
        classes = Counter(label for _, label in dataset.datapoints)  # slides per class
        weights = [1 / classes[label] for _, label in dataset.datapoints]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))
    kwargs = dict(batch_size=1, num_workers=num_workers, sampler=sampler, collate_fn=one_slide,
                  generator=torch.Generator().manual_seed(seed))
    if num_workers:
        kwargs.update(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=1)
    return DataLoader(dataset, **kwargs)


def load_folds(gt_csv_path, data_path, biomarker, folds_path, n_folds=10, seed=42):
    """Patient-level folds over all slides (fixed_split groups them into train / val / test), stratified on
    STRATIFY_BY, created once and saved to folds_path. data_path may be a NAS folder
    ("//server/share/..."). -> [datapoints of fold k]."""
    labels = read_labels(gt_csv_path, biomarker)
    exists = os.path.exists(folds_path)
    if exists:
        folds = pd.read_csv(folds_path)
        if "fold" not in folds or (folds.fold < 0).any():
            raise ValueError(f"{folds_path} is not a fold file over all slides (folds 0..n-1)")
    else:
        paths = sorted(str(Path(data_path) / name) for name in listdir(data_path)
                       if name.endswith(".pth") and Path(name).stem in labels)
        folds = make_folds(paths, read_strata(gt_csv_path), n_folds, seed)
    validate_folds(folds, labels, data_path)
    if not exists:
        os.makedirs(os.path.dirname(folds_path) or ".", exist_ok=True)
        folds.to_csv(folds_path, index=False)

    # Paths are re-rooted at data_path, so the folds work on any machine.
    parts = {fold: [] for fold in sorted(set(folds.fold))}
    for path, fold in zip(folds.embedding_path, folds.fold):
        parts[fold].append((str(Path(data_path) / Path(path).name), labels[Path(path).stem]))
    print(f"\n{biomarker} folds ({folds_path}):")
    print(f"{'fold':<6} {'slides':>6} {'patients':>8} {'positive':>8} {'negative':>8} {'% pos':>6}")
    for fold, dps in parts.items():
        positives = sum(label for _, label in dps)
        patients = len({patient_id(path) for path, _ in dps})
        print(f"{fold:<6} {len(dps):>6} {patients:>8} {positives:>8} {len(dps) - positives:>8} {100 * positives / len(dps):>5.1f}%")
    print()
    return [parts[k] for k in sorted(parts)]


def fixed_split(folds, val_folds, test_folds, patch_size=256, max_instances=0, train_patches=0, connected=False):
    """(train, val, test) SlideDatasets: val = val_folds, test = test_folds, train = the other folds (10 folds,
    val (7,), test (8, 9): 70/10/20). Training slides yield train_patches random (connected=True: connected)
    patches per read."""
    pick = lambda js: [dp for j in js for dp in folds[j]]
    train = pick(j for j in range(len(folds)) if j not in (*val_folds, *test_folds))
    return (SlideDataset(train, patch_size, max_instances, train_patches, connected=connected),
            SlideDataset(pick(val_folds), patch_size, max_instances),
            SlideDataset(pick(test_folds), patch_size, max_instances))
