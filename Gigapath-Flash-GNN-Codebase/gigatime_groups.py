"""GigaTIME protein groups, from the per-patch GigaTIME-flash summaries (gigatime-channel-summary.py: [N, 42], 0-20 =
mean over cells of the mean channels, 21-41 = max over cells of the max channels), no training (exploratory: all
labelled slides, no folds, so nothing here is a test result). Each version (mean, max) separately.

Memberships, as planned for the model: z = per-protein standardised value (mean / std of a sample of all slides),
S_vk = sigmoid((z_vk - b_k) / tau), b_k = 90th percentile of z_k (a patch is "in" protein k if in its top ~10%),
tau = 0.5 / ln 9 (S goes 0.1 -> 0.9 across one std around b_k), none_v = prod_k (1 - S_vk).

1. Marker signal per protein: AUC of the slide mean of z, the slide 90th percentile of z and the group share
   (mean of S_vk over the slide, a soft % positive patches), against shuffled labels (null).
2. Groups per patch: sum_k S_vk (degenerate if ~21: every patch in every group = multi-head attention), the share
   of patches mostly in no group (none > 0.5), group sizes.
3. Overlap: cosine between groups, (S^T S)_kl / sqrt((S^T S)_kk (S^T S)_ll) over all patches (~1 = the two groups
   hold the same patches), and the Pearson correlation of the proteins' z.
4. Spatial: on the 8-neighbour grid, each group's self-edge fraction of its soft edge mass in S^T A S vs chance (its
   share of all edge mass): > chance = compact regions. AUC summary of the row-normalised mixing matrix entries.
5. Alignment with the GigaPath-flash embeddings: share of GigaTIME patches whose coordinates are in the slide's
   GigaPath file and vice versa (the model needs both per patch).

Writes protein_auc.csv, groups.csv, overlap_<version>.csv, correlation_<version>.csv, spatial.csv,
mixing_auc.csv, alignment.csv to metrics/gigatime_groups/<timestamp>/. Run from this folder."""
import argparse
import math
import os
import zipfile
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import config
from services.dataloader import parse_coordinates, read_labels
from services.mil.GNN import grid_graph

MARKERS = ("p53", "IDH1R132H", "ATRX")
VERSIONS = {"mean": slice(0, 21), "max": slice(21, 42)}
SAMPLE = 3000  # patches per slide for the standardisation / threshold sample
QUANTILE = 0.9
TAU = 0.5 / math.log(9)
NULL_SHUFFLES = 20


def auc(features, labels):
    """AUC of every column of features [S, D] for labels [S] (rank formula) -> [D]."""
    from scipy.stats import rankdata
    ranks = rankdata(features, axis=0)
    positive = labels == 1
    n1, n0 = positive.sum(), (~positive).sum()
    return (ranks[positive].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def null_deviation(features, labels, rng):
    """|AUC - 0.5| under shuffled labels: (mean, max) over columns and shuffles."""
    null = np.array([np.abs(auc(features, rng.permutation(labels)) - 0.5) for _ in range(NULL_SHUFFLES)])
    return null.mean(), null.max(1).mean()


def coordinates_of(data):
    return (data["coordinates"] if "coordinates" in data else parse_coordinates(data["patch_names"])).float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summaries", default="/home/pathousr4/sriram-srikanth/gigatime-channel-weights")
    parser.add_argument("--embeddings", default=config.EMBEDDINGS_PATH, help="GigaPath-flash, for the alignment check")
    parser.add_argument("--labels", default=config.GT_CSV_PATH)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    out_dir = Path("metrics/gigatime_groups") / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = {m: read_labels(args.labels, m) for m in MARKERS}
    paths = sorted(p for p in Path(args.summaries).glob("*.pth") if p.stem in labels["p53"])
    broken = [p for p in paths if not zipfile.is_zipfile(p)]
    paths = [p for p in paths if p not in broken]
    if broken:
        print(f"Skipping {len(broken)} unreadable file(s): {[p.name for p in broken]}")

    # Pass 1: standardisation and thresholds from a sample of every slide (no labels used).
    sample, proteins = [], None
    for p in tqdm(paths, desc="Sample"):
        data = torch.load(p, map_location="cpu", weights_only=True)
        proteins = proteins or data.get("protein_names") or [f"protein_{k}" for k in range(21)]
        x = data["embeddings"].float()
        sample.append(x[torch.from_numpy(rng.choice(len(x), min(SAMPLE, len(x)), replace=False))])
    sample = torch.cat(sample)
    mean, std = sample.mean(0), sample.std(0).clamp_min(1e-6)
    threshold = torch.from_numpy(np.quantile(((sample - mean) / std).numpy(), QUANTILE, axis=0)).float()  # torch.quantile caps the input size
    del sample

    # Pass 2: per slide.
    rows, alignment = [], []
    gram = {v: torch.zeros(21, 21, dtype=torch.float64) for v in VERSIONS}
    moments = {v: [torch.zeros(21, dtype=torch.float64), torch.zeros(21, 21, dtype=torch.float64), 0] for v in VERSIONS}
    spatial = {v: [] for v in VERSIONS}
    mixing = {v: [] for v in VERSIONS}
    gigapath = Path(args.embeddings)
    for p in tqdm(paths, desc="Slides"):
        data = torch.load(p, map_location="cpu", weights_only=True)
        x = data["embeddings"].float()
        coordinates = coordinates_of(data)
        adjacency = grid_graph(coordinates, config.PATCH_SIZE)
        row = {"slide": p.stem, "patches": len(x), **{m: labels[m][p.stem] for m in MARKERS}}
        z_all = (x - mean) / std
        for version, columns in VERSIONS.items():
            z = z_all[:, columns]
            s = torch.sigmoid((z - threshold[columns]) / TAU)
            none = torch.prod(1 - s, 1)
            groups = s.sum(1)
            row.update({f"{version}_z_mean_{k}": v for k, v in enumerate(z.mean(0).tolist())})
            row.update({f"{version}_z_p90_{k}": v for k, v in enumerate(torch.quantile(z, QUANTILE, dim=0).tolist())})
            row.update({f"{version}_share_{k}": v for k, v in enumerate(s.mean(0).tolist())})
            row.update({f"{version}_groups_per_patch": groups.mean().item(),
                        f"{version}_groups_per_patch_p90": torch.quantile(groups, 0.9).item(),
                        f"{version}_none_share": none.mean().item(),
                        f"{version}_mostly_none": (none > 0.5).float().mean().item()})
            gram[version] += (s.T.double() @ s.double())
            moments[version][0] += z.double().sum(0)
            moments[version][1] += z.T.double() @ z.double()
            moments[version][2] += len(z)
            members = torch.cat([s, none[:, None]], 1)  # 21 proteins + none
            mix = (members.T @ (adjacency @ members)).double()  # soft edge counts between groups
            mass = mix.sum(1)
            spatial[version].append(torch.stack([mix.diagonal() / mass.clamp_min(1e-12), mass / mass.sum()]).numpy())
            mixing[version].append((mix / mass.clamp_min(1e-12)[:, None]).flatten().numpy())
        rows.append(row)

        reference = gigapath / p.name
        if reference.exists():
            try:
                g = torch.load(reference, map_location="cpu", weights_only=True, mmap=True)
                a, b = {tuple(c) for c in coordinates.long().tolist()}, {tuple(c) for c in coordinates_of(g).long().tolist()}
                alignment.append({"slide": p.stem, "gigatime": len(a), "gigapath": len(b),
                                  "gigatime_in_gigapath": len(a & b) / max(len(a), 1),
                                  "gigapath_in_gigatime": len(a & b) / max(len(b), 1)})
            except Exception as error:
                alignment.append({"slide": p.stem, "error": str(error)})

    slides = pd.DataFrame(rows)
    slides.to_csv(out_dir / "per_slide.csv", index=False)
    pd.set_option("display.width", 250)

    # 1. Marker signal per protein.
    auc_rows = []
    print(f"\n1. AUC per protein (slides: {len(slides)}); null = shuffled labels, mean |AUC-0.5| and mean max over 21")
    for marker in MARKERS:
        y = slides[marker].to_numpy()
        table = {"protein": proteins}
        nulls = []
        for version in VERSIONS:
            for stat in ("z_mean", "z_p90", "share"):
                f = slides[[f"{version}_{stat}_{k}" for k in range(21)]].to_numpy()
                table[f"{version}_{stat}"] = auc(f, y)
                nulls.append(null_deviation(f, y, rng))
        table = pd.DataFrame(table)
        table.insert(0, "marker", marker)
        auc_rows.append(table)
        null_mean, null_max = np.mean(nulls, 0)
        print(f"\n{marker}: null mean |AUC-0.5| {null_mean:.3f}, null max over 21 proteins {null_max:.3f}"
              f" (i.e. AUC outside {0.5 - null_max:.3f}-{0.5 + null_max:.3f} beats chance's best)")
        print(table.drop(columns="marker").round(3).to_string(index=False))
    pd.concat(auc_rows).to_csv(out_dir / "protein_auc.csv", index=False)

    # 2. Groups per patch, group sizes.
    print("\n2. Groups per patch (21 = every patch in every group = degenerate):")
    group_rows = []
    for version in VERSIONS:
        group_rows.append({"version": version,
                           "groups per patch (mean over slides)": slides[f"{version}_groups_per_patch"].mean(),
                           "groups per patch p90 (mean over slides)": slides[f"{version}_groups_per_patch_p90"].mean(),
                           "none weight (mean)": slides[f"{version}_none_share"].mean(),
                           "patches mostly in no group": slides[f"{version}_mostly_none"].mean()})
    groups = pd.DataFrame(group_rows)
    print(groups.round(3).to_string(index=False))
    sizes = pd.DataFrame({version: slides[[f"{version}_share_{k}" for k in range(21)]].mean().to_numpy()
                          for version in VERSIONS}, index=proteins)
    print("\nGroup size (mean share of a slide's patches):")
    print(sizes.round(3).T.to_string())
    groups.to_csv(out_dir / "groups.csv", index=False)
    sizes.to_csv(out_dir / "group_sizes.csv")

    # 3. Overlap and correlation.
    print("\n3. Overlap between groups (cosine of memberships; ~1 = same patches) and protein correlation:")
    for version in VERSIONS:
        g = gram[version]
        cosine = (g / torch.sqrt(torch.outer(g.diagonal(), g.diagonal()))).numpy()
        total, outer, n = moments[version]
        mu = total / n
        covariance = outer / n - torch.outer(mu, mu)
        correlation = (covariance / torch.sqrt(torch.outer(covariance.diagonal(), covariance.diagonal()))).numpy()
        pd.DataFrame(cosine, proteins, proteins).to_csv(out_dir / f"overlap_{version}.csv")
        pd.DataFrame(correlation, proteins, proteins).to_csv(out_dir / f"correlation_{version}.csv")
        off = ~np.eye(21, dtype=bool)
        i, j = np.triu_indices(21, 1)
        top = np.argsort(-cosine[i, j])[:5]
        print(f"  {version}: overlap off-diagonal mean {cosine[off].mean():.3f}, max {cosine[off].max():.3f};"
              f" pairs > 0.8: {(cosine[i, j] > 0.8).sum()} of {len(i)}; |correlation| mean {np.abs(correlation[off]).mean():.3f}")
        print("    most overlapping: " + ", ".join(f"{proteins[i[t]]}-{proteins[j[t]]} {cosine[i[t], j[t]]:.2f}" for t in top))

    # 4. Spatial compactness and mixing-matrix signal.
    print("\n4. Self-edge fraction vs chance (> chance = compact regions), mean over slides:")
    spatial_rows = []
    for version in VERSIONS:
        values = np.nanmean(np.stack(spatial[version]), 0)
        for k, name in enumerate(proteins + ["none"]):
            spatial_rows.append({"version": version, "group": name, "self_edge_fraction": values[0, k],
                                 "chance": values[1, k]})
    spatial_table = pd.DataFrame(spatial_rows)
    print(spatial_table.pivot(index="group", columns="version", values=["self_edge_fraction", "chance"])
          .loc[proteins + ["none"]].round(3).to_string())
    spatial_table.to_csv(out_dir / "spatial.csv", index=False)
    mixing_rows = []
    for version in VERSIONS:
        f = np.stack(mixing[version])
        for marker in MARKERS:
            y = slides[marker].to_numpy()
            deviation = np.abs(auc(f, y) - 0.5)
            null_mean, null_max = null_deviation(f, y, rng)
            mixing_rows.append({"version": version, "marker": marker, "mean |AUC-0.5|": deviation.mean(),
                                "max |AUC-0.5|": deviation.max(), "null mean": null_mean, "null max": null_max})
    mixing_table = pd.DataFrame(mixing_rows)
    print("\nMixing matrix (22 x 22 row-normalised entries) per-entry AUC:")
    print(mixing_table.round(3).to_string(index=False))
    mixing_table.to_csv(out_dir / "mixing_auc.csv", index=False)

    # 5. Alignment with GigaPath-flash.
    if alignment:
        aligned = pd.DataFrame(alignment)
        aligned.to_csv(out_dir / "alignment.csv", index=False)
        print("\n5. Alignment with GigaPath-flash (share of patches present in the other file):")
        print(aligned.drop(columns="slide").describe().round(3).to_string())
    else:
        print(f"\n5. No GigaPath-flash files found in {gigapath}: alignment not checked.")
    print(f"\nWritten to {out_dir}")


if __name__ == "__main__":
    main()
