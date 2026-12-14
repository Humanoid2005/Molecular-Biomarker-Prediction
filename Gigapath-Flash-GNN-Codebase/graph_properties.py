"""Graph properties of the patch grid, from the real embeddings, no training (exploratory: all labelled slides,
no folds, so nothing here is a test result). One pass over the slides, in a shuffled order.

1. Similarity vs distance: mean cosine similarity of standardised patch embeddings for patch pairs d grid cells
   apart (d * PATCH_SIZE px, along x and y), against random pairs from the same slide and from the previous slide
   in the shuffled order, split by same / different patient.
2. Neighbourhood difference: per slide, the mean of |h_v - mean of v's 8 grid neighbours| per dimension, against the
   slide mean of h_v. Does how a patch differs from its surroundings carry more marker signal than the patch itself?
3. Context scale: every patch's embedding averaged over the tissue patches in the (2r+1) x (2r+1) grid window around
   it (r = 0: the patch itself, i.e. diffuse vs local; r = 32: ~16.6k px). Per slide and dimension: the mean of the
   top / bottom 1% of these values (the most extreme regions at that scale) and their std over the slide. If the AUC
   rises with r, larger-scale context carries signal single patches do not (-> a multiscale graph is worth
   building); if it stays flat, no GNN context will add much.
4. Patient effect: cosine similarity of slide-mean embeddings for slide pairs of the same patient vs different
   patients.
5. Homophily / heterophily (there are no node labels, so two node-signal measures):
   a. Moran's I per dimension (spatial autocorrelation on the 8-neighbour graph, slide-centred features: +1 = every
      neighbour alike, 0 = random arrangement, < 0 = neighbours systematically unlike), and its Spearman correlation
      over dimensions with each dimension's marker |AUC - 0.5|: are the marker-informative dimensions the smooth ones
      or the rough ones?
   b. Tissue-phenotype homophily: every patch labelled with its nearest of PHENOTYPES k-means centres (fitted on the
      standardisation sample, no marker labels); edge homophily (fraction of edges joining the same phenotype) and
      adjusted homophily (Platonov et al. 2023: edge homophily corrected for what the phenotype frequencies give by
      chance; > 0 homophilous, 0 random, < 0 heterophilous), per phenotype, and the phenotype mixing matrix.
6. Hop size: with slide-centred features (the slide's own offset removed, so 0 = nothing beyond the slide itself):
   a. cosine similarity of each patch with the mean of the ring of patches exactly k cells away (k in RINGS), and
      per slide the half-life hop (first k where it falls below half its k = 1 value): how far a node's neighbourhood
      still tells something about the node.
   b. per-dimension AUC of the slide mean of |z_v - ring-k mean|: does contrast against the ring k hops away carry
      marker signal, and up to which k?
   c. over-smoothing: Dirichlet energy (sum over edges of ||h_u - h_v||^2) after s steps of neighbour averaging with a
      self loop (what s mean-aggregation GNN layers do), relative to s = 0.

2, 3 and 6b use the AUC of each of the 384 dimensions on its own (no fitted model), summarised as mean |AUC - 0.5|,
its 90th percentile and maximum, and the same under shuffled labels (what chance alone gives, NULL_SHUFFLES).
IDH1R132H and ATRX are reported next to p53 as a reference.

Writes per_slide.csv, similarity.csv, dimension_auc.csv, context_auc.csv, patient_similarity.csv, homophily.csv,
phenotype_homophily.csv, phenotype_mixing.csv, hops.csv and hop_auc.csv to metrics/graph_properties/<timestamp>/."""
import argparse
import os
import zipfile
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import rankdata, spearmanr
from sklearn.cluster import KMeans
from tqdm import tqdm
import config
from services.dataloader import SlideDataset, make_loader, patient_id, read_labels
from services.mil.GNN import grid_graph

DISTANCES = (1, 2, 4, 8, 16, 32, 64)  # grid cells
RADII = (0, 1, 2, 4, 8, 16, 32)  # context windows, side 2r + 1 cells
STATS = ("top1%", "bottom1%", "std")
MARKERS = ("p53", "IDH1R132H", "ATRX")
RANDOM_PAIRS = 20000
NULL_SHUFFLES = 20
CHUNK = 16  # dimensions per integral image (bounds GPU memory on the largest slides)
PHENOTYPES = 16  # k-means tissue phenotypes for 5b
RINGS = (1, 2, 3, 4, 6, 8, 12, 16)  # ring distances (cells) for 6a / 6b
DIRICHLET_STEPS = (1, 2, 3, 4, 8, 16)  # neighbour-averaging steps for 6c


def dimension_auc(features, labels):
    """AUC of every column of features [S, D] for labels [S] (rank formula, ties averaged) -> [D]."""
    ranks = rankdata(features, axis=0)
    positive = labels == 1
    n1, n0 = positive.sum(), (~positive).sum()
    return (ranks[positive].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def summarise(features, labels, rng):
    deviation = np.abs(dimension_auc(features, labels) - 0.5)
    null = np.array([np.abs(dimension_auc(features, rng.permutation(labels)) - 0.5) for _ in range(NULL_SHUFFLES)])
    return {"mean |AUC-0.5|": deviation.mean(), "p90 |AUC-0.5|": np.percentile(deviation, 90),
            "max |AUC-0.5|": deviation.max(), "best dim AUC": 0.5 + deviation.max(),
            "null mean": null.mean(), "null p90": np.percentile(null, 90, axis=1).mean(),
            "null max": null.max(1).mean()}


def partner_similarity(xn, g, grid, d):
    """Cosine similarity of every patch with the patch d cells along x and along y (where present)."""
    sims = []
    for axis in (0, 1):
        shifted = g.clone()
        shifted[:, axis] += d
        inside = shifted[:, axis] < grid.shape[axis]
        j = torch.full((len(g),), -1, dtype=torch.long, device=g.device)
        j[inside] = grid[shifted[inside, 0], shifted[inside, 1]]
        present = j >= 0
        sims.append((xn[present] * xn[j[present]]).sum(1))
    return torch.cat(sims)


def box_means(x, g, r):
    """Mean of x [N, D] over the patches in the (2r+1) x (2r+1) grid window around each patch (g [N, 2] grid cells,
    from 0), by an integral image over the grid in chunks of CHUNK dimensions (float64 sums). r = 0: x."""
    if r == 0:
        return x
    H, W = (g.max(0).values + 1).tolist()
    i, j = g[:, 0], g[:, 1]
    lo_i, hi_i = (i - r).clamp(min=0), (i + r + 1).clamp(max=H)
    lo_j, hi_j = (j - r).clamp(min=0), (j + r + 1).clamp(max=W)

    def window_sum(values):
        grid = values.new_zeros(H + 1, W + 1, values.shape[1])
        grid[i + 1, j + 1] = values
        integral = grid.cumsum(0).cumsum(1)  # integral[a, b] = sum over cells i < a, j < b
        return integral[hi_i, hi_j] - integral[lo_i, hi_j] - integral[hi_i, lo_j] + integral[lo_i, lo_j]

    count = window_sum(torch.ones(len(x), 1, dtype=torch.float64, device=x.device))
    return torch.cat([(window_sum(c.double()) / count).float() for c in x.split(CHUNK, 1)], 1)


def ring_statistics(z, g, rings):
    """Per patch, the mean of z [N, D] over the patches at exactly Chebyshev distance k (the ring between the
    (2k-1)^2 and (2k+1)^2 windows), by integral images as box_means. -> (cosine of z_v with its ring-k mean [N, K],
    NaN where the ring is empty; slide mean of |z_v - ring-k mean| per dimension [K, D])."""
    radii = sorted({r for k in rings for r in (k - 1, k)})
    H, W = (g.max(0).values + 1).tolist()
    i, j = g[:, 0], g[:, 1]
    bounds = {r: ((i - r).clamp(min=0), (i + r + 1).clamp(max=H), (j - r).clamp(min=0), (j + r + 1).clamp(max=W))
              for r in radii}

    def integral(values):
        grid = values.new_zeros(H + 1, W + 1, values.shape[1])
        grid[i + 1, j + 1] = values
        return grid.cumsum(0).cumsum(1)

    def window(table, r):
        lo_i, hi_i, lo_j, hi_j = bounds[r]
        return table[hi_i, hi_j] - table[lo_i, hi_j] - table[hi_i, lo_j] + table[lo_i, lo_j]

    ones = integral(torch.ones(len(z), 1, dtype=torch.float64, device=z.device))
    count = {r: window(ones, r)[:, 0] for r in radii}
    ring_count = torch.stack([count[k] - count[k - 1] for k in rings], 1)  # [N, K]
    dot = torch.zeros_like(ring_count)
    ring_sq = torch.zeros_like(ring_count)
    contrast = torch.zeros(len(rings), z.shape[1], dtype=torch.float64, device=z.device)
    for start in range(0, z.shape[1], CHUNK):
        c = z[:, start:start + CHUNK].double()
        table = integral(c)
        sums = {r: window(table, r) for r in radii}
        for a, k in enumerate(rings):
            present = ring_count[:, a] > 0
            ring = (sums[k] - sums[k - 1]) / ring_count[:, a].clamp_min(1)[:, None]
            dot[:, a] += (c * ring).sum(1)
            ring_sq[:, a] += (ring * ring).sum(1)
            if present.any():
                contrast[a, start:start + CHUNK] = (c - ring)[present].abs().mean(0)
    cosine = dot / (z.double().norm(dim=1)[:, None] * ring_sq.sqrt()).clamp_min(1e-12)
    cosine[ring_count == 0] = float("nan")
    return cosine.float(), contrast.float()


def dirichlet_ratios(z, adjacency, degree, steps):
    """Dirichlet energy sum_(u,v) edges ||h_u - h_v||^2 = 2 sum_v deg_v ||h_v||^2 - 2 sum_v h_v . (A h)_v after s steps
    of h <- (A h + h) / (deg + 1) (mean aggregation with a self loop), relative to the input's: {s: ratio}."""
    def energy(h):
        return float(2 * (degree[:, None] * h * h).sum() - 2 * (h * (adjacency @ h)).sum())

    base, h, done, ratios = energy(z), z, 0, {}
    for s in steps:
        while done < s:
            h = (adjacency @ h + h) / (degree + 1)[:, None]
            done += 1
        ratios[s] = energy(h) / base
    return ratios


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings", default=config.EMBEDDINGS_PATH)
    parser.add_argument("--labels", default=config.GT_CSV_PATH)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Only N slides (to check the script runs)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(config.SEED)
    torch.manual_seed(config.SEED)

    labels = {marker: read_labels(args.labels, marker) for marker in MARKERS}
    paths = sorted(str(p) for p in Path(args.embeddings).glob("*.pth") if p.stem in labels["p53"])
    broken = [p for p in paths if not zipfile.is_zipfile(p)]  # truncated / corrupted .pth: torch.load fails
    if broken:
        print(f"Skipping {len(broken)} unreadable embedding file(s):\n  " + "\n  ".join(broken))
    # Shuffled, so consecutive slides are mostly of different patients (the "previous slide" baseline).
    paths = [paths[i] for i in rng.permutation(len(paths)) if paths[i] not in broken][:args.limit]
    dataset = SlideDataset([(p, 0) for p in paths], patch_size=config.PATCH_SIZE, max_instances=config.MAX_INSTANCES)
    output = args.output or Path(config.ROOT) / "metrics" / "graph_properties" / datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(output, exist_ok=True)

    # Standardisation from 3000 random patches of each of 48 random slides (no labels; dropped after).
    sample = []
    for i in tqdm(rng.choice(len(dataset), min(48, len(dataset)), replace=False), desc="Standardisation sample"):
        x = dataset[int(i)][0]["embeddings"]
        sample.append(x[torch.randperm(len(x))[:3000]])
    sample = torch.cat(sample)
    mean, std = sample.mean(0).to(device), sample.std(0).clamp_min(1e-4).to(device)
    # 5b: tissue phenotypes from the same sample (no marker labels).
    centres = torch.from_numpy(KMeans(PHENOTYPES, n_init=3, random_state=config.SEED).fit(
        ((sample.to(device) - mean) / std).cpu().numpy()).cluster_centers_).float().to(device)
    del sample

    rows, previous = [], None
    features = {"mean": [], "abs_diff": [], "moran": [], **{(r, s): [] for r in RADII for s in STATS},
                **{("ring", k): [] for k in RINGS}}
    mixing = torch.zeros(PHENOTYPES * PHENOTYPES, dtype=torch.float64, device=device)
    phenotype_edges = []  # per slide: [phenotype share, edges from phenotype k, of them to the same phenotype]
    with torch.no_grad():
        for data, _ in tqdm(make_loader(dataset, num_workers=args.workers), desc="Slides"):
            x = (data["embeddings"][0].to(device) - mean) / std
            coordinates = data["coordinates"][0].to(device)
            name = data["slide_name"][0]
            n = len(x)
            xn = F.normalize(x, dim=1)
            row = {"slide": name, "patches": n}

            # 1. similarity vs distance
            g = torch.round(coordinates / config.PATCH_SIZE).long()
            g = g - g.min(0).values
            grid = torch.full(tuple((g.max(0).values + 1).tolist()), -1, dtype=torch.long, device=device)
            grid[g[:, 0], g[:, 1]] = torch.arange(n, device=device)
            for d in DISTANCES:
                s = partner_similarity(xn, g, grid, d)
                row[f"sim_d{d}"] = s.mean().item() if len(s) else float("nan")
            a, b = torch.randint(n, (RANDOM_PAIRS,), device=device), torch.randint(n, (RANDOM_PAIRS,), device=device)
            row["sim_random_same_slide"] = (xn[a] * xn[b]).sum(1).mean().item()
            here = xn[torch.randint(n, (RANDOM_PAIRS,), device=device)]
            if previous is not None:
                row["sim_previous_slide"] = (here * previous[1]).sum(1).mean().item()
                row["previous_same_patient"] = patient_id(previous[0]) == patient_id(name)
            previous = (name, here)

            # 2. difference to the mean of the 8 grid neighbours (patches without neighbours left out)
            adjacency = grid_graph(coordinates, config.PATCH_SIZE)
            degree = adjacency.crow_indices().diff()
            has = degree > 0
            difference = (x - (adjacency @ x) / degree.clamp_min(1)[:, None])[has]
            row["isolated_fraction"] = 1 - has.float().mean().item()
            row["mean_difference_norm"] = difference.norm(dim=1).mean().item()
            features["mean"].append(x.mean(0).cpu())
            features["abs_diff"].append(difference.abs().mean(0).cpu())

            # 3. context scale: extremes and spread of the window means
            k = max(1, n // 100)
            for r in RADII:
                s = box_means(x, g, r)
                features[(r, "top1%")].append(s.topk(k, 0).values.mean(0).cpu())
                features[(r, "bottom1%")].append(-(-s).topk(k, 0).values.mean(0).cpu())
                features[(r, "std")].append(s.std(0).cpu())

            # 5a. Moran's I per dimension, slide-centred features
            z = x - x.mean(0)
            edges = degree.sum().clamp_min(1)
            moran = n / edges * (z * (adjacency @ z)).sum(0) / (z * z).sum(0).clamp_min(1e-12)
            features["moran"].append(moran.cpu())
            row["moran_mean"] = moran.mean().item()

            # 5b. phenotype homophily
            phenotype = torch.cdist(x, centres).argmin(1)
            source = torch.repeat_interleave(torch.arange(n, device=device), degree)
            target = adjacency.col_indices()
            same = phenotype[source] == phenotype[target]
            row["edge_homophily"] = same.float().mean().item()
            degree_share = torch.bincount(phenotype, weights=degree.double(), minlength=PHENOTYPES) / edges
            chance = (degree_share ** 2).sum().item()
            row["adjusted_homophily"] = (row["edge_homophily"] - chance) / (1 - chance)
            mixing += torch.bincount(phenotype[source] * PHENOTYPES + phenotype[target], minlength=PHENOTYPES ** 2)
            phenotype_edges.append(torch.stack([
                torch.bincount(phenotype, minlength=PHENOTYPES).double() / n,
                torch.bincount(phenotype[source], minlength=PHENOTYPES).double(),
                torch.bincount(phenotype[source][same], minlength=PHENOTYPES).double()]).cpu())

            # 6a / 6b. ring similarity and ring contrast; 6c. over-smoothing
            cosine, contrast = ring_statistics(z, g, RINGS)
            ring_mean = torch.nanmean(cosine, 0)
            for a, k in enumerate(RINGS):
                row[f"ring_sim_k{k}"] = ring_mean[a].item()
                features[("ring", k)].append(contrast[a].cpu())
            below = (ring_mean < ring_mean[0] / 2).nonzero()
            row["half_life_hop"] = RINGS[below[0].item()] if len(below) else float("inf")
            for s, ratio in dirichlet_ratios(z, adjacency, degree.float(), DIRICHLET_STEPS).items():
                row[f"dirichlet_s{s}"] = ratio
            rows.append(row)

    per_slide = pd.DataFrame(rows)
    for marker in MARKERS:
        per_slide[marker] = per_slide.slide.map(labels[marker])
    per_slide.to_csv(output / "per_slide.csv", index=False)

    # 1.
    similarity = per_slide[[f"sim_d{d}" for d in DISTANCES] + ["sim_random_same_slide"]].agg(["mean", "std"]).T
    previous_slide = per_slide.dropna(subset=["sim_previous_slide"])
    for flag, label in ((False, "sim_random_other_patient"), (True, "sim_random_same_patient_other_slide")):
        part = previous_slide[previous_slide.previous_same_patient == flag].sim_previous_slide
        similarity.loc[label] = [part.mean(), part.std()]
    similarity.insert(0, "distance_px", [d * config.PATCH_SIZE for d in DISTANCES] + [np.nan] * 3)
    similarity.to_csv(output / "similarity.csv")
    print("\n1. Cosine similarity vs distance (mean, std over slides):")
    print(similarity.round(3).to_string())

    # 2.
    table = []
    for marker in MARKERS:
        y = per_slide[marker].to_numpy()
        for name in ("mean", "abs_diff"):
            table.append({"marker": marker, "feature": name,
                          **summarise(torch.stack(features[name]).numpy(), y, rng)})
        for name in ("mean_difference_norm", "patches", "sim_d1"):  # single per-slide numbers
            auc = dimension_auc(per_slide[[name]].to_numpy(), y)[0]
            table.append({"marker": marker, "feature": f"[scalar] {name}", "best dim AUC": auc,
                          "max |AUC-0.5|": abs(auc - 0.5)})
    table = pd.DataFrame(table)
    table.to_csv(output / "dimension_auc.csv", index=False)
    print("\n2. Per-dimension AUC (mean = slide mean, abs_diff = mean |h - neighbour mean|; null = shuffled labels):")
    print(table.round(3).to_string(index=False))

    # 3.
    context = []
    for marker in MARKERS:
        y = per_slide[marker].to_numpy()
        for r in RADII:
            for stat in STATS:
                context.append({"marker": marker, "radius": r, "window_px": (2 * r + 1) * config.PATCH_SIZE,
                                "stat": stat, **summarise(torch.stack(features[(r, stat)]).numpy(), y, rng)})
    context = pd.DataFrame(context)
    context.to_csv(output / "context_auc.csv", index=False)
    print("\n3. mean |AUC - 0.5| over the 384 dimensions by context radius (cells); null = shuffled labels")
    for marker in MARKERS:
        part = context[context.marker == marker]
        pivot = part.pivot(index="radius", columns="stat", values="mean |AUC-0.5|")[list(STATS)]
        pivot.insert(0, "window_px", part.groupby("radius").window_px.first())
        pivot["best dim AUC (any stat)"] = part.groupby("radius")["best dim AUC"].max()
        pivot["null mean"] = part.groupby("radius")["null mean"].mean()
        pivot["null max"] = part.groupby("radius")["null max"].mean()
        print(f"\n{marker}:\n{pivot.round(3).to_string()}")

    # 4.
    m = F.normalize(torch.stack(features["mean"]), dim=1)
    cosine = (m @ m.T).numpy()
    patients = per_slide.slide.map(patient_id).to_numpy()
    same = (patients[:, None] == patients[None, :]) & ~np.eye(len(patients), dtype=bool)
    different = patients[:, None] != patients[None, :]
    patient = pd.DataFrame([
        {"comparison": "slide means, same patient", "pairs": int(same.sum() // 2),
         "mean cosine": cosine[same].mean() if same.any() else np.nan},
        {"comparison": "slide means, different patients", "pairs": int(different.sum() // 2),
         "mean cosine": cosine[different].mean()}])
    patient.to_csv(output / "patient_similarity.csv", index=False)
    print(f"\n4. Patient effect:\n{patient.round(3).to_string(index=False)}")

    # 5a.
    moran = torch.stack(features["moran"]).numpy()  # [slides, dims]
    moran_dim = moran.mean(0)
    homophily = [{"measure": "Moran's I, mean over dims and slides", "value": moran.mean()},
                 {"measure": "Moran's I over dims (slide mean): p10", "value": np.percentile(moran_dim, 10)},
                 {"measure": "Moran's I over dims (slide mean): median", "value": np.median(moran_dim)},
                 {"measure": "Moran's I over dims (slide mean): p90", "value": np.percentile(moran_dim, 90)},
                 {"measure": "Moran's I over slides (dim mean): p10", "value": np.percentile(moran.mean(1), 10)},
                 {"measure": "Moran's I over slides (dim mean): p90", "value": np.percentile(moran.mean(1), 90)}]
    slide_means = torch.stack(features["mean"]).numpy()
    for marker in MARKERS:
        informative = np.abs(dimension_auc(slide_means, per_slide[marker].to_numpy()) - 0.5)
        homophily.append({"measure": f"Spearman(Moran's I, |AUC-0.5| of slide mean), {marker}",
                          "value": spearmanr(moran_dim, informative).statistic})
    # 5b.
    for name in ("edge_homophily", "adjusted_homophily"):
        homophily += [{"measure": f"{name}: mean over slides", "value": per_slide[name].mean()},
                      {"measure": f"{name}: std over slides", "value": per_slide[name].std()}]
    homophily = pd.DataFrame(homophily)
    homophily.to_csv(output / "homophily.csv", index=False)
    totals = torch.stack(phenotype_edges)  # [slides, 3, PHENOTYPES]
    per_phenotype = pd.DataFrame({"phenotype": range(PHENOTYPES), "patch_share": totals[:, 0].mean(0).numpy(),
                                  "self_edge_fraction": (totals[:, 2].sum(0) / totals[:, 1].sum(0).clamp_min(1)).numpy()})
    share = mixing.view(PHENOTYPES, PHENOTYPES).sum(1) / mixing.sum()
    per_phenotype["chance_self_fraction"] = share.cpu().numpy()  # what a random arrangement would give
    per_phenotype.to_csv(output / "phenotype_homophily.csv", index=False)
    pd.DataFrame(mixing.view(PHENOTYPES, PHENOTYPES).cpu().numpy()).to_csv(output / "phenotype_mixing.csv")
    print(f"\n5. Homophily:\n{homophily.round(3).to_string(index=False)}")
    print(f"\n5b. Per phenotype (self_edge_fraction vs chance_self_fraction: > chance = compact regions):\n"
          f"{per_phenotype.round(3).to_string(index=False)}")

    # 6a / 6c.
    hop_columns = [f"ring_sim_k{k}" for k in RINGS] + [f"dirichlet_s{s}" for s in DIRICHLET_STEPS]
    hops = per_slide[hop_columns].agg(["mean", "std"]).T
    hops.loc["half_life_hop (median over slides)"] = [per_slide.half_life_hop.median(), np.nan]
    hops.to_csv(output / "hops.csv")
    print("\n6a. Cosine of a patch with its ring-k mean, slide-centred (0 = nothing beyond the slide); "
          "6c. Dirichlet energy after s averaging steps / input:")
    print(hops.round(3).to_string())
    print(f"half-life hop over slides: {per_slide.half_life_hop.describe().round(2).to_dict()}")
    # 6b.
    hop_auc = []
    for marker in MARKERS:
        y = per_slide[marker].to_numpy()
        for k in RINGS:
            hop_auc.append({"marker": marker, "ring_k": k, "ring_px": k * config.PATCH_SIZE,
                            **summarise(torch.stack(features[("ring", k)]).numpy(), y, rng)})
    hop_auc = pd.DataFrame(hop_auc)
    hop_auc.to_csv(output / "hop_auc.csv", index=False)
    print("\n6b. mean |AUC - 0.5| of the contrast |z_v - ring-k mean| by ring distance; null = shuffled labels")
    print(hop_auc.pivot(index="ring_k", columns="marker", values="mean |AUC-0.5|").join(
        hop_auc.groupby("ring_k")[["null mean"]].mean()).round(3).to_string())
    print(f"\nWritten to {output}")


if __name__ == "__main__":
    main()
