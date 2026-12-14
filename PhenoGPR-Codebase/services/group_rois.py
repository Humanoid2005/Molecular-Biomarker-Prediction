"""QuPath GeoJSON per slide of the GigaTIME protein group each patch belongs to (PhenoGPR's fixed memberships M),
straight from the GigaTIME summaries (config.GIGATIME_PATH), no checkpoint.

Same formula as PhenoGPR.memberships: S_vk = sigmoid((z_vk - b_k) / tau), z = protein standardised with the mean /
std over every patch, b_k = 90th percentile of z (3000 random patches per slide, as dataloader.protein_thresholds),
tau = 0.5 / ln 9, None_v = prod_k (1 - S_vk). Statistics are over all slides (training uses each fold's training
slides, so the groups differ slightly from a fold model's). A patch is drawn in its strongest group (argmax over the
21 proteins and "None"); one QuPath class per group, touching patches merged.

Run (from this folder): python group_rois.py [--out group_rois]
Output: <out>/<slide>_gt_<label>_groups.geojson
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import shapely
import torch
from shapely.geometry import Polygon
from tqdm import tqdm

import config
from services.dataloader import parse_coordinates, read_labels

QUANTILE, TAU, SAMPLE = 0.9, 0.5 / math.log(9), 3000
# 22 distinct colours: 21 proteins, then grey for "None".
COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
          (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
          (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195), (128, 128, 0), (255, 215, 180),
          (0, 0, 128), (0, 0, 0), (255, 255, 255), (128, 128, 128)]


def load(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    start, end = config.PROTEIN_COLUMNS
    return data, data["embeddings"][:, start:end].double()


def statistics(paths):
    """-> (mean, std, b) [proteins] over all patches of all slides; b from SAMPLE random patches per slide."""
    generator = torch.Generator().manual_seed(0)
    total, total_sq, n, sample = 0, 0, 0, []
    for path in tqdm(paths, desc="Statistics"):
        x = load(path)[1]
        total, total_sq, n = total + x.sum(0), total_sq + (x * x).sum(0), n + len(x)
        sample.append(x[torch.randperm(len(x), generator=generator)[:SAMPLE]])
    mean = total / n
    std = (total_sq / n - mean * mean).clamp_min(0).sqrt().clamp_min(1e-4)
    b = torch.quantile((torch.cat(sample) - mean) / std, QUANTILE, dim=0)
    return mean, std, b


def group_features(xy, m, names, patch_size):
    """One feature per merged polygon of the patches whose strongest group is k."""
    group = m.argmax(1)
    features = []
    for k in np.unique(group):
        inside = group == k
        squares = shapely.box(xy[inside, 0], xy[inside, 1], xy[inside, 0] + patch_size, xy[inside, 1] + patch_size)
        union = shapely.coverage_union_all(squares)  # grid squares only touch: coverage union is exact and fast
        for poly in [g for g in getattr(union, "geoms", [union]) if isinstance(g, Polygon) and not g.is_empty]:
            rings = [[[int(round(x)), int(round(y))] for x, y in r.coords] for r in [poly.exterior, *poly.interiors]]
            features.append({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": rings},
                "properties": {
                    "objectType": "annotation",
                    "color": list(COLORS[k]),
                    "classification": {"name": names[k], "color": list(COLORS[k])},
                    "measurements": {"NumPatches": int(round(poly.area / patch_size ** 2))},
                },
            })
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gigatime", default=config.GIGATIME_PATH)
    parser.add_argument("--labels", default=config.GT_CSV_PATH)
    parser.add_argument("--biomarker", default=config.BIOMARKER)
    parser.add_argument("--out", type=Path, default=Path("group_rois"))
    args = parser.parse_args()
    labels = read_labels(args.labels, args.biomarker)
    paths = sorted(p for p in Path(args.gigatime).glob("*.pth") if p.stem in labels)
    if not paths:
        raise SystemExit(f"No labelled slides in {args.gigatime}")
    os.makedirs(args.out, exist_ok=True)

    mean, std, b = statistics(paths)
    for path in tqdm(paths, desc="Groups"):
        data, x = load(path)
        s = torch.sigmoid(((x - mean) / std - b) / TAU)
        m = torch.cat([s, torch.prod(1 - s, 1, keepdim=True)], 1).numpy()
        names = list(data.get("protein_names") or [f"protein_{i}" for i in range(s.shape[1])])[:s.shape[1]] + ["None"]
        xy = (data["coordinates"] if "coordinates" in data else parse_coordinates(data["patch_names"])).numpy()
        features = group_features(xy.astype(np.int64), m, names, config.PATCH_SIZE)
        with open(args.out / f"{path.stem}_gt_{int(labels[path.stem])}_groups.geojson", "w") as f:
            json.dump({"type": "FeatureCollection", "features": features}, f, allow_nan=False)
    print(f"Wrote {len(paths)} slides to {args.out}")


if __name__ == "__main__":
    main()
