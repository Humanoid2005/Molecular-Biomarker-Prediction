import os
import json
import numpy as np
import torch
from tqdm import tqdm
import shapely
from shapely.geometry import box, Polygon
from shapely.ops import unary_union

ROI_CLASS = "High Importance ROI"
ROI_CLASS_COLOR = [255, 0, 0]


def roi_feature(rings, color, measurements):
    # QuPath needs a colour on the classification and measurements as a {name: value} map.
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": rings},
        "properties": {
            "objectType": "annotation",
            "color": [int(c) for c in color],
            "classification": {"name": ROI_CLASS, "color": ROI_CLASS_COLOR},
            "measurements": {k: float(v) for k, v in measurements.items()},
        },
    }


def square(x, y, size):
    return [[[x, y], [x + size, y], [x + size, y + size], [x, y + size], [x, y]]]


def heat_color(t):
    # Yellow (low) -> red (high).
    return (255, int(255 * (1 - t)), 0)


def rank_fraction(values):
    # 0 for the lowest value, 1 for the highest; importance is heavy-tailed, so rank beats value.
    return np.argsort(np.argsort(values)) / max(1, len(values) - 1)


class Visualiser:
    """Per slide, from patch importance = model.patch_scores, writes:
      qupath_rois/          top patches as QuPath GeoJSON
      qupath_merged_rois/   coarse regions (region_patches x region_patches patches) scored by mean
                            importance; the top regions binned by rank, touching regions merged
    """

    def __init__(self, model, device, output_dir, patch_size=256, top_fraction=0.01, num_bins=5,
                 region_patches=8, region_fraction=0.05, min_region_tissue=0.5):
        self.model = model
        self.device = device
        self.patch_dir = os.path.join(output_dir, "qupath_rois")
        self.merged_dir = os.path.join(output_dir, "qupath_merged_rois")
        self.patch_size = patch_size
        self.top_fraction = top_fraction
        self.num_bins = num_bins
        self.region_patches = region_patches
        self.region_fraction = region_fraction
        self.min_region_tissue = min_region_tissue

    def importance(self, embeddings, coordinates):
        self.model.eval()
        return self.model.patch_scores(embeddings, coordinates).cpu().numpy()

    def save_rois(self, loader):
        for d in (self.patch_dir, self.merged_dir):
            os.makedirs(d, exist_ok=True)
        for data, label in tqdm(loader, desc="Extracting ROIs"):
            coordinates = data["coordinates"][0].to(self.device)
            scores = self.importance(data["embeddings"][0], coordinates)  # encoder moves chunks to the GPU
            xy = data["coordinates"][0].numpy().astype(int)
            self.write_geojson(f"{data['slide_name'][0]}_gt_{int(label.item())}", xy, scores)

    def top_mask(self, scores):
        # Exactly the k highest-scoring patches, even when scores tie.
        k = max(1, int(self.top_fraction * len(scores)))
        top = np.zeros(len(scores), dtype=bool)
        top[np.argsort(scores)[-k:]] = True
        return top

    def write_geojson(self, name, xy, scores):
        # A NaN score would select no patches and write NaN, which is not valid JSON; count it as 0.
        scores = np.nan_to_num(scores, nan=0.0)
        # Top patches, coloured by importance rank among them.
        selected = np.flatnonzero(self.top_mask(scores))
        patches = [
            roi_feature(square(int(xy[i, 0]), int(xy[i, 1]), self.patch_size), heat_color(ti), {"ImportanceScore": scores[i]})
            for i, ti in zip(selected, rank_fraction(scores[selected]))
        ]
        self._write(os.path.join(self.patch_dir, f"{name}_rois.geojson"), patches)
        self._write(os.path.join(self.merged_dir, f"{name}_merged_rois.geojson"), self._merged(xy, scores))

    def _merged(self, xy, scores):
        # Square regions of region_patches^2 patches scored by mean importance (mostly empty regions
        # skipped); the top ones are binned by rank and touching regions in a bin merged.
        r = self.patch_size * self.region_patches
        cells, cell_of, counts = np.unique(xy // r, axis=0, return_inverse=True, return_counts=True)
        cell_of = cell_of.ravel()
        mean = np.bincount(cell_of, weights=scores) / counts
        eligible = np.flatnonzero(counts >= self.min_region_tissue * self.region_patches ** 2)
        if len(eligible) == 0:
            eligible = np.arange(len(cells))
        k = max(1, int(round(self.region_fraction * len(eligible))))
        chosen = eligible[np.argsort(mean[eligible])[-k:]]
        bins = np.minimum((rank_fraction(mean[chosen]) * self.num_bins).astype(int), self.num_bins - 1)
        features = []
        for b in np.unique(bins):
            members = chosen[bins == b]
            color = heat_color(b / max(1, self.num_bins - 1))
            union = unary_union([box(x * r, y * r, (x + 1) * r, (y + 1) * r) for x, y in cells[members]])
            polygons = [g for g in getattr(union, "geoms", [union]) if isinstance(g, Polygon) and not g.is_empty]
            cell_idx, poly_idx = shapely.STRtree(polygons).query(shapely.points((cells[members] + 0.5) * r), predicate="within")
            groups = np.split(cell_idx[np.argsort(poly_idx, kind="stable")],
                              np.cumsum(np.bincount(poly_idx, minlength=len(polygons)))[:-1])
            for poly, idx in zip(polygons, groups):
                inside = scores[np.isin(cell_of, members[idx])]
                rings = [[[int(round(x)), int(round(y))] for x, y in ring.coords] for ring in [poly.exterior, *poly.interiors]]
                features.append(roi_feature(rings, color, {
                    "ImportanceBin": b + 1,
                    "ImportanceScore": inside.mean(),
                    "MaxImportanceScore": inside.max(),
                    "NumRegions": len(idx),
                    "NumPatches": len(inside),
                }))
        return features

    @staticmethod
    def _write(path, features):
        with open(path, "w") as f:
            # allow_nan=False: fail here rather than write NaN, which QuPath cannot parse.
            f.write(json.dumps({"type": "FeatureCollection", "features": features}, allow_nan=False))
