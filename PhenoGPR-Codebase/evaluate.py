"""Re-score a best.pth on its val or test slides and (re)write their QuPath ROIs next to it."""
import argparse
import os
from pathlib import Path
import torch
from services.mil import build_model
from services.dataloader import read_labels, SlideDataset, make_loader
from services.pipeline import BioMarkerPredictor, seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="best.pth printed at the end of train.py")
    parser.add_argument("--embeddings", help="Embedding folder, if it moved since training")
    parser.add_argument("--labels", help="Ground-truth CSV, if it moved since training")
    parser.add_argument("--gigatime", help="GigaTIME-flash summary folder, if it moved since training")
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4,
                        help="Slide-loading worker processes (default 0 on Windows: each spawned worker is a separate "
                             "Python process with its own torch, 4 per loader ran a 16 GB machine out of memory)")
    parser.add_argument("--no-rois", action="store_true", help="Metrics only, no QuPath ROIs")
    args = parser.parse_args()

    meta = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["metadata"]
    seed_everything(meta["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embeddings = args.embeddings or meta["embeddings_path"]
    labels = read_labels(args.labels or meta["labels_path"], meta["biomarker"])
    dataset = SlideDataset([(str(Path(embeddings) / name), labels[Path(name).stem])
                            for name in meta[f"{args.split}_slides"]], patch_size=meta["patch_size"],
                            max_instances=meta["max_instances"], gigatime_path=args.gigatime or meta["gigatime_path"],
                            protein_columns=tuple(meta["protein_columns"]))
    predictor = BioMarkerPredictor(build_model(meta["model_type"], **meta["model"]), device,
                                   str(args.checkpoint.parent), meta["patch_size"], meta)
    predictor.load(str(args.checkpoint))
    # Same folder as train.py's output for this split, so the ROIs are replaced, not duplicated.
    predictor.evaluate(make_loader(dataset, num_workers=args.workers), args.split, rois=not args.no_rois)


if __name__ == "__main__":
    main()
