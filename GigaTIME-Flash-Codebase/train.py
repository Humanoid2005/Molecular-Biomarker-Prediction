"""Train a MIL model on a fixed 70/10/20 train / val / test split. The slides are split once into N_FOLDS (10)
patient-level folds, stratified on the IDH1R132H / ATRX / p53 combination; VAL_FOLDS (fold 7) are the val slides,
TEST_FOLDS (folds 8, 9) the test slides, the other 7 folds train (pipeline.train_split). Writes the best
checkpoint (best val AUC), val and test metrics on the full slides, QuPath ROIs and summary.csv."""
import argparse
import os
from datetime import datetime
from pathlib import Path
import pandas as pd
import torch
import config
from services.mil import MODELS, build_model
from services.dataloader import SlideDataset, fixed_split, load_folds, training_statistics
from services.pipeline import BioMarkerPredictor, seed_everything, train_split
from utils.nas_fs_adaptor import is_remote

# Every loader worker holds pipes and shared-memory handles, so the open-file soft limit is raised to the hard
# limit ("Too many open files").
if os.name != "nt":
    import resource
    resource.setrlimit(resource.RLIMIT_NOFILE, (resource.getrlimit(resource.RLIMIT_NOFILE)[1],) * 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(config.MODELS), default=config.MODEL_TYPE)
    parser.add_argument("--biomarker", choices=["IDH1R132H", "ATRX", "p53"], default=config.BIOMARKER)
    parser.add_argument("--embeddings", default=config.EMBEDDINGS_PATH, help='Local folder or NAS "//server/share/..."')
    parser.add_argument("--labels", default=config.GT_CSV_PATH)
    parser.add_argument("--folds-file", help="Existing folds CSV, or where to create one")
    parser.add_argument("--folds", type=int, default=config.N_FOLDS, help="Number of folds when creating them")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--epochs", type=int, default=config.TRAIN["epochs"])
    parser.add_argument("--workers", type=int, default=4, help="Slides read in parallel for the statistics")
    parser.add_argument("--no-rois", action="store_true", help="Metrics only, no QuPath ROIs")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output or Path(config.ROOT) / "metrics" / f"{args.model}_{args.biomarker.lower()}" / run
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory must be empty")
    folds_path = args.folds_file or str(Path(config.ROOT) / "splits" /
                                        f"folds_{args.biomarker.lower()}_all{args.folds}.csv")
    folds = load_folds(args.labels, args.embeddings, args.biomarker, folds_path, n_folds=args.folds, seed=args.seed)
    kwargs = dict(config.MODELS[args.model])
    settings = dict(config.TRAIN, epochs=args.epochs)
    names = lambda ds: [Path(p).name for p, _ in ds.datapoints]
    embeddings_path = args.embeddings if is_remote(args.embeddings) else str(Path(args.embeddings).resolve())
    seed_everything(args.seed)
    train_set, val_set, test_set = fixed_split(folds, config.VAL_FOLDS, config.TEST_FOLDS, patch_size=config.PATCH_SIZE,
                                               max_instances=config.MAX_INSTANCES,
                                               train_patches=kwargs.get("train_patches", 0),
                                               connected=getattr(MODELS[args.model], "connected_training", False))
    print(f"Split: train {len(train_set)} / val {len(val_set)} / test {len(test_set)} slides")
    model = build_model(args.model, **kwargs)
    # Standardisation comes from the training slides only (no labels, no val/test slides), from STATS_PATCHES
    # random patches per slide.
    stats_set = SlideDataset(train_set.datapoints, config.PATCH_SIZE, config.MAX_INSTANCES, config.STATS_PATCHES)
    mean, std = training_statistics(stats_set, num_workers=args.workers)
    model.set_standardisation(mean, std)
    print(f"Input std range {std.min():.4f}-{std.max():.4f}")

    # Saved in the checkpoint, so evaluate.py can rebuild the model and the val and test sets.
    metadata = dict(model_type=args.model, model=kwargs, biomarker=args.biomarker, seed=args.seed,
                    patch_size=config.PATCH_SIZE, max_instances=config.MAX_INSTANCES,
                    embeddings_path=embeddings_path, labels_path=str(Path(args.labels).resolve()),
                    folds_path=str(Path(folds_path).resolve()), val_folds=config.VAL_FOLDS,
                    test_folds=config.TEST_FOLDS, train=settings,
                    val_slides=names(val_set), test_slides=names(test_set))
    predictor = BioMarkerPredictor(model, device, str(output), config.PATCH_SIZE, metadata, **settings)
    metrics = train_split(predictor, train_set, val_set, test_set, settings, device, config.STAGE_DIR,
                          config.STAGE_GB, seed=args.seed, rois=not args.no_rois, patch_size=config.PATCH_SIZE,
                          eval_patches=config.VAL_PATCHES)
    summary = pd.DataFrame(metrics).T
    summary.to_csv(output / "summary.csv")
    print(f"\nval AUC {metrics['val']['AUC']:.4f} | test AUC {metrics['test']['AUC']:.4f} ({len(test_set)} slides)")
    print(f"Metrics: {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
