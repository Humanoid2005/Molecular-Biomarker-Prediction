"""Train a MIL model (--mil dtfd | abmil | clam) with 10-fold rotation over all slides. The slides are split
once into N_FOLDS (10) patient-level folds, stratified on the IDH1R132H / ATRX / p53 combination; model k tests on
fold k, validates on fold k + 1 and trains on the other 8 (80/10/10, as IPD-Brain). The models train together,
every slide read once per pass for all of them (pipeline.train_cross_validation), with one shared checkpoint epoch
(the best mean val AUC). Every slide is tested once, by the one model that never trained or validated on it;
cv_summary.csv has every fold, the mean and std, and the test metrics pooled over all slides.
Each model keeps its best checkpoint, val and test metrics and QuPath ROIs."""
import argparse
from datetime import datetime
from pathlib import Path
import torch
import config
from services.mil import build_model
from services.dataloader import load_folds, rotate_split, training_statistics
from services.pipeline import BioMarkerPredictor, seed_everything, train_cross_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mil", choices=list(config.MODELS), default=config.MODEL_TYPE, help="MIL model")
    parser.add_argument("--biomarker", choices=["IDH1R132H", "ATRX", "p53"], default=config.BIOMARKER)
    parser.add_argument("--embeddings", default=config.EMBEDDINGS_PATH)
    parser.add_argument("--labels", default=config.GT_CSV_PATH)
    parser.add_argument("--folds-file", help="Existing folds CSV, or where to create one")
    parser.add_argument("--folds", type=int, default=config.N_FOLDS, help="Number of folds when creating them")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--epochs", type=int, default=config.TRAIN["epochs"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--preload", action="store_true", help="Keep all slides in RAM (float16); uses 0 workers")
    parser.add_argument("--no-rois", action="store_true", help="Metrics only, no QuPath ROIs")
    args = parser.parse_args()
    if args.preload:
        args.workers = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output or Path(config.ROOT) / "metrics" / f"{args.mil}_{args.biomarker.lower()}" / run
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory must be empty")
    folds_path = args.folds_file or str(Path(config.ROOT) / "splits" /
                                        f"folds_{args.biomarker.lower()}_all{args.folds}.csv")
    folds = load_folds(args.labels, args.embeddings, args.biomarker, folds_path, n_folds=args.folds, seed=args.seed)
    dataset_kwargs = dict(preload=args.preload, patch_size=config.PATCH_SIZE, max_instances=config.MAX_INSTANCES)
    kwargs = dict(config.MODELS[args.mil])
    settings = dict(config.TRAIN, epochs=args.epochs)
    names = lambda ds: [Path(p).name for p, _ in ds.datapoints]
    moments = {}

    runs = []  # (k, predictor, train set, val set, test set)
    for k in range(len(folds)):
        seed_everything(args.seed)
        train_set, val_set, test_set = rotate_split(folds, k, **dataset_kwargs)  # test = fold k, val = fold k + 1
        model = build_model(args.mil, **kwargs)
        # Standardisation comes from this model's training slides only.
        mean, std = training_statistics(train_set, num_workers=args.workers, cache=moments)
        model.set_standardisation(mean, std)

        # Saved in the checkpoint, so evaluate.py can rebuild the model and the val and test sets.
        metadata = dict(model_type=args.mil, model=kwargs, biomarker=args.biomarker, seed=args.seed, fold=k,
                        patch_size=config.PATCH_SIZE, max_instances=config.MAX_INSTANCES,
                        embeddings_path=str(Path(args.embeddings).resolve()),
                        labels_path=str(Path(args.labels).resolve()), folds_path=str(Path(folds_path).resolve()),
                        train=settings, val_slides=names(val_set), test_slides=names(test_set))
        predictor = BioMarkerPredictor(model, device, str(output / f"fold_{k}"), config.PATCH_SIZE, metadata, **settings)
        runs.append((k, predictor, train_set, val_set, test_set))

    # Every slide read once per pass for all models; one checkpoint epoch (best mean val AUC).
    summary = train_cross_validation(runs, settings, device, output, num_workers=args.workers, seed=args.seed,
                                     rois=not args.no_rois, patch_size=config.PATCH_SIZE,
                                     epochs_per_pass=config.CV_EPOCHS_PER_PASS)
    summary.to_csv(output / "cv_summary.csv")
    print(f"\nRotation ({len(folds)} folds): val AUC {summary.loc['mean', 'val AUC']:.4f} +- "
          f"{summary.loc['std', 'val AUC']:.4f} | test AUC {summary.loc['mean', 'test AUC']:.4f} +- "
          f"{summary.loc['std', 'test AUC']:.4f} | pooled test AUC (all {sum(map(len, folds))} slides) "
          f"{summary.loc['pooled', 'test AUC']:.4f}")
    print(f"Per-fold metrics: {output / 'cv_summary.csv'}")


if __name__ == "__main__":
    main()
