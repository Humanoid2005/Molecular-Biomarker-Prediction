"""Train a MIL model on the patient-level stratified folds.
--mode rotate: 10 folds over all slides, no held-out test set; model k tests on fold k, validates on fold k + 1
and trains on the other 8 (80/10/10, as IPD-Brain), all trained epoch by epoch with one shared checkpoint epoch;
every slide is tested once, and cv_summary.csv has every fold, the mean and std, and the test metrics pooled
over all slides.
--mode cv: one model per fold (val = that fold, train = the others), trained epoch by epoch across the folds
(epoch 1 of every fold, then epoch 2 of every fold, ...); cv_summary.csv has every fold, the mean
and std, and the test metrics of the fold models' mean probability (ensemble).
--mode train-val: one model, val = fold 0 and train = the other folds (an 80:20 patient-level split of the
non-test slides with 5 folds); summary.csv.
Each model keeps its best checkpoint, val and test metrics and QuPath ROIs."""
import argparse
import os
from datetime import datetime
from pathlib import Path
import pandas as pd
import torch
import config
from services.mil import build_model
from services.dataloader import (SlideDataset, fold_split, load_folds, make_loader, print_split, protein_thresholds,
                                 training_statistics)
from services.pipeline import (BioMarkerPredictor, ensemble_probs, report, seed_everything, train_cross_validation,
                               train_rotation)

# Every loader worker holds pipes and shared-memory handles: 10 folds' loaders ran out of the default soft limit
# of open files ("Too many open files"), so it is raised to the hard limit.
if os.name != "nt":
    import resource
    resource.setrlimit(resource.RLIMIT_NOFILE, (resource.getrlimit(resource.RLIMIT_NOFILE)[1],) * 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(config.MODELS), default=config.MODEL_TYPE)
    parser.add_argument("--mode", choices=["rotate", "cv", "train-val"], default=config.MODE,
                        help="rotate: model k tests on fold k, validates on fold k + 1, trains on the rest (no "
                             "held-out test set); cv: one model per fold; train-val: one model, val = fold 0")
    parser.add_argument("--biomarker", choices=["IDH1R132H", "ATRX", "p53"], default=config.BIOMARKER)
    parser.add_argument("--embeddings", default=config.EMBEDDINGS_PATH)
    parser.add_argument("--labels", default=config.GT_CSV_PATH)
    parser.add_argument("--gigatime", default=config.GIGATIME_PATH, help="GigaTIME-flash protein summaries")
    parser.add_argument("--folds-file", help="Existing folds CSV, or where to create one")
    parser.add_argument("--folds", type=int, help="Number of folds when creating them (default: ROTATE_FOLDS "
                                                  "for rotate, N_FOLDS otherwise)")
    parser.add_argument("--test-from", help="Train/val/test split CSV whose test slides become the test set")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--epochs", type=int, default=config.TRAIN["epochs"])
    parser.add_argument("--workers", type=int, default=0 if os.name == "nt" else 4,
                        help="Slide-loading worker processes (default 0 on Windows: each spawned worker is a separate "
                             "Python process with its own torch, 4 per loader ran a 16 GB machine out of memory)")
    parser.add_argument("--preload", action="store_true", help="Keep all slides in RAM (float16); uses 0 workers")
    parser.add_argument("--no-rois", action="store_true", help="Metrics only, no QuPath ROIs")
    args = parser.parse_args()
    if args.preload:
        args.workers = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = args.output or Path(config.ROOT) / "metrics" / f"{args.model}_{args.biomarker.lower()}" / run
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory must be empty")
    rotate = args.mode == "rotate"
    n_folds = args.folds or (config.ROTATE_FOLDS if rotate else config.N_FOLDS)
    default_folds = f"folds_{args.biomarker.lower()}" + (f"_all{n_folds}.csv" if rotate else ".csv")
    folds_path = args.folds_file or str(Path(config.ROOT) / "splits" / default_folds)
    folds, test = load_folds(args.labels, args.embeddings, args.biomarker, folds_path, n_folds=n_folds,
                             seed=args.seed, test_from=args.test_from, show=args.mode != "train-val",
                             holdout=not rotate)
    if args.mode == "train-val":  # one model: val = fold 0, train = the other folds
        print_split(f"{args.biomarker} train-val split ({folds_path})",
                    {"train": [dp for fold in folds[1:] for dp in fold], "val": folds[0], "test": test})
    dataset_kwargs = dict(preload=args.preload, patch_size=config.PATCH_SIZE, max_instances=config.MAX_INSTANCES,
                          gigatime_path=args.gigatime, protein_columns=config.PROTEIN_COLUMNS)
    test_set = SlideDataset(test, **dataset_kwargs)
    kwargs = dict(config.MODELS[args.model])
    settings = dict(config.TRAIN, epochs=args.epochs)
    names = lambda ds: [Path(p).name for p, _ in ds.datapoints]
    moments, rows, fold_models, thresholds = {}, [], [], []

    ks = range(len(folds)) if args.mode != "train-val" else [0]  # train-val: fold 0 is val, the other folds train
    # rotate: no per-fold loaders; train_rotation reads every slide once per pass for all models.
    fold_sets = [SlideDataset(fold, **dataset_kwargs) for fold in folds] if rotate else None
    test_loader = None if rotate else make_loader(test_set, num_workers=args.workers)
    runs = []  # (k, predictor, train / val / test loaders (None in rotate), train set, val set, test set)
    for k in ks:
        seed_everything(args.seed)
        if rotate:  # test = fold k, val = fold k + 1, train = the other folds
            v = (k + 1) % len(folds)
            train_set = SlideDataset([dp for j, fold in enumerate(folds) if j not in (k, v) for dp in fold],
                                     **dataset_kwargs)
            val_set, fold_test = fold_sets[v], fold_sets[k]
        else:
            train_set, val_set = fold_split(folds, k, **dataset_kwargs)
            fold_test, val_loader, fold_test_loader = test_set, make_loader(val_set, num_workers=args.workers), test_loader
        model = build_model(args.model, **kwargs)
        # Standardisation comes from this fold's training slides only.
        mean, std = training_statistics(train_set, num_workers=args.workers, cache=moments)
        model.set_standardisation(mean, std)
        # Group thresholds b_k from this fold's training slides only.
        model.set_thresholds(protein_thresholds(train_set, mean, std, kwargs["in_dim"], kwargs["quantile"],
                                                seed=args.seed))

        # Saved in the checkpoint, so evaluate.py can rebuild the model and the val and test sets.
        metadata = dict(model_type=args.model, model=kwargs, biomarker=args.biomarker, seed=args.seed, fold=k,
                        patch_size=config.PATCH_SIZE, max_instances=config.MAX_INSTANCES,
                        embeddings_path=str(Path(args.embeddings).resolve()),
                        gigatime_path=str(Path(args.gigatime).resolve()), protein_columns=config.PROTEIN_COLUMNS,
                        labels_path=str(Path(args.labels).resolve()), folds_path=str(Path(folds_path).resolve()),
                        train=settings, val_slides=names(val_set), test_slides=names(fold_test))
        predictor = BioMarkerPredictor(model, device, str(output / f"fold_{k}"), config.PATCH_SIZE, metadata, **settings)
        # Class-balanced WeightedRandomSampler over this fold's training slides; test AUC per epoch: logged only.
        loaders = None if rotate else (make_loader(train_set, training=True, num_workers=args.workers, seed=args.seed),
                                       val_loader, fold_test_loader)
        runs.append((k, predictor, loaders, train_set, val_set, fold_test))

    if rotate:  # every slide's test prediction, from the model that tested it (with that model's threshold)
        summary = train_rotation([(k, p, tr, va, te) for k, p, _, tr, va, te in runs], settings, device, str(output),
                                 num_workers=args.workers, seed=args.seed, rois=not args.no_rois,
                                 patch_size=config.PATCH_SIZE)
        summary.to_csv(output / "cv_summary.csv")
        print(f"\nRotation ({len(folds)} folds): val AUC {summary.loc['mean', 'val AUC']:.4f} +- "
              f"{summary.loc['std', 'val AUC']:.4f} | test AUC {summary.loc['mean', 'test AUC']:.4f} +- "
              f"{summary.loc['std', 'test AUC']:.4f} | pooled test AUC (all {sum(len(f) for f in folds)} slides) "
              f"{summary.loc['pooled', 'test AUC']:.4f}")
        print(f"Per-fold metrics: {output / 'cv_summary.csv'}")
        return
    if args.mode == "train-val":
        runs[0][1].fit(*runs[0][2])
    else:
        train_cross_validation([(k, p, l) for k, p, l, *_ in runs], settings, device, output, ensemble=True)

    for k, predictor, loaders, _, val_set, fold_test in runs:
        if args.mode != "train-val":
            print(f"\n=== Fold {k + 1}/{len(folds)} ===")
            predictor.finish(loaders[1])
        row = {"fold": k}
        for split, loader in (("val", loaders[1]), ("test", loaders[2])):
            metrics = predictor.evaluate(loader, split, rois=not args.no_rois)
            row.update({f"{split} {name}": value for name, value in metrics.items()})
        rows.append(row)
        fold_models.append(predictor.model)
        thresholds.append(predictor.threshold)

    summary = pd.DataFrame(rows).set_index("fold")
    if args.mode == "train-val":
        summary.to_csv(output / "summary.csv")
        print(f"\nTrain-val: val AUC {summary.loc[0, 'val AUC']:.4f} | test AUC {summary.loc[0, 'test AUC']:.4f}")
        print(f"Metrics: {output / 'summary.csv'}")
        return
    summary.loc["mean"], summary.loc["std"] = summary.mean(), summary.std()
    # The mean probability of the fold models on the test slides (threshold: mean of the folds' thresholds).
    probs, labels, slide_names = ensemble_probs(fold_models, test_loader, device)
    ensemble = report(labels, probs, slide_names, str(output / "ensemble" / "test"), "ensemble test",
                      float(sum(thresholds) / len(thresholds)))
    summary.loc["ensemble"] = pd.Series({f"test {name}": value for name, value in ensemble.items()})
    summary.to_csv(output / "cv_summary.csv")
    print(f"\nCross-validation ({len(folds)} folds): val AUC {summary.loc['mean', 'val AUC']:.4f} +- "
          f"{summary.loc['std', 'val AUC']:.4f} | test AUC {summary.loc['mean', 'test AUC']:.4f} +- "
          f"{summary.loc['std', 'test AUC']:.4f} | ensemble of the {len(folds)} fold models: test AUC "
          f"{summary.loc['ensemble', 'test AUC']:.4f}")
    print(f"Per-fold metrics: {output / 'cv_summary.csv'}")

if __name__ == "__main__":
    main()
