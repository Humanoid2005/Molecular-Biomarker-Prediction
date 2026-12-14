import copy
import math
import shutil
import os
import json
import random
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import MultiStepLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from tqdm import tqdm
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score, recall_score,
                             average_precision_score, balanced_accuracy_score, confusion_matrix)
from torch.utils.data import DataLoader
from services.dataloader import SlideDataset
from services.visualise import Visualiser


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_threshold(labels, probs):
    """The probability that gives the best balanced accuracy on these slides."""
    labels, probs = np.asarray(labels), np.asarray(probs)
    return float(max(np.unique(probs), key=lambda t: balanced_accuracy_score(labels, probs >= t)))


class BioMarkerPredictor:
    """Trains, evaluates and saves a MIL model. The raw weights are validated and saved, as in DTFD-MIL and
    IPD-Brain; with ema_decay set, an exponential moving average of the weights (decay ema_decay per step) is
    validated and saved instead, and the raw weights' val loss and AUC are only logged. Each optimizer step
    averages the gradients of slides_per_step slides (1 = one step per slide, 0 = all training slides: one
    full-batch step per epoch).

    The only checkpoint is best.pth: the selected weights of the epoch with the best validation AUC (in
    cross-validation: the best mean val AUC over the folds, the same epoch for every fold), and the
    threshold chosen on the validation slides.

    Writes under output: best.pth, history.csv, and per split metrics.json, predictions.csv,
    qupath_rois/ and qupath_merged_rois/.
    """

    def __init__(self, model, device, output, patch_size=256, metadata=None, epochs=200, lr=1e-4,
                 weight_decay=1e-4, lr_step=90, lr_decay=0.2, patience=20, min_epochs=85, max_grad_norm=5.0, ema_decay=0.999,
                 slides_per_step=4):
        self.model = model.to(device)
        self.device = device
        self.output = output
        self.patch_size = patch_size
        self.threshold = 0.5
        self.metadata = metadata or {}
        self.epochs = epochs
        self.patience = patience
        self.min_epochs = min_epochs
        self.max_grad_norm = max_grad_norm
        self.slides_per_step = slides_per_step
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = MultiStepLR(self.optimizer, milestones=[lr_step], gamma=lr_decay)
        # Built after set_standardisation, so the EMA copy has the standardisation buffers too.
        self.ema = AveragedModel(self.model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay), use_buffers=True) \
            if ema_decay else None
        self.selected = self.ema.module if self.ema is not None else self.model  # validated and saved
        self.best_auc, self.best_epoch, self.history = -1.0, 0, []
        os.makedirs(output, exist_ok=True)
        print(f"{type(model).__name__}: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trained parameters")

    def _inputs(self, data, label):
        return (data["embeddings"][0].to(self.device, non_blocking=True),
                data["coordinates"][0].to(self.device, non_blocking=True), label.to(self.device, non_blocking=True))

    def keep(self, val_auc, model=None, epoch=None):
        """Save model (default: the current selected weights) as best.pth, the checkpoint of epoch (default:
        the last logged one)."""
        self.best_auc, self.best_epoch = val_auc, epoch or len(self.history)
        self.save(os.path.join(self.output, "best.pth"), model or self.selected)

    def start_epoch(self, uses):
        """Before a training epoch of `uses` slide visits (a slide the sampler drew twice counts twice)."""
        self.model.train()
        self.optimizer.zero_grad()
        self._uses, self._seen, self._previous = uses, 0, None
        self._losses, self._probs, self._labels = [], [], []

    def train_slide(self, embeddings, coordinates, label, repeats=1):
        """Train on one slide (tensors on the device), `repeats` times (each draw sees fresh random patches).
        One optimizer step per slides_per_step visits: their gradients are averaged, the same update as a
        batch of them (slides_per_step=1: one step per slide, as in DTFD-MIL and IPD-Brain; 0: full batch).
        The manifold-mixup partner is the previous slide trained on."""
        per_step = self.slides_per_step or self._uses
        for _ in range(repeats):
            prob, loss = self.model(embeddings, coordinates, label, mix=self._previous)
            start = self._seen - self._seen % per_step
            (loss / min(per_step, self._uses - start)).backward()  # the last group may be smaller
            self._seen += 1
            if self._seen == self._uses or self._seen % per_step == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm, error_if_nonfinite=True)
                self.optimizer.step()
                self.optimizer.zero_grad()
                if self.ema is not None:
                    self.ema.update_parameters(self.model)
            self._losses.append(loss.item())
            self._probs.append(prob.item())
            self._labels.append(label.item())
        self._previous = (embeddings, label)

    def end_epoch(self, epochs=1):
        """After training `epochs` epochs (one pass): one learning-rate schedule step per epoch.
        -> dict(train_loss, train_auc) over them."""
        for _ in range(epochs):
            self.scheduler.step()
        auc = roc_auc_score(self._labels, self._probs) if len(set(self._labels)) == 2 else float("nan")
        return dict(train_loss=float(np.mean(self._losses)), train_auc=auc)

    def log_epoch(self, row, tag=""):
        """Append an epoch's metrics to history.csv and print them."""
        self.history.append(row)
        pd.DataFrame(self.history).to_csv(os.path.join(self.output, "history.csv"), index=False)
        diagnostics = {k[4:]: v for k, v in row.items() if k.startswith("val_") and k[4:] not in ("loss", "auc")}
        print(f"{tag}Epoch {row['epoch']}: train loss {row['train_loss']:.4f} AUC {row['train_auc']:.4f} | "
              f"val loss {row['val_loss']:.4f} AUC {row['val_auc']:.4f} | raw val loss {row['raw_val_loss']:.4f} "
              f"AUC {row['raw_val_auc']:.4f} | test loss {row['test_loss']:.4f} AUC {row['test_auc']:.4f} | "
              + ", ".join(f"{k} {v:.3f}" for k, v in diagnostics.items()))

    def finish(self, val_loader=None, val=None):
        """Load best.pth, choose the threshold on the val slides and save it with the checkpoint. val:
        (probabilities, labels) of the best epoch's weights on the val slides, already computed (read-once
        cross-validation), instead of reading val_loader again."""
        model_path = os.path.join(self.output, "best.pth")
        self.load(model_path)
        val_probs, val_labels = val if val is not None else self.collect(val_loader)[1:3]
        self.threshold = choose_threshold(val_labels, val_probs)
        self.metadata.update(best_epoch=self.best_epoch, val_auc=self.best_auc)
        self.save(model_path)
        print(f"Best val AUC {self.best_auc:.4f} (epoch {self.best_epoch}); threshold {self.threshold:.4f}; "
              f"saved to {model_path}")

    @torch.no_grad()
    def collect(self, loader, model=None, diagnostics=False):
        """-> (mean loss, probabilities, labels, slide names), plus the mean of model.diagnostics over the
        slides when diagnostics=True."""
        model = model or self.model
        model.eval()
        losses, probs, labels, names, diags = [], [], [], [], []
        for data, label in tqdm(loader, desc="Evaluating", leave=False):
            prob, loss = model(*self._inputs(data, label))
            losses.append(loss.item())
            probs.append(prob.item())
            labels.append(label.item())
            names.append(data["slide_name"][0])
            if diagnostics:
                diags.append(model.diagnostics(data["embeddings"][0].to(self.device)))
        if diagnostics:
            return float(np.mean(losses)), probs, labels, names, pd.DataFrame(diags).mean().to_dict()
        return float(np.mean(losses)), probs, labels, names

    def evaluate(self, loader, split, rois=True):
        """Metrics for these slides, plus their QuPath ROI and merged-ROI GeoJSONs."""
        _, probs, labels, names = self.collect(loader)
        out = os.path.join(self.output, split)
        metrics = report(labels, probs, names, out, split, self.threshold)
        if rois:
            print(f"Writing QuPath ROIs for {len(loader)} {split} slides to {out}")
            Visualiser(self.model, self.device, out, self.patch_size).save_rois(loader)
        return metrics

    def save(self, path, model=None):
        temporary = path + ".tmp"
        torch.save({"model": (model or self.model).state_dict(), "threshold": self.threshold,
                    "metadata": self.metadata}, temporary)
        os.replace(temporary, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model"])
        self.threshold = checkpoint["threshold"]


def train_cross_validation(runs, settings, device, output, num_workers=4, seed=42, rois=True, patch_size=256,
                           epochs_per_pass=1):
    """10-fold rotation that reads every slide once per pass. runs: [(fold, BioMarkerPredictor, train, val, test
    SlideDatasets)] from rotate_split (model k: test = fold k, val = fold k + 1, train = the rest). -> summary
    DataFrame (per fold val and test metrics, mean, std, and "pooled": the test metrics over all slides, each
    slide scored by the one model that tested it, with that model's threshold).

    Why: the embeddings are read from a NAS at ~11.7 MB/s (a ~100 Mbit/s link, ~14 s per 160 MB slide).
    Training each model with its own loaders would read ~4,800 slides per epoch (10 models x all their
    slides); here an epoch is one pass over the 482 slides (~1.8 h). Nothing is cached: each slide is loaded,
    used by every model (training for 8 of them, val for one, test for one), and dropped.

    Each pass, over all slides in a random order:
    - training: epochs_per_pass epochs of every fold model. Each epoch is a draw of its class-balanced sampler
      (a WeightedRandomSampler draw with replacement, as make_loader); a slide drawn d times over the pass
      trains d times, each on fresh random patches. epochs_per_pass=2 halves the reads per epoch; the
      checkpoint is then chosen every 2 epochs.
    - evaluation of the weights after the previous pass: a copy of each model taken before the pass is run on
      its val slides and its test slides (test: monitoring only), and with rois=True writes their
      QuPath ROIs to a pending folder, kept (replacing the previous ones) only if that epoch becomes the best.
      So an epoch is logged one pass later, and one last pass after the final epoch only evaluates (skipped
      when early stopping ends training).
    One checkpoint epoch for all models: the best mean val AUC over the folds (each fold's val AUC, from ~48
    slides, is noisy; the mean uses all 482 slides); early stopping on that mean (patience, min_epochs, in
    epochs). The val and test probabilities and ROIs of that epoch give the thresholds, metrics and QuPath
    files without reading the slides again. No ensemble: each model's test fold is training data for 8 others.

    Logged per epoch in output/cv_history.csv: mean (and std) fold val AUC, mean fold test AUC, pooled test AUC
    (all slides, each from the model that tested it; monitoring only, never used for selection)."""
    predictors = {k: p for k, p, *_ in runs}
    train_sets = {k: train for k, _, train, _, _ in runs}
    roles = {}  # slide name -> [(model, "val" / "test")]: each slide is one model's val, another's test
    for k, _, _, val, test in runs:
        for split, ds in (("val", val), ("test", test)):
            for path, _ in ds.datapoints:
                roles.setdefault(Path(path).stem, []).append((k, split))
    every = {path: (path, label) for *_, val, test in runs for path, label in val.datapoints + test.datapoints}
    first = runs[0][3]
    dataset = SlideDataset(list(every.values()), preload=first.preload, patch_size=first.patch_size,
                           max_instances=first.max_instances)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(seed),
                        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                        **(dict(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=2)
                           if num_workers else {}))
    samplers = {k: torch.Generator().manual_seed(seed) for k in predictors}  # as make_loader's sampler
    ema = any(p.ema is not None for p in predictors.values())

    def draws(k):
        """{slide name: times drawn} of fold k's class-balanced sampler for one epoch."""
        dps = train_sets[k].datapoints
        classes = Counter(label for _, label in dps)
        weights = torch.tensor([1 / classes[label] for _, label in dps], dtype=torch.double)
        return Counter(Path(dps[i][0]).stem for i in
                       torch.multinomial(weights, len(dps), replacement=True, generator=samplers[k]).tolist())

    def one_pass(desc, train=0, models=None, visualisers=None):
        """One pass over every slide. train: training epochs of every fold in this pass (0 = none). models:
        {fold: copies of its weights} to evaluate -> {fold: {"val"/"test"/"raw"/"diag": [...]}}. visualisers:
        {(fold, split): Visualiser of those copies}: write the evaluated slides' QuPath ROIs."""
        counts = {k: sum((draws(k) for _ in range(train)), Counter()) for k in predictors} if train else {}
        if train:
            for k, p in predictors.items():
                p.start_epoch(sum(counts[k].values()))
        out = {k: dict(val=[], test=[], raw=[], diag=[]) for k in predictors}
        for data, label in tqdm(loader, desc=desc):
            name = data["slide_name"][0]
            x = data["embeddings"][0].to(device, non_blocking=True)
            c = data["coordinates"][0].to(device, non_blocking=True)
            y = label.to(device, non_blocking=True)
            for k, p in predictors.items():
                if counts.get(k, {}).get(name):
                    p.train_slide(x, c, y, counts[k][name])
            if models:
                with torch.no_grad():
                    for k, split in roles[name]:
                        selected, raw = models[k]
                        prob, loss = selected(x, c, y)
                        entry = (name, int(label.item()), prob.item(), loss.item())
                        if visualisers:
                            v = visualisers[(k, split)]
                            v.write_geojson(f"{name}_gt_{entry[1]}", c.cpu().numpy().astype(int), v.importance(x, c))
                        out[k][split].append(entry)
                        if split == "val":
                            out[k]["diag"].append(selected.diagnostics(x))
                            if raw is not None:
                                out[k]["raw"].append(raw(x, c, y)[0].item())
        return out

    def pending(k, split):
        return os.path.join(predictors[k].output, split, ".pending_rois")

    def settle_rois(keep):
        """keep: the pending ROIs become each fold's val / test QuPath files; else they are dropped."""
        for k in predictors:
            for split in ("val", "test"):
                for sub in ("qupath_rois", "qupath_merged_rois") if keep else ():
                    final = os.path.join(predictors[k].output, split, sub)
                    shutil.rmtree(final, ignore_errors=True)
                    os.replace(os.path.join(pending(k, split), sub), final)
                shutil.rmtree(pending(k, split), ignore_errors=True)

    auc = lambda entries: roc_auc_score([e[1] for e in entries], [e[2] for e in entries])
    mean_loss = lambda entries: float(np.mean([e[3] for e in entries]))
    best, best_epoch, history, kept, trained = -1.0, 0, [], None, {}
    passes = math.ceil(settings["epochs"] / epochs_per_pass)
    done = 0  # epochs trained so far
    for n in range(1, passes + 2):
        train = min(epochs_per_pass, settings["epochs"] - done) if n <= passes else 0
        models = visualisers = None
        if n > 1:  # the weights after the previous pass (epoch `done`), evaluated during this pass
            models = {k: (copy.deepcopy(p.selected).eval(), copy.deepcopy(p.model).eval() if ema else None)
                      for k, p in predictors.items()}
            if rois:
                visualisers = {(k, split): Visualiser(models[k][0], device, pending(k, split), patch_size)
                               for k in predictors for split in ("val", "test")}
                for v in visualisers.values():
                    os.makedirs(v.patch_dir, exist_ok=True)
                    os.makedirs(v.merged_dir, exist_ok=True)
        print(f"\n=== Pass {n}: " + (f"train epochs {done + 1}-{done + train}" if train else "")
              + (", " if train and models else "") + (f"evaluate epoch {done}" if models else "") + " ===")
        results = one_pass(f"Pass {n}", train=train, models=models, visualisers=visualisers)
        finished = {k: p.end_epoch(train) for k, p in predictors.items()} if train else {}
        if models:
            e, val_aucs = done, []
            for k, p in predictors.items():
                r = results[k]
                val_auc = auc(r["val"])
                raw_auc = roc_auc_score([v[1] for v in r["val"]], r["raw"]) if ema else val_auc
                raw_loss = float("nan") if ema else mean_loss(r["val"])
                p.log_epoch(dict(epoch=e, **trained[k], val_loss=mean_loss(r["val"]), val_auc=val_auc,
                                 raw_val_loss=raw_loss, raw_val_auc=raw_auc, test_loss=mean_loss(r["test"]),
                                 test_auc=auc(r["test"]),
                                 **{f"val_{n}": v for n, v in pd.DataFrame(r["diag"]).mean().items()}),
                            tag=f"Fold {k} ")
                val_aucs.append(val_auc)
            mean_val = float(np.mean(val_aucs))
            history.append(dict(epoch=e, mean_val_auc=mean_val, std_val_auc=float(np.std(val_aucs)),
                                mean_test_auc=float(np.mean([p.history[-1]["test_auc"] for p in predictors.values()])),
                                pooled_test_auc=auc([t for r in results.values() for t in r["test"]])))
            pd.DataFrame(history).to_csv(os.path.join(output, "cv_history.csv"), index=False)
            h = history[-1]
            print(f"Epoch {e}: mean val AUC {mean_val:.4f} +- {h['std_val_auc']:.4f} | mean test AUC "
                  f"{h['mean_test_auc']:.4f} | pooled test AUC {h['pooled_test_auc']:.4f}")
            improved = mean_val > best
            if rois:
                settle_rois(improved)
            if improved:
                best, best_epoch, kept = mean_val, e, results
                for k, p in predictors.items():
                    p.keep(p.history[-1]["val_auc"], models[k][0], e)
                print(f"  New best mean val AUC {mean_val:.4f}")
            elif e - best_epoch >= settings["patience"] and e > settings["min_epochs"]:
                print(f"Early stopping: no mean val AUC gain for {settings['patience']} epochs")
                break
        trained, done = finished, done + train
    print(f"Checkpoint epoch for every fold: {best_epoch} (mean val AUC {best:.4f})")

    # Thresholds and metrics from the checkpoint epoch's probabilities (no slide reads).
    rows = []
    for k, p in predictors.items():
        r = kept[k]
        p.finish(val=([v[2] for v in r["val"]], [v[1] for v in r["val"]]))
        row = {"fold": k}
        for split in ("val", "test"):
            names, labels, probs, _ = zip(*r[split])
            metrics = report(labels, probs, names, os.path.join(p.output, split), split, p.threshold)
            row.update({f"{split} {n}": v for n, v in metrics.items()})
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("fold")
    summary.loc["mean"], summary.loc["std"] = summary.mean(), summary.std()
    # Every slide's test probability, from the one model that tested it, with that model's threshold.
    pooled = pd.DataFrame([(*t[:3], p.threshold) for k, p in predictors.items() for t in kept[k]["test"]],
                          columns=["name", "label", "p", "threshold"])
    metrics = report(pooled.label, pooled.p, pooled.name, os.path.join(output, "pooled", "test"), "pooled test",
                     pooled.threshold.to_numpy())
    summary.loc["pooled"] = pd.Series({f"test {n}": v for n, v in metrics.items()})

    return summary


def report(labels, probs, names, out, split, threshold):
    """Slide-level metrics to out/metrics.json and per-slide predictions to out/predictions.csv."""
    os.makedirs(out, exist_ok=True)
    labels, probs = np.array(labels, dtype=int), np.array(probs)
    # threshold: one for all slides, or one per slide (pooled folds, each with its own; metrics.json: their mean)
    thresholds = np.broadcast_to(np.asarray(threshold, dtype=float), probs.shape)
    preds = (probs >= thresholds).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel().tolist()
    metrics = {
        "AUC": roc_auc_score(labels, probs),
        "PR-AUC": average_precision_score(labels, probs),
        "Accuracy": accuracy_score(labels, preds),
        "Balanced accuracy": balanced_accuracy_score(labels, preds),
        "F1": f1_score(labels, preds, zero_division=0),
        "Precision": precision_score(labels, preds, zero_division=0),
        "Recall": recall_score(labels, preds, zero_division=0),
        "Specificity": recall_score(labels, preds, pos_label=0, zero_division=0),
        "Threshold": float(thresholds.mean()),
    }
    print(f"{split} metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump({**metrics, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "n_slides": int(len(labels))}, f, indent=2)
    pd.DataFrame({"slide": names, "label": labels, "probability": probs, "prediction": preds}) \
        .sort_values("probability", ascending=False).to_csv(os.path.join(out, "predictions.csv"), index=False)
    return metrics
