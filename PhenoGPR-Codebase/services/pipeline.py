import os
import copy
import json
import random
import shutil
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import MultiStepLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score, recall_score,
                             average_precision_score, balanced_accuracy_score, confusion_matrix)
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
                 slides_per_step=4, gamma_lr=None):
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
        # gamma_lr: the GPR filter coefficients (parameters named "gamma") get their own lr and no weight decay.
        gamma = [p for n, p in self.model.named_parameters() if n == "gamma"] if gamma_lr else []
        rest = [p for n, p in self.model.named_parameters() if not (gamma_lr and n == "gamma")]
        groups = [dict(params=rest)] + ([dict(params=gamma, lr=gamma_lr, weight_decay=0.0)] if gamma else [])
        self.optimizer = torch.optim.Adam(groups, lr=lr, weight_decay=weight_decay)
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

    def fit(self, train_loader, val_loader, test_loader=None):
        """test_loader: its loss and AUC are logged every epoch for monitoring only; the checkpoint, early
        stopping and threshold use the val slides alone. Cross-validation calls train_epoch, keep and finish
        itself, to train the fold models epoch by epoch and select one epoch for all of them."""
        for epoch in range(1, self.epochs + 1):
            val_auc = self.train_epoch(train_loader, val_loader, test_loader)
            if val_auc > self.best_auc:
                self.keep(val_auc)
                print(f"  New best val AUC {val_auc:.4f}")
            elif epoch - self.best_epoch >= self.patience and epoch > self.min_epochs:
                print(f"Early stopping: no val AUC gain for {self.patience} epochs")
                break
        self.finish(val_loader)

    def keep(self, val_auc, model=None, epoch=None):
        """Save model (default: the current selected weights) as best.pth, the checkpoint of epoch (default:
        the last logged one)."""
        self.best_auc, self.best_epoch = val_auc, epoch or len(self.history)
        self.save(os.path.join(self.output, "best.pth"), model or self.selected)

    # Read-once rotation (train_rotation): the epoch is driven slide by slide from outside.
    def start_epoch(self, uses):
        """Before a training epoch of `uses` slide visits (a slide the sampler drew twice counts twice)."""
        self.model.train()
        self.optimizer.zero_grad()
        self._uses, self._seen = uses, 0
        self._losses, self._probs, self._labels = [], [], []

    def train_slide(self, graph, label, repeats=1):
        """Train on one slide's propagated graph (on the device), `repeats` times. One optimizer step per
        slides_per_step visits: their gradients are averaged, the same update as a batch of them."""
        per_step = self.slides_per_step or self._uses
        for _ in range(repeats):
            prob, loss = self.model(label=label, graph=graph)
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

    def end_epoch(self):
        """After a training epoch: one learning-rate schedule step. -> dict(train_loss, train_auc)."""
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

    def train_epoch(self, train_loader, val_loader, test_loader=None, tag=""):
        """One epoch: train, validate, log. -> val AUC. tag prefixes the log line (e.g. "Fold 2 ")."""
        epoch = len(self.history) + 1
        self.model.train()
        losses, probs, labels = [], [], []
        n = len(train_loader)
        per_step = self.slides_per_step or n  # 0 = full batch
        self.optimizer.zero_grad()
        for i, (data, label) in enumerate(tqdm(train_loader, desc=f"{tag}Epoch {epoch}/{self.epochs}", leave=False)):
            # One optimizer step per slides_per_step slides: their gradients are averaged, the same update
            # as a batch of them. slides_per_step=1 is one step per slide, as in DTFD-MIL and IPD-Brain.
            embeddings, coordinates, label = self._inputs(data, label)
            prob, loss = self.model(embeddings, coordinates, label)
            start = i - i % per_step
            (loss / min(per_step, n - start)).backward()  # the last group may be smaller
            if i + 1 == n or (i + 1) % per_step == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm, error_if_nonfinite=True)
                self.optimizer.step()
                self.optimizer.zero_grad()
                if self.ema is not None:
                    self.ema.update_parameters(self.model)
            losses.append(loss.item())
            probs.append(prob.item())
            labels.append(label.item())
        self.scheduler.step()
        val_loss, val_probs, val_labels, _, diagnostics = self.collect(val_loader, self.selected, diagnostics=True)
        val_auc = roc_auc_score(val_labels, val_probs)
        raw_loss, raw_auc = val_loss, val_auc
        if self.ema is not None:  # logged only, to compare the raw weights with the EMA
            raw_loss, raw_probs, _, _ = self.collect(val_loader, self.model)
            raw_auc = roc_auc_score(val_labels, raw_probs)
        test_loss = test_auc = float("nan")
        if test_loader is not None:  # monitoring only
            test_loss, test_probs, test_labels, _ = self.collect(test_loader, self.selected)
            test_auc = roc_auc_score(test_labels, test_probs)
        train_auc = roc_auc_score(labels, probs) if len(set(labels)) == 2 else float("nan")
        self.history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), train_auc=train_auc,
                                 val_loss=val_loss, val_auc=val_auc, raw_val_loss=raw_loss, raw_val_auc=raw_auc,
                                 test_loss=test_loss, test_auc=test_auc,
                                 **{f"val_{k}": v for k, v in diagnostics.items()}))
        pd.DataFrame(self.history).to_csv(os.path.join(self.output, "history.csv"), index=False)
        print(f"{tag}Epoch {epoch}: train loss {self.history[-1]['train_loss']:.4f} AUC {train_auc:.4f} | "
              f"val loss {val_loss:.4f} AUC {val_auc:.4f} | raw val loss {raw_loss:.4f} AUC {raw_auc:.4f} | "
              f"test loss {test_loss:.4f} AUC {test_auc:.4f} | "
              + ", ".join(f"{k} {v:.3f}" for k, v in diagnostics.items()))
        return val_auc

    def finish(self, val_loader=None, val=None):
        """Load best.pth, choose the threshold on the val slides and save it with the checkpoint. val:
        (probabilities, labels) of the best epoch's weights on the val slides, already computed (read-once
        rotation), instead of reading val_loader again."""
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
                diags.append(model.diagnostics(data["embeddings"][0].to(self.device),
                                               data["coordinates"][0].to(self.device)))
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


def train_cross_validation(runs, settings, device, output, ensemble=True):
    """runs: [(fold, BioMarkerPredictor, (train, val, test loaders))]. Epoch by epoch over the folds (epoch 1
    of every fold, then epoch 2 of every fold, ...), with one checkpoint epoch for all of them: the epoch
    with the best mean val AUC over the folds, whose weights each fold saves as its best.pth (they are still
    unchanged then: a fold trains again only in the next round). Early stopping on that mean, with the
    same patience and min_epochs.

    Why: one fold's val AUC (78 slides, ~27 positive) has a standard error of ~0.065, and its best epoch
    was its noise peak (fold 0: val 0.642 at epoch 20, test 0.551; epoch 18: val 0.618, test 0.579). The
    mean over the 5 folds is measured on all 382 non-test slides, ~sqrt(5) less noisy.

    Logged per epoch in output/cv_history.csv: the mean fold val AUC, mean fold test AUC and the test AUC
    of the fold models' mean probability (ensemble_probs; monitoring only, never used for selection).
    ensemble=False (mode "rotate": every fold has its own test slides, which the other models trained on): no
    ensemble, that column is NaN."""
    best, best_epoch, history = -1.0, 0, []
    test_loader = runs[0][2][2]
    for epoch in range(1, settings["epochs"] + 1):
        print(f"\n=== Epoch {epoch} ===")
        val_aucs = [p.train_epoch(*loaders, tag=f"Fold {k} ") for k, p, loaders in runs]
        ensemble_auc = float("nan")
        if ensemble:  # monitoring only
            probs, labels, _ = ensemble_probs([p.selected for _, p, _ in runs], test_loader, device)
            ensemble_auc = roc_auc_score(labels, probs)
        mean_val = float(np.mean(val_aucs))
        history.append(dict(epoch=epoch, mean_val_auc=mean_val, std_val_auc=float(np.std(val_aucs)),
                            mean_test_auc=float(np.mean([p.history[-1]["test_auc"] for _, p, _ in runs])),
                            ensemble_test_auc=ensemble_auc))
        pd.DataFrame(history).to_csv(os.path.join(output, "cv_history.csv"), index=False)
        h = history[-1]
        print(f"Epoch {epoch}: mean val AUC {mean_val:.4f} +- {h['std_val_auc']:.4f} | mean test AUC "
              f"{h['mean_test_auc']:.4f} | ensemble test AUC {h['ensemble_test_auc']:.4f}")
        if mean_val > best:
            best, best_epoch = mean_val, epoch
            for _, p, _ in runs:
                p.keep(p.history[-1]["val_auc"])
            print(f"  New best mean val AUC {mean_val:.4f}")
        elif epoch - best_epoch >= settings["patience"] and epoch > settings["min_epochs"]:
            print(f"Early stopping: no mean val AUC gain for {settings['patience']} epochs")
            break
    print(f"Checkpoint epoch for every fold: {best_epoch} (mean val AUC {best:.4f})")


def train_rotation(runs, settings, device, output, num_workers=4, seed=42, rois=True, patch_size=256):
    """10-fold rotation that reads and propagates every slide once per pass (ported from
    ../Gigapath-Flash-Codebase, train_cross_validation). runs: [(fold, BioMarkerPredictor, train, val, test
    SlideDatasets)] (model k: test = fold k, val = fold k + 1, train = the rest; the folds are unchanged). ->
    summary DataFrame (per fold val and test metrics, mean, std, and "pooled": the test metrics over all slides,
    each slide scored by the one model that tested it, with that model's threshold).

    Why: with one loader per fold every slide was read and propagated ~10 times per epoch (it trains 8 models,
    is val for one and test for another), by ~80 loader worker processes. propagate does not depend on the fold
    (standardisation and thresholds are applied in encode), so here each slide is loaded and propagated once per
    pass, used by every model and dropped. Nothing is cached.

    Each pass (= one epoch), over all slides in a random order:
    - training: one epoch of every fold model. Each epoch is a draw of its class-balanced sampler (a
      WeightedRandomSampler draw with replacement, as make_loader); a slide drawn d times trains d times in a row.
    - evaluation of the weights after the previous pass: a copy of each model taken before the pass is run on
      its val slides and its test slides (test: monitoring only), and with rois=True writes their QuPath ROIs to
      a pending folder, kept (replacing the previous ones) only if that epoch becomes the best. So an epoch is
      logged one pass later, and one last pass after the final epoch only evaluates (skipped when early stopping
      ends training).
    One checkpoint epoch for all models: the best mean val AUC over the folds; early stopping on that mean
    (patience, min_epochs). The val and test probabilities and ROIs of that epoch give the thresholds, metrics
    and QuPath files without reading the slides again.

    Logged per epoch in output/cv_history.csv: mean (and std) fold val AUC, mean fold test AUC, pooled test AUC
    (monitoring only, never used for selection)."""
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
                           max_instances=first.max_instances, gigatime_path=first.gigatime_path,
                           protein_columns=(first.protein_columns.start, first.protein_columns.stop))
    loader = DataLoader(dataset, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(seed),
                        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                        **(dict(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=1)
                           if num_workers else {}))
    samplers = {k: torch.Generator().manual_seed(seed) for k in predictors}  # as make_loader's sampler
    ema = any(p.ema is not None for p in predictors.values())
    propagate = next(iter(predictors.values())).model.propagate  # the same for every fold model

    def draws(k):
        """{slide name: times drawn} of fold k's class-balanced sampler for one epoch."""
        dps = train_sets[k].datapoints
        classes = Counter(label for _, label in dps)
        weights = torch.tensor([1 / classes[label] for _, label in dps], dtype=torch.double)
        return Counter(Path(dps[i][0]).stem for i in
                       torch.multinomial(weights, len(dps), replacement=True, generator=samplers[k]).tolist())

    def one_pass(desc, train=False, models=None, visualisers=None):
        """One pass over every slide. train: one training epoch of every fold. models: {fold: copies of its
        weights} to evaluate -> {fold: {"val"/"test"/"raw"/"diag": [...]}}. visualisers: {(fold, split):
        Visualiser}: write the evaluated slides' QuPath ROIs."""
        counts = {k: draws(k) for k in predictors} if train else {}
        for k, p in predictors.items() if train else ():
            p.start_epoch(sum(counts[k].values()))
        out = {k: dict(val=[], test=[], raw=[], diag=[]) for k in predictors}
        for data, label in tqdm(loader, desc=desc):
            name = data["slide_name"][0]
            c = data["coordinates"][0].to(device, non_blocking=True)
            y = label.to(device, non_blocking=True)
            graph = propagate(data["embeddings"][0].to(device, non_blocking=True), c)
            for k, p in predictors.items():
                if counts.get(k, {}).get(name):
                    p.train_slide(graph, y, counts[k][name])
            if models:
                with torch.no_grad():
                    for k, split in roles[name]:
                        selected, raw = models[k]
                        prob, loss = selected(label=y, graph=graph)
                        entry = (name, int(label.item()), prob.item(), loss.item())
                        if visualisers:
                            visualisers[(k, split)].write_geojson(f"{name}_gt_{entry[1]}", c.cpu().numpy().astype(int),
                                                                 selected.patch_scores(graph=graph).cpu().numpy())
                        out[k][split].append(entry)
                        if split == "val":
                            out[k]["diag"].append(selected.diagnostics(graph=graph))
                            if raw is not None:
                                out[k]["raw"].append(raw(label=y, graph=graph)[0].item())
            del graph  # before the next slide is propagated: one slide's scales on the GPU at a time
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
    epochs = settings["epochs"]
    for n in range(1, epochs + 2):
        train = n <= epochs
        models = visualisers = None
        if n > 1:  # the weights after the previous pass (epoch n - 1), evaluated during this pass
            models = {k: (copy.deepcopy(p.selected).eval(), copy.deepcopy(p.model).eval() if ema else None)
                      for k, p in predictors.items()}
            if rois:
                visualisers = {(k, split): Visualiser(models[k][0], device, pending(k, split), patch_size)
                               for k in predictors for split in ("val", "test")}
                for v in visualisers.values():
                    os.makedirs(v.patch_dir, exist_ok=True)
                    os.makedirs(v.merged_dir, exist_ok=True)
        print(f"\n=== Pass {n}: " + (f"train epoch {n}" if train else "") + (", " if train and models else "")
              + (f"evaluate epoch {n - 1}" if models else "") + " ===")
        results = one_pass(f"Pass {n}", train=train, models=models, visualisers=visualisers)
        finished = {k: p.end_epoch() for k, p in predictors.items()} if train else {}
        if models:
            e, val_aucs = n - 1, []
            for k, p in predictors.items():
                r = results[k]
                val_auc = auc(r["val"])
                raw_auc = roc_auc_score([v[1] for v in r["val"]], r["raw"]) if ema else val_auc
                raw_loss = float("nan") if ema else mean_loss(r["val"])
                p.log_epoch(dict(epoch=e, **trained[k], val_loss=mean_loss(r["val"]), val_auc=val_auc,
                                 raw_val_loss=raw_loss, raw_val_auc=raw_auc, test_loss=mean_loss(r["test"]),
                                 test_auc=auc(r["test"]),
                                 **{f"val_{d}": v for d, v in pd.DataFrame(r["diag"]).mean().items()}),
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
        trained = finished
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
            row.update({f"{split} {m}": v for m, v in metrics.items()})
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("fold")
    summary.loc["mean"], summary.loc["std"] = summary.mean(), summary.std()
    # Every slide's test probability, from the one model that tested it, with that model's threshold.
    pooled = pd.DataFrame([(*t[:3], p.threshold) for k, p in predictors.items() for t in kept[k]["test"]],
                          columns=["name", "label", "p", "threshold"])
    metrics = report(pooled.label, pooled.p, pooled.name, os.path.join(output, "pooled", "test"), "pooled test",
                     pooled.threshold.to_numpy())
    summary.loc["pooled"] = pd.Series({f"test {m}": v for m, v in metrics.items()})
    return summary


@torch.no_grad()
def ensemble_probs(models, loader, device):
    """Mean slide probability of the cross-validation fold models -> (probabilities, labels, slide names). The
    graph depends only on the slide, so it is built once per slide (propagate) and shared by the fold models
    (predict; each keeps its own standardisation).

    Why: the class-balanced mean gradients of the folds share a p53 direction at init (leave-one-fold-out
    cosine +0.23 on average) that ~15 steps of 64 slides use up; after that what each fold model learns is
    specific to its own patients (between-fold cosine -0.04, within-fold +0.18;
    weight-space-trials/fold_alignment.py). Those fold-specific parts are uncorrelated between the fold models
    and partly cancel in the mean, the shared part does not."""
    models = [m.to(device).eval() for m in models]
    probs, labels, names = [], [], []
    for data, label in tqdm(loader, desc="Ensemble", leave=False):
        graph = models[0].propagate(data["embeddings"][0].to(device), data["coordinates"][0].to(device))
        probs.append(float(torch.stack([m.predict(graph).softmax(-1)[1] for m in models]).mean()))
        labels.append(label.item())
        names.append(data["slide_name"][0])
    return probs, labels, names


def report(labels, probs, names, out, split, threshold):
    """Slide-level metrics to out/metrics.json and per-slide predictions to out/predictions.csv. threshold: one
    for all slides, or one per slide (pooled folds, each with its own; metrics.json gets their mean)."""
    os.makedirs(out, exist_ok=True)
    labels, probs = np.array(labels, dtype=int), np.array(probs)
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
