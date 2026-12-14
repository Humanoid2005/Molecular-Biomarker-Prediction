import os
import json
import random
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import MultiStepLR
from tqdm import tqdm
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, precision_score, recall_score,
                             average_precision_score, balanced_accuracy_score, confusion_matrix)
from services.stage import Stage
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
    """Trains, evaluates and saves a MIL model. The only checkpoint is best.pth: the weights of the
    epoch with the best validation AUC, and the threshold chosen on the validation slides.

    Writes under output: best.pth, history.csv, and per split metrics.json, predictions.csv,
    qupath_rois/ and qupath_merged_rois/.
    """

    def __init__(self, model, device, output, patch_size=256, metadata=None, epochs=200, lr=1e-4,
                 weight_decay=1e-4, lr_step=90, lr_decay=0.2, patience=20, min_epochs=85, max_grad_norm=5.0,
                 slides_per_step=1):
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
        self.best_auc, self.best_epoch, self.history = -1.0, 0, []
        os.makedirs(output, exist_ok=True)
        print(f"{type(model).__name__}: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trained parameters")

    def _inputs(self, data, label):
        # Embeddings stay on the CPU: the encoder moves them to the GPU chunk by chunk.
        return (data["embeddings"][0],
                data["coordinates"][0].to(self.device, non_blocking=True), label.to(self.device, non_blocking=True))

    def start_epoch(self, uses):
        """Before a training epoch of `uses` slide visits (a slide the sampler drew twice counts twice)."""
        self.model.train()
        self.optimizer.zero_grad()
        self._uses, self._seen = uses, 0
        self._losses, self._probs, self._labels = [], [], []

    def train_slide(self, embeddings, coordinates, label):
        """Train on one slide visit. One optimizer step per slides_per_step visits: their gradients are
        averaged, the same update as a batch of them (1: one step per slide, as in DTFD-MIL). On the
        GigaPath-flash DTFD runs (same patients) the per-slide p53 gradients were patient-specific: two halves
        of 24 slides had gradient cosine -0.08, of 60 slides +0.35, so slides_per_step=64."""
        logit, loss = self.model(embeddings, coordinates, label)
        start = self._seen - self._seen % self.slides_per_step
        (loss / min(self.slides_per_step, self._uses - start)).backward()  # the last group may be smaller
        self._seen += 1
        if self._seen == self._uses or self._seen % self.slides_per_step == 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm, error_if_nonfinite=True)
            self.optimizer.step()
            self.optimizer.zero_grad()
        self._losses.append(loss.item())
        self._probs.append(torch.sigmoid(logit).item())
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
        print(f"{tag}Epoch {row['epoch']}: train loss {row['train_loss']:.4f} AUC {row['train_auc']:.4f} | "
              f"val loss {row['val_loss']:.4f} AUC {row['val_auc']:.4f}")

    def keep(self, val_auc, model, epoch):
        """Save model (the weights evaluated at epoch) as best.pth."""
        self.best_auc, self.best_epoch = val_auc, epoch
        self.metadata.update(best_epoch=epoch, val_auc=val_auc)
        self.save(os.path.join(self.output, "best.pth"), model)

    @torch.no_grad()
    def collect(self, loader, visualiser=None):
        """-> (mean loss, probabilities, labels, slide names). visualiser: also write each slide's QuPath ROIs
        in the same read (the slides are on the NAS: ~3 min per full GigaTIME slide)."""
        self.model.eval()
        losses, probs, labels, names = [], [], [], []
        for data, label in tqdm(loader, desc="Evaluating", leave=False):
            embeddings, coordinates, target = self._inputs(data, label)
            logit, loss = self.model(embeddings, coordinates, target)
            losses.append(loss.item())
            probs.append(torch.sigmoid(logit).item())
            labels.append(label.item())
            names.append(data["slide_name"][0])
            if visualiser is not None:
                visualiser.write_geojson(f"{names[-1]}_gt_{int(label.item())}", data["coordinates"][0].numpy().astype(int),
                                         visualiser.importance(embeddings, coordinates))
        return float(np.mean(losses)), probs, labels, names

    def evaluate(self, loader, split, rois=True, set_threshold=False):
        """Metrics for these slides, plus their QuPath ROI and merged-ROI GeoJSONs, from one read of each
        slide. set_threshold: first choose the threshold on these (val) slides and save it in best.pth."""
        out = os.path.join(self.output, split)
        visualiser = None
        if rois:
            visualiser = Visualiser(self.model, self.device, out, self.patch_size)
            os.makedirs(visualiser.patch_dir, exist_ok=True)
            os.makedirs(visualiser.merged_dir, exist_ok=True)
            print(f"Writing QuPath ROIs for {len(loader)} {split} slides to {out}")
        _, probs, labels, names = self.collect(loader, visualiser)
        if set_threshold:
            self.threshold = choose_threshold(labels, probs)
            self.save(os.path.join(self.output, "best.pth"))
            print(f"Threshold {self.threshold:.4f} (best balanced accuracy on the {split} slides)")
        return report(labels, probs, names, out, split, self.threshold)

    def save(self, path, model=None):
        temporary = path + ".tmp"
        torch.save({"model": (model or self.model).state_dict(), "threshold": self.threshold,
                    "metadata": self.metadata}, temporary)
        os.replace(temporary, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model"])
        self.threshold = checkpoint["threshold"]


def train_split(predictor, train_set, val_set, test_set, settings, device, stage_dir, stage_gb, seed=42, rois=True,
                patch_size=256, eval_patches=8000):
    """One model on the fixed train / val / test split (dataloader.fixed_split). -> {"val" / "test": metrics}.

    Reading (the slides are on the NAS, ~12 MB/s): services/stage.Stage, a fetch thread staging the views ahead
    of the GPU in this thread's order and a clean thread deleting them after use.
    - every epoch: each training slide's train_patches random (connected: connected) patches, read once per
      epoch however often the class-balanced sampler (WeightedRandomSampler draw with replacement, as
      make_loader) drew it; then the model is scored on the val slides' fixed eval_patches patches (VAL_PATCHES:
      the same every epoch, so they stay staged after the first epoch: ~8 GB for ~48 slides).
    - test slides are not read during training.
    Checkpoint: the epoch with the best val AUC; early stopping on it (patience, min_epochs). Then the full slides
    (every patch up to max_instances) of val (threshold) and test (metrics), with their QuPath ROIs."""
    labels = {Path(path).stem: label for path, label in train_set.datapoints + val_set.datapoints + test_set.datapoints}
    stage = Stage(train_set.datapoints + val_set.datapoints + test_set.datapoints, stage_dir, stage_gb,
                  train_set.patch_size, train_set.max_instances, train_set.patches, eval_patches, train_set.connected)
    train_names = [Path(path).stem for path, _ in train_set.datapoints]
    val_names = sorted(Path(path).stem for path, _ in val_set.datapoints)
    test_names = sorted(Path(path).stem for path, _ in test_set.datapoints)
    classes = Counter(label for _, label in train_set.datapoints)
    weights = torch.tensor([1 / classes[label] for _, label in train_set.datapoints], dtype=torch.double)
    sampler, shuffle = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 1)
    target = lambda name: torch.tensor([labels[name]], dtype=torch.float32, device=device)

    for epoch in range(1, settings["epochs"] + 1):
        counts = Counter(train_names[i] for i in torch.multinomial(weights, len(weights), replacement=True,
                                                                   generator=sampler).tolist())
        order = [n for n in (train_names[i] for i in torch.randperm(len(train_names), generator=shuffle).tolist())
                 if n in counts]
        stage.submit([(n, "train") for n in order] + [(n, "eval") for n in val_names])
        predictor.start_epoch(sum(counts.values()))
        for name in tqdm(order, desc=f"Epoch {epoch} train"):
            # Embeddings stay on the CPU: the encoder moves them to the GPU chunk by chunk.
            x, c = stage.take(name, "train")
            c, y = c.to(device), target(name)
            for _ in range(counts[name]):
                predictor.train_slide(x, c, y)
            del x
            stage.done(name, "train")
        row = dict(epoch=epoch, **predictor.end_epoch())

        predictor.model.eval()
        entries = []
        with torch.no_grad():
            for name in tqdm(val_names, desc=f"Epoch {epoch} val"):
                x, c = stage.take(name, "eval")
                logit, loss = predictor.model(x, c.to(device), target(name))
                entries.append((labels[name], torch.sigmoid(logit).item(), loss.item()))
                del x
                stage.done(name, "eval")
        row.update(val_loss=float(np.mean([e[2] for e in entries])),
                   val_auc=roc_auc_score([e[0] for e in entries], [e[1] for e in entries]))
        predictor.log_epoch(row)
        if row["val_auc"] > predictor.best_auc:
            predictor.keep(row["val_auc"], predictor.model, epoch)
            print(f"  New best val AUC {row['val_auc']:.4f}")
        elif epoch - predictor.best_epoch >= settings["patience"] and epoch > settings["min_epochs"]:
            print(f"Early stopping: no val AUC gain for {settings['patience']} epochs")
            break
    print(f"Checkpoint: epoch {predictor.best_epoch} (val AUC {predictor.best_auc:.4f})")

    # Full slides, each read once: val sets the threshold, test is scored with it; QuPath ROIs of both.
    predictor.load(os.path.join(predictor.output, "best.pth"))
    predictor.model.eval()
    stage.unpin()
    stage.submit([(n, "full") for n in val_names + test_names])
    full = dict(val=[], test=[])
    with torch.no_grad():
        for split, names in (("val", val_names), ("test", test_names)):
            visualiser = None
            if rois:
                visualiser = Visualiser(predictor.model, device, os.path.join(predictor.output, split), patch_size)
                os.makedirs(visualiser.patch_dir, exist_ok=True)
                os.makedirs(visualiser.merged_dir, exist_ok=True)
            for name in tqdm(names, desc=f"Full {split} slides"):
                x, coordinates = stage.take(name, "full")
                c = coordinates.to(device)
                logit, _ = predictor.model(x, c, target(name))
                full[split].append((name, labels[name], torch.sigmoid(logit).item()))
                if visualiser is not None:
                    visualiser.write_geojson(f"{name}_gt_{labels[name]}", coordinates.numpy().astype(int),
                                             visualiser.importance(x, c))
                del x
                stage.done(name, "full")
    stage.close()

    names, truth, probs = zip(*full["val"])
    predictor.threshold = choose_threshold(truth, probs)
    predictor.save(os.path.join(predictor.output, "best.pth"))
    print(f"Threshold {predictor.threshold:.4f} (best balanced accuracy on the full val slides)")
    out = {}
    for split in ("val", "test"):
        names, truth, probs = zip(*full[split])
        out[split] = report(truth, probs, names, os.path.join(predictor.output, split), split, predictor.threshold)
    return out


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
