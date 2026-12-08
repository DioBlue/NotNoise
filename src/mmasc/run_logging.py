"""Local, streaming experiment logs; no metrics feed back into optimization."""
from __future__ import annotations

import csv
import json
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from .common import append_jsonl

STEP_FIELDS = ("global_step", "epoch", "step_in_epoch", "steps_in_epoch", "batch_size",
               "samples_seen", "loss", "batch_accuracy", "window_loss", "window_accuracy",
               "window_samples", "epoch_loss_so_far", "learning_rate", "grad_norm_before_clip",
               "gradient_clipped", "step_seconds", "elapsed_seconds", "samples_per_second", "batch_indices")
EPOCH_FIELDS = ("epoch", "global_step", "train_loss", "train_accuracy", "dev_loss", "dev_accuracy",
                "train_eval_loss", "train_eval_accuracy", "dev_minus_train_eval_loss",
                "dev_macro_f1", "learning_rate", "is_best", "best_epoch", "stale_epochs",
                "epoch_seconds", "elapsed_seconds")
LOG_FILES = ("train.log", "steps.jsonl", "steps.csv", "history.jsonl", "epochs.csv")


class TrainingLog:
    """Flush each observation so an interrupted run keeps its training trajectory."""

    def __init__(self, output, console=True):
        self.output, self.console = Path(output), console

    def __enter__(self):
        self.stack = ExitStack()
        try:
            self.files = {name: self.stack.enter_context((self.output / name).open("x", encoding="utf-8", newline="")) for name in LOG_FILES}
            self.steps_csv = csv.DictWriter(self.files["steps.csv"], fieldnames=STEP_FIELDS)
            self.epochs_csv = csv.DictWriter(self.files["epochs.csv"], fieldnames=EPOCH_FIELDS)
            self.steps_csv.writeheader()
            self.epochs_csv.writeheader()
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, kind, value, traceback):
        try:
            if kind is not None:
                self.message(f"STOPPED {kind.__name__}: {value}; partial logs preserved")
        finally:
            self.stack.close()

    def message(self, text):
        line = f"{datetime.now(timezone.utc).isoformat()} {text}"
        self.files["train.log"].write(line + "\n")
        self.files["train.log"].flush()
        if self.console:
            print(line, flush=True)

    def step(self, row, display=False):
        append_jsonl(self.files["steps.jsonl"], row)
        self.steps_csv.writerow(dict(row, batch_indices=json.dumps(row["batch_indices"])))
        self.files["steps.csv"].flush()
        if display:
            self.message(f"step={row['global_step']} epoch={row['epoch']} "
                f"batch={row['step_in_epoch']}/{row['steps_in_epoch']} "
                f"loss={row['loss']:.6f} window_loss={row['window_loss']:.6f} "
                f"window_acc={row['window_accuracy']:.4f} lr={row['learning_rate']:.3g} "
                f"grad_norm={row['grad_norm_before_clip']:.4f} "
                f"step_s={row['step_seconds']:.4f} elapsed_s={row['elapsed_seconds']:.2f}")

    def epoch(self, row):
        append_jsonl(self.files["history.jsonl"], row)
        flat = {k: row[k] for k in EPOCH_FIELDS if k not in ("dev_accuracy", "dev_macro_f1")}
        flat.update(dev_accuracy=row["dev"]["accuracy"], dev_macro_f1=row["dev"]["macro_f1"])
        self.epochs_csv.writerow(flat)
        self.files["epochs.csv"].flush()
        self.message(f"EPOCH {row['epoch']} step={row['global_step']} "
            f"train_online_loss={row['train_loss']:.6f} train_acc={row['train_accuracy']:.4f} "
            f"train_eval_loss={row['train_eval_loss']:.6f} "
            f"dev_loss={row['dev_loss']:.6f} dev_acc={flat['dev_accuracy']:.4f} "
            f"dev_macro_f1={flat['dev_macro_f1']:.4f} best_epoch={row['best_epoch']} "
            f"improved={row['is_best']} stale={row['stale_epochs']} epoch_s={row['epoch_seconds']:.2f}")


class PredictionProgress:
    def __init__(self, total, description, **kwargs):
        self.counts = Counter()
        self.bar = tqdm(total=total, desc=description, unit="sample", dynamic_ncols=True,
                        mininterval=0.5, ascii=True, **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.bar.close()

    def update(self, result):
        self.counts[result["status"]] += 1
        failed = sum(n for status, n in self.counts.items() if status not in ("ok", "abstain"))
        self.bar.set_postfix(ok=self.counts["ok"], abstain=self.counts["abstain"], failed=failed, refresh=False)
        self.bar.update(1)
