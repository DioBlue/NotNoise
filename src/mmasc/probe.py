"""Train frozen-encoder probes on train; select on dev; predict separately."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .common import (ROOT, LABELS, config, file_hash, finish_run, indexed, load_json, prepared,
                     read_jsonl, save_json, seed_everything, start_run, write_jsonl)
from .evaluate import metrics
from .run_logging import LOG_FILES, TrainingLog
from .training_run import training_run


def load_features(folder):
    folder = Path(folder)
    meta = load_json(folder / "run.json")
    if meta["status"] != "complete" or file_hash(folder / "features.npz") != meta["features_sha256"]:
        raise ValueError("Incomplete or modified features")
    with np.load(folder / "features.npz", allow_pickle=False) as data:
        x, ids = data["features"].copy(), data["ids"].tolist()
    if x.ndim != 2 or len(x) != len(ids) or not len(ids) or ids != meta["planned_ids"] or len(set(ids)) != len(ids) or not np.isfinite(x).all():
        raise ValueError("Feature IDs/values invalid")
    return x, ids, meta


def head(dim, hidden, dropout, activation="gelu"):
    if activation not in ("gelu", "relu"):
        raise ValueError("Unknown head activation")
    return nn.Sequential(nn.Linear(dim, hidden), nn.GELU() if activation == "gelu" else nn.ReLU(),
                         nn.Dropout(dropout), nn.Linear(hidden, 3))


def predictions(model, x, ids, condition):
    model.eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy(x)).numpy()
        prob = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    return [{"id": id_, "condition": condition, "status": "ok", "prediction": int(z.argmax()),
             "class_order": list(LABELS), "logits": z.tolist(), "probabilities": p.tolist()}
            for id_, z, p in zip(ids, logits, prob)]


def fit(x, y, dx, dy, settings, seed, logger=None, epoch_callback=None):
    """Only training statistics normalize data. No test arguments exist."""
    seed_everything(seed)
    log_every = settings.get("log_every_steps", 20)
    if type(log_every) is not int or log_every < 1:
        raise ValueError("log_every_steps must be a positive integer")
    torch.set_num_threads(4)
    mean = x.mean(0, dtype=np.float64).astype(np.float32)
    std = x.std(0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1., std).astype(np.float32)
    x, dx = (x - mean) / std, (dx - mean) / std
    model = head(x.shape[1], settings["hidden_size"], settings["dropout"], settings.get("activation", "gelu"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(x), torch.tensor(y), torch.arange(len(y))),
        batch_size=settings["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)
    best_key, best_state, best_epoch, stale, history = None, None, None, 0, []
    global_step, samples_seen = 0, 0
    fit_start = time.perf_counter()
    if logger:
        logger.message(f"START seed={seed} train_n={len(y)} dev_n={len(dy)} "
                       f"epochs_max={settings['epochs']} steps_per_epoch={len(loader)} log_every_steps={log_every}")
    for epoch in range(1, settings["epochs"] + 1):
        epoch_start = time.perf_counter()
        model.train()
        total, correct, epoch_samples = 0., 0, 0
        window_total, window_correct, window_samples = 0., 0, 0
        for batch_step, (bx, by, indices) in enumerate(loader, 1):
            step_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = loss_fn(logits, by)
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite train loss={value} at step {global_step + 1}")
            loss.backward()
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.))
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite gradient norm={grad_norm} at step {global_step + 1}")
            optimizer.step()
            step_seconds = time.perf_counter() - step_start
            hits = int((logits.detach().argmax(-1) == by).sum())
            n = len(by)
            global_step += 1
            samples_seen += n
            epoch_samples += n
            correct += hits
            total += value * n
            window_total += value * n
            window_correct += hits
            window_samples += n
            display = global_step % log_every == 0 or batch_step == len(loader)
            if logger:
                logger.step(dict(global_step=global_step, epoch=epoch, step_in_epoch=batch_step,
                    steps_in_epoch=len(loader), batch_size=n, samples_seen=samples_seen,
                    loss=value, batch_accuracy=hits / n, window_loss=window_total / window_samples,
                    window_accuracy=window_correct / window_samples, window_samples=window_samples,
                    epoch_loss_so_far=total / epoch_samples, learning_rate=optimizer.param_groups[0]["lr"],
                    grad_norm_before_clip=grad_norm, gradient_clipped=grad_norm > 1.,
                    step_seconds=step_seconds, elapsed_seconds=time.perf_counter() - fit_start,
                    samples_per_second=n / max(step_seconds, 1e-12), batch_indices=indices.tolist()), display=display)
            if display:
                window_total, window_correct, window_samples = 0., 0, 0
        model.eval()
        with torch.inference_mode():
            logits = model(torch.from_numpy(dx))
            dev_loss = float(loss_fn(logits, torch.tensor(dy)))
            # Same end-of-epoch checkpoint and eval mode for comparable curves.
            train_logits = model(torch.from_numpy(x))
            train_eval_loss = float(loss_fn(train_logits, torch.tensor(y)))
            train_eval_accuracy = float((train_logits.argmax(-1) == torch.tensor(y)).float().mean())
        if not math.isfinite(dev_loss) or not math.isfinite(train_eval_loss):
            raise FloatingPointError(f"Non-finite evaluation loss at epoch {epoch}")
        if epoch_callback is not None:
            epoch_callback(epoch, logits.detach().clone())
        report = metrics(dy, logits.argmax(-1).numpy())
        key = (report["macro_f1"], -dev_loss)
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_epoch, stale = key, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        entry = {"epoch": epoch, "global_step": global_step, "train_loss": total / len(y),
            "train_accuracy": correct / len(y), "dev_loss": dev_loss, "dev": report,
            "train_eval_loss": train_eval_loss, "train_eval_accuracy": train_eval_accuracy,
            "dev_minus_train_eval_loss": dev_loss - train_eval_loss,
            "learning_rate": optimizer.param_groups[0]["lr"], "is_best": improved,
            "best_epoch": best_epoch, "stale_epochs": stale,
            "epoch_seconds": time.perf_counter() - epoch_start, "elapsed_seconds": time.perf_counter() - fit_start}
        history.append(entry)
        if logger:
            logger.epoch(entry)
        if settings.get("early_stopping", True) and stale >= settings["patience"]:
            if logger:
                logger.message(f"EARLY_STOP epoch={epoch} patience={settings['patience']} best_epoch={best_epoch}")
            break
    model.load_state_dict(best_state)
    if logger:
        logger.message(f"FINISHED steps={global_step} epochs={len(history)} restored_best_epoch={best_epoch}")
    return model, mean, std, history, best_epoch


def train(args):
    cfg = config(args.config)
    x, ids, meta = load_features(args.train_features)
    dx, dids, dmeta = load_features(args.dev_features)
    if meta["split"] != "train" or dmeta["split"] != "dev" or meta["dataset"] != dmeta["dataset"] or meta["condition"] != dmeta["condition"] or meta["encoder_signature"] != dmeta["encoder_signature"]:
        raise ValueError("Train/dev feature roles, datasets or encoders disagree")
    for split, expected in (("train", meta), ("dev", dmeta)):
        if file_hash(prepared(cfg, meta["dataset"], split)) != expected["input_manifest_sha256"]:
            raise ValueError("Features do not match current manifests")
    tr = indexed(read_jsonl(prepared(cfg, meta["dataset"], "train")))
    dr = indexed(read_jsonl(prepared(cfg, meta["dataset"], "dev")))
    if cfg.get("experiment") == "joint_baseline_v1" and (ids != list(tr) or dids != list(dr)):
        raise ValueError("Matched baseline controls require manifest order for identical seeded batch order")
    if cfg["view"] == "group_clean" and {r["group_id"] for r in tr.values()} & {r["group_id"] for r in dr.values()}:
        raise ValueError("Group leakage between train and dev")
    train_labels = prepared(cfg, meta["dataset"], "train", "labels")
    dev_labels = prepared(cfg, meta["dataset"], "dev", "labels")
    gold, dgold = indexed(read_jsonl(train_labels)), indexed(read_jsonl(dev_labels))
    if set(gold) != set(ids) or set(dgold) != set(dids):
        raise ValueError("Feature/gold ID mismatch")
    y, dy = [gold[i]["label"] for i in ids], [dgold[i]["label"] for i in dids]
    if set(y) != {0, 1, 2}:
        raise ValueError("Training set must contain all three classes")
    metadata = {"kind": "probe_training", "config": cfg, "seed": args.seed,
        "device": "cpu", "precision": "float32", "cpu_threads": 4,
        "trainable_components": ["classification_head"],
        "frozen_components": ["roberta"] if meta["condition"] in ("target", "text") else ["roberta", "clip"],
        "encoder_learning_rate": None,
        "condition": meta["condition"], "dataset": meta["dataset"], "encoder_signature": meta["encoder_signature"],
        "train_feature_sha256": meta["features_sha256"], "dev_feature_sha256": dmeta["features_sha256"],
        "train_labels_sha256": file_hash(train_labels), "dev_labels_sha256": file_hash(dev_labels),
        "train_ids": ids, "dev_ids": dids, "selection": "dev macro-F1, ties dev loss then earlier epoch"}
    out = Path(args.output)
    protected = (ROOT / args.config, args.train_features, args.dev_features, ROOT / cfg["prepared_root"],
                 ROOT / "src", ROOT / "models", ROOT / "datasets", ROOT / ".venv")
    with training_run(out, metadata, protected) as run:
        try:
            epoch_files = []
            def save_epoch(epoch, logits):
                name = f"dev_epochs/epoch_{epoch:02d}.jsonl"
                probs = logits.softmax(-1).tolist()
                write_jsonl(out / name, [dict(id=i, condition=meta["condition"], epoch=epoch,
                    status="ok", prediction=int(z.argmax()), class_order=list(LABELS),
                    logits=z.tolist(), probabilities=p) for i, z, p in zip(dids, logits, probs)])
                epoch_files.append(name)
            with TrainingLog(out) as logger:
                model, mean, std, history, epoch = fit(x, y, dx, dy, cfg["probe"], args.seed, logger=logger,
                    epoch_callback=save_epoch if cfg["probe"].get("save_dev_epochs", False) else None)
            from safetensors.torch import save_file
            save_file(model.state_dict(), out / "head.safetensors")
            np.savez(out / "normalizer.npz", mean=mean, std=std)
            save_json(out / "head_config.json", {"input_dim": x.shape[1], **cfg["probe"], "encoder_signature": meta["encoder_signature"],
                "condition": meta["condition"], "dataset": meta["dataset"], "class_order": list(LABELS)})
            write_jsonl(out / "dev_predictions.jsonl", predictions(model, (dx - mean) / std, dids, meta["condition"]))
            finish_run(out, run, best_epoch=epoch, parameters=sum(p.numel() for p in model.parameters()),
                       files_sha256={name: file_hash(out / name) for name in
                           ("head.safetensors", "normalizer.npz", "head_config.json", "dev_predictions.jsonl", *LOG_FILES, *epoch_files)})
        except BaseException as exc:
            save_json(out / "run.json", dict(run, status="failed", error_type=type(exc).__name__,
                error=str(exc), partial_logs_preserved=True))
            raise



def predict(args):
    torch.set_num_threads(4)
    x, ids, meta = load_features(args.features)
    ckpt = Path(args.checkpoint)
    run = load_json(ckpt / "run.json")
    if run["status"] != "complete":
        raise ValueError("Incomplete training run")
    for file, sha in run["files_sha256"].items():
        if file_hash(ckpt / file) != sha:
            raise ValueError("Checkpoint changed")
    settings = load_json(ckpt / "head_config.json")
    if settings["class_order"] != list(LABELS) or settings["condition"] != meta["condition"] or settings["encoder_signature"] != meta["encoder_signature"] or settings["dataset"] != meta["dataset"]:
        raise ValueError("Checkpoint/feature mismatch")
    from safetensors.torch import load_file
    model = head(settings["input_dim"], settings["hidden_size"], settings["dropout"], settings.get("activation", "gelu"))
    model.load_state_dict(load_file(ckpt / "head.safetensors"), strict=True)
    with np.load(ckpt / "normalizer.npz", allow_pickle=False) as normalizer:
        x = (x - normalizer["mean"]) / normalizer["std"]
    new = start_run(args.output, {"kind": "probe_prediction", "condition": meta["condition"],
        "device": "cpu", "precision": "float32", "cpu_threads": 4,
        "dataset": meta["dataset"], "split": meta["split"], "planned_ids": ids,
        "checkpoint": str(ckpt.resolve()), "checkpoint_sha256": run["files_sha256"],
        "feature_sha256": meta["features_sha256"]})
    output = Path(args.output) / "predictions.jsonl"
    write_jsonl(output, predictions(model, x, ids, meta["condition"]))
    finish_run(args.output, new, predictions_sha256=file_hash(output))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", default="configs/round1.json")
    t.add_argument("--train-features", required=True)
    t.add_argument("--dev-features", required=True)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--output", required=True)
    v = sub.add_parser("predict")
    v.add_argument("--features", required=True)
    v.add_argument("--checkpoint", required=True)
    v.add_argument("--output", required=True)
    args = p.parse_args()
    (train if args.command == "train" else predict)(args)


if __name__ == "__main__":
    main()
