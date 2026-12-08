"""Manual full-anchor train/predict stages using verified frozen feature pairs."""
from __future__ import annotations

import argparse
import csv
import math
import shutil
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn.attention import SDPBackend, sdpa_kernel

from .anchor_models import CONDITIONS, build_model, objective
from .common import (ROOT, LABELS, append_jsonl, config, digest, environment, file_hash,
    finish_run, indexed, load_json, prepared, read_jsonl, resolve_device, save_json,
    seed_everything, start_run, write_jsonl)
from .evaluate import metrics
from .joint_features import verified
from .run_logging import TrainingLog
from .training_run import checked_output, output_lock

IMPLEMENTATION = ("anchor_models.py", "anchors.py", "common.py", "joint_features.py",
                  "probe.py", "evaluate.py", "run_logging.py", "training_run.py")
SELECTION = "dev macro_f1 maximum; ties predictive NLL minimum; then earliest epoch"


def protocol(path):
    cfg = config(path)
    if cfg.get("experiment") != "mechanism_anchors_v1" or cfg.get("conditions") != list(CONDITIONS):
        raise ValueError("Expected the full-anchor v1 protocol")
    base = config(cfg["baseline_config"])
    if base.get("experiment") != "joint_baseline_v1" or base["conditions"] != ["text", "image", "joint"]:
        raise ValueError("Anchors require the matched joint baseline configuration")
    t = cfg["training"]
    for key in ("epochs", "batch_size", "hidden_size", "log_every_steps", "cpu_threads"):
        if type(t[key]) is not int or t[key] < 1:
            raise ValueError(f"Invalid {key}")
    if t["hidden_size"] % cfg["misa"]["attention_heads"]:
        raise ValueError("Hidden size must be divisible by attention heads")
    for key in ("learning_rate", "gradient_clip_norm"):
        if not math.isfinite(t[key]) or t[key] <= 0:
            raise ValueError(f"Invalid {key}")
    if cfg["seeds"] != [42, 13, 87]:
        raise ValueError("Keep all three registered seeds")
    if cfg["ecml"]["annealing"] != {"C-A50": 50, "C-A10": 10} or cfg["ecml"]["conflict_weight"] != 1.:
        raise ValueError("Full ECML anchors require A50/A10 and the complete conflict loss")
    if any(cfg["misa"][k] != v for k,v in {"cmd_weight":1., "diff_weight":.3, "recon_weight":1., "cmd_moments":5}.items()):
        raise ValueError("F-full requires all three original regularization components")
    if "input_dims" in cfg:
        raise ValueError("Production anchor inputs are fixed at 768 and 1280 dimensions")
    return cfg, base


def pair(base, dataset, split):
    """Input-only loading. No label file is accessed by this function."""
    if split not in ("train", "dev", "test"):
        raise ValueError("Use complete train/dev/test features")
    manifest = prepared(base, dataset, split)
    rows = read_jsonl(manifest)
    ids = list(indexed(rows))
    arrays, signatures, sources = [], {}, {str(manifest): file_hash(manifest)}
    for condition in ("text", "image"):
        folder = ROOT / base["independent_feature_root"] / dataset / condition / split
        x, order, meta, _ = verified(base, folder, dataset, condition, split)
        positions = {id_: j for j, id_ in enumerate(order)}
        arrays.append(x[[positions[i] for i in ids]])
        signatures[condition] = meta["encoder_signature"]
        for name in ("run.json", "features.npz", "records.jsonl"):
            sources[str(folder / name)] = file_hash(folder / name)
    return np.concatenate(arrays, axis=1), ids, rows, signatures, sources


def labels_for(base, dataset, split, ids):
    path = prepared(base, dataset, split, "labels")
    labels = indexed(read_jsonl(path))
    if set(labels) != set(ids) or any(type(r["label"]) is not int or r["label"] not in (0, 1, 2) for r in labels.values()):
        raise ValueError("Labels must match every input ID and three-class schema")
    return np.array([labels[i]["label"] for i in ids], dtype=np.int64), {str(path): file_hash(path)}


def check_hashes(sources):
    for path, sha in sources.items():
        if file_hash(path) != sha:
            raise ValueError(f"Source changed: {path}")


@contextmanager
def anchor_run(output, metadata, protected):
    """Same-training replacement using the existing bounded path/OS lock checks."""
    out = checked_output(output, protected)
    identity = {**metadata, "environment": environment(), "implementation": {
        name: file_hash(Path(__file__).parent / name) for name in IMPLEMENTATION}}
    signature = digest(identity)
    with output_lock(out):
        replaced = None
        if out.exists():
            old = load_json(out / "run.json")
            previous = old.get("anchor_identity")
            if not previous or old.get("anchor_signature") != digest(previous):
                raise ValueError("Cannot verify existing anchor run; nothing overwritten")
            for name, sha in previous["implementation"].items():
                if file_hash(out / "source" / name) != sha:
                    raise ValueError("Saved anchor source changed; nothing overwritten")
            if signature != old["anchor_signature"]:
                raise ValueError("Anchor training differs; use a new ANCHOR_RUNS_ROOT. Nothing overwritten")
            replaced = {"run_sha256": file_hash(out / "run.json"), "status": old["status"],
                        "created_utc": old["created_utc"]}
            checked_output(out, protected)
            print(f"Identical anchor training verified; overwriting: {out}", flush=True)
            shutil.rmtree(out)
        run = start_run(out, dict(metadata, anchor_identity=identity, anchor_signature=signature, replaced_run=replaced))
        yield out, run


def normalizer(x):
    mean = x.mean(0, dtype=np.float64).astype(np.float32)
    std = x.std(0, dtype=np.float64).astype(np.float32)
    return mean, np.where(std < 1e-6, 1., std).astype(np.float32)


def finite_output(out):
    for key, value in out.items():
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Non-finite model output: {key}")


def evaluate_model(model, x, condition, cfg, device, epoch, labels=None):
    """Fixed-order batching; loss components require labels, forward never does."""
    model.eval()
    collected, blocks = {}, []
    bs = cfg["training"]["batch_size"]
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for start in range(0, len(x), bs):
            bx = torch.from_numpy(x[start:start + bs]).to(device)
            out = model(bx[:, :model.input_dims[0]], bx[:, model.input_dims[0]:])
            finite_output(out)
            for key, value in out.items():
                collected.setdefault(key, []).append(value.cpu().numpy())
            if labels is not None:
                by = torch.as_tensor(labels[start:start + bs], device=device)
                loss, parts = objective(condition, cfg, out, by, epoch)
                values = {key: float(v) for key, v in parts.items()}
                values.update(total=float(loss), predictive_nll=float(torch.nn.functional.nll_loss(out["log_probabilities"], by)))
                if not all(math.isfinite(v) for v in values.values()):
                    raise FloatingPointError("Non-finite evaluation loss component")
                blocks.append(dict(start=start, stop=start + len(bx), n=len(bx), components=values))
    arrays = {key: np.concatenate(values) for key, values in collected.items()}
    report = None
    if labels is not None:
        avg = {key: sum(b["n"] * b["components"][key] for b in blocks) / len(x)
               for key in blocks[0]["components"]}
        report = {"components": avg, "blocks": blocks,
                  "metrics": metrics(labels, arrays["probabilities"].argmax(-1))}
    return arrays, report


def prediction_rows(ids, arrays, condition, epoch=None):
    for i, id_ in enumerate(ids):
        lp = arrays["log_probabilities"][i]
        p = arrays["probabilities"][i]
        row = dict(id=id_, condition=condition, status="ok", prediction=int(p.argmax()),
                   class_order=list(LABELS), probabilities=p.tolist(), log_probabilities=lp.tolist(),
                   tied_maximum=bool(np.count_nonzero(p == p.max()) > 1))
        if epoch is not None:
            row["epoch"] = epoch
        if "logits" in arrays:
            row["logits"] = arrays["logits"][i].tolist()
        else:
            row["internal"] = {name: dict(evidence=arrays[f"e_{name}"][i].tolist(),
                alpha=arrays[f"alpha_{name}"][i].tolist(), probabilities=arrays[f"p_{name}"][i].tolist(),
                uncertainty=float(arrays[f"u_{name}"][i, 0]),
                prediction=int(arrays[f"p_{name}"][i].argmax())) for name in ("text", "image")}
        yield row


def save_outputs(folder, ids, arrays, condition, epoch):
    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl(folder / "predictions.jsonl", prediction_rows(ids, arrays, condition, epoch))
    name = "latent_states.npz" if condition == "F-full" else "evidence.npz"
    np.savez_compressed(folder / name, ids=np.array(ids), **arrays)
    save_json(folder / "state_index.json", dict(ids=ids, condition=condition, epoch=epoch,
        arrays={k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
        token_order=["private_text", "private_image", "shared_text", "shared_image"] if condition == "F-full" else None,
        state_file=name, state_sha256=file_hash(folder / name)))


def fit(x, y, dx, dy, ids, dids, condition, cfg, seed, device, output, logger):
    """Only train/dev arguments. Final eval arrays are reused, not inferred twice."""
    settings = cfg["training"]
    seed_everything(seed)
    torch.set_num_threads(settings["cpu_threads"])
    mean, std = normalizer(x)
    x, dx = (x - mean) / std, (dx - mean) / std
    if not np.isfinite(x).all() or not np.isfinite(dx).all():
        raise FloatingPointError("Non-finite normalized features")
    dims = cfg.get("input_dims", [768, 1280])  # Synthetic tests use smaller declared inputs.
    model = build_model(condition, cfg, dims).to(device)
    model.input_dims = dims
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, output / "initial.safetensors")
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y), torch.arange(len(y))),
        batch_size=settings["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)
    best_key, best_epoch, best_state, best_arrays, history = None, 0, None, None, []
    global_step = samples_seen = stale = 0
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    logger.message(f"START {condition} seed={seed} device={device} FP32 train_n={len(y)} dev_n={len(dy)} epochs={settings['epochs']} steps_per_epoch={len(loader)}")
    with (output / "loss_components.jsonl").open("x", encoding="utf-8") as component_file, (output / "loss_components.csv").open("x", encoding="utf-8", newline="") as component_csv:
        writer = None
        try:
            for epoch in range(1, settings["epochs"] + 1):
                epoch_started = time.perf_counter()
                model.train()
                total = hits = count = window_total = window_hits = window_n = 0
                component_sums = {}
                for step, (bx, by, indices) in enumerate(loader, 1):
                    batch_started = time.perf_counter()
                    bx, by = bx.to(device), by.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    with sdpa_kernel(SDPBackend.MATH):
                        out = model(bx[:, :dims[0]], bx[:, dims[0]:])
                        finite_output(out)
                        loss, parts = objective(condition, cfg, out, by, epoch)
                        values = {key: float(value.detach()) for key, value in parts.items()}
                        value = float(loss.detach())
                        if not all(math.isfinite(v) for v in [value, *values.values()]):
                            raise FloatingPointError("Non-finite training loss component")
                        loss.backward()
                    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip_norm"], error_if_nonfinite=True))
                    optimizer.step()
                    if any(not torch.isfinite(p).all() for p in model.parameters()):
                        raise FloatingPointError("Non-finite parameter after optimizer update")
                    n = len(by)
                    correct = int((out["probabilities"].detach().argmax(-1) == by).sum())
                    global_step += 1; samples_seen += n; count += n; hits += correct
                    total += value * n; window_total += value * n; window_hits += correct; window_n += n
                    for key, v in values.items():
                        component_sums[key] = component_sums.get(key, 0.) + v * n
                    duration = time.perf_counter() - batch_started
                    display = global_step % settings["log_every_steps"] == 0 or step == len(loader)
                    logger.step(dict(global_step=global_step, epoch=epoch, step_in_epoch=step, steps_in_epoch=len(loader),
                        batch_size=n, samples_seen=samples_seen, loss=value, batch_accuracy=correct/n,
                        window_loss=window_total/window_n, window_accuracy=window_hits/window_n, window_samples=window_n,
                        epoch_loss_so_far=total/count, learning_rate=optimizer.param_groups[0]["lr"],
                        grad_norm_before_clip=norm, gradient_clipped=norm > settings["gradient_clip_norm"],
                        step_seconds=duration, elapsed_seconds=time.perf_counter()-started,
                        samples_per_second=n/max(duration, 1e-12), batch_indices=indices.tolist()), display)
                    component_row = dict(global_step=global_step, epoch=epoch, batch_size=n, total=value, **values)
                    append_jsonl(component_file, component_row)
                    if writer is None:
                        writer = csv.DictWriter(component_csv, fieldnames=list(component_row)); writer.writeheader()
                    writer.writerow(component_row); component_csv.flush()
                    if display:
                        logger.message("COMPONENTS " + " ".join(f"{k}={v:.6f}" for k, v in values.items()))
                        window_total = window_hits = window_n = 0
                train_arrays, train_report = evaluate_model(model, x, condition, cfg, device, epoch, y)
                dev_arrays, dev_report = evaluate_model(model, dx, condition, cfg, device, epoch, dy)
                for split, order, arrays, report in (("train", ids, train_arrays, train_report), ("dev", dids, dev_arrays, dev_report)):
                    write_jsonl(output / f"{split}_by_epoch/epoch_{epoch:02d}.jsonl", prediction_rows(order, arrays, condition, epoch))
                    save_json(output / f"{split}_by_epoch/epoch_{epoch:02d}.loss.json", report)
                dev_nll = dev_report["components"]["predictive_nll"]
                key = (dev_report["metrics"]["macro_f1"], -dev_nll)
                improved = best_key is None or key > best_key
                if improved:
                    best_key, best_epoch, stale = key, epoch, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_arrays = train_arrays, dev_arrays
                else:
                    stale += 1
                train_nll = train_report["components"]["predictive_nll"]
                entry = dict(epoch=epoch, global_step=global_step, train_loss=total/count, train_accuracy=hits/count,
                    train_eval_loss=train_nll, train_eval_accuracy=train_report["metrics"]["accuracy"],
                    dev_loss=dev_nll, dev=dev_report["metrics"], dev_minus_train_eval_loss=dev_nll-train_nll,
                    learning_rate=optimizer.param_groups[0]["lr"], is_best=improved, best_epoch=best_epoch, stale_epochs=stale,
                    epoch_seconds=time.perf_counter()-epoch_started, elapsed_seconds=time.perf_counter()-started,
                    train_online_components={k:v/count for k,v in component_sums.items()},
                    train_eval_components=train_report["components"], dev_components=dev_report["components"])
                history.append(entry); logger.epoch(entry)
                logger.message(f"OBJECTIVE eval_train={train_report['components']['total']:.6f} eval_dev={dev_report['components']['total']:.6f}; selection uses predictive NLL, not total objective")
        except BaseException as exc:
            save_json(output / "failure_context.json", dict(epoch=locals().get("epoch"),
                last_completed_step=global_step, current_batch_indices=indices.tolist() if "indices" in locals() else [],
                train_ids=ids, error_type=type(exc).__name__, error=str(exc)))
            raise
    save_file(best_state, output / "model.safetensors")
    np.savez(output / "normalizer.npz", mean=mean, std=std)
    save_outputs(output / "selected_train", ids, best_arrays[0], condition, best_epoch)
    save_outputs(output / "selected_dev", dids, best_arrays[1], condition, best_epoch)
    logger.message(f"FINISHED {condition} steps={global_step} best_epoch={best_epoch}; selected outputs reused from epoch evaluation")
    return dict(best_epoch=best_epoch, parameters=sum(p.numel() for p in model.parameters()),
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        completed_epochs=len(history), completed_steps=global_step)


def file_manifest(output):
    return {p.relative_to(output).as_posix(): file_hash(p) for p in sorted(output.rglob("*"))
            if p.is_file() and p.relative_to(output).parts[0] != "source" and p.name != "run.json"}


def train(args):
    cfg, base = protocol(args.config)
    if args.seed not in cfg["seeds"]:
        raise ValueError("Use a registered seed")
    device = resolve_device(args.device)
    x, ids, rows, sig, sources = pair(base, args.dataset, "train")
    dx, dids, drows, dsig, dsources = pair(base, args.dataset, "dev")
    y, ls = labels_for(base, args.dataset, "train", ids)
    dy, dls = labels_for(base, args.dataset, "dev", dids)
    if sig != dsig or x.shape[1] != 2048 or set(y) != {0, 1, 2}:
        raise ValueError("Invalid train/dev encoder signatures, dimensions or training classes")
    if {r["group_id"] for r in rows} & {r["group_id"] for r in drows}:
        raise ValueError("Train/dev source groups overlap")
    sources = {**sources, **dsources, **ls, **dls, str((ROOT / args.config).resolve()): file_hash(ROOT / args.config),
               str((ROOT / cfg["baseline_config"]).resolve()): file_hash(ROOT / cfg["baseline_config"])}
    metadata = dict(kind="anchor_training", condition=args.condition, dataset=args.dataset, seed=args.seed,
        config=cfg, data_config=base, device=str(device), precision="float32", sdpa_backend="math",
        gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda_runtime=torch.version.cuda, deterministic_algorithms=True, tf32=False,
        train_ids=ids, dev_ids=dids, encoder_signatures=sig, sources_sha256=sources,
        selection=SELECTION, class_order=list(LABELS), trainable_components="full adapted method; encoders frozen")
    protected = [ROOT / name for name in ("src", "configs", "models", "datasets", ".venv", "data", "cache", "literature")]
    protected.extend(Path(p) for p in sources)
    check_hashes(sources)
    print(f"Verified frozen feature pairs; training {args.condition} on {args.dataset}, seed={args.seed}. "
          "RoBERTa/CLIP stay frozen; all adapted method components train.", flush=True)
    with anchor_run(args.output, metadata, protected) as (out, run):
        try:
            with TrainingLog(out) as logger:
                result = fit(x, y, dx, dy, ids, dids, args.condition, cfg, args.seed, device, out, logger)
            save_json(out / "model_config.json", dict(config=cfg, data_config=base, condition=args.condition,
                input_dims=[768, 1280], encoder_signatures=sig, class_order=list(LABELS), best_epoch=result["best_epoch"]))
            check_hashes(sources)
            finish_run(out, run, **result, files_sha256=file_manifest(out))
        except BaseException as exc:
            save_json(out / "run.json", dict(run, status="failed", error_type=type(exc).__name__,
                error=str(exc), partial_logs_preserved=True))
            raise


def checkpoint(folder, check_sources=True):
    folder = Path(folder)
    run = load_json(folder / "run.json")
    if run.get("status") != "complete" or run.get("kind") != "anchor_training":
        raise ValueError(f"Incomplete anchor checkpoint: {folder}")
    if run.get("anchor_signature") != digest(run.get("anchor_identity")):
        raise ValueError("Anchor identity changed")
    for name, sha in run["files_sha256"].items():
        if file_hash(folder / name) != sha:
            raise ValueError(f"Checkpoint artifact changed: {name}")
    for name, sha in run["source_hashes"].items():
        if file_hash(folder / "source" / name) != sha:
            raise ValueError("Checkpoint source snapshot changed")
    if check_sources:
        check_hashes(run["sources_sha256"])
    return run


def predict(args):
    ckpt = Path(args.checkpoint)
    run = checkpoint(ckpt)
    cfg, base = run["config"], run["data_config"]
    device = resolve_device(args.device)
    seed_everything(run["seed"])
    torch.set_num_threads(cfg["training"]["cpu_threads"])
    for name in IMPLEMENTATION:
        if file_hash(Path(__file__).parent / name) != run["anchor_identity"]["implementation"][name]:
            raise ValueError("Prediction implementation changed since training; preserve original protocol")
    x, ids, _, sig, sources = pair(base, run["dataset"], "test")
    if sig != run["encoder_signatures"]:
        raise ValueError("Test encoder identity differs from training")
    settings = load_json(ckpt / "model_config.json")
    if settings["class_order"] != list(LABELS) or settings["condition"] != run["condition"]:
        raise ValueError("Checkpoint configuration mismatch")
    checkpoint_hashes = {name: run["files_sha256"][name] for name in ("model.safetensors", "normalizer.npz", "model_config.json")}
    metadata = dict(kind="anchor_prediction", dataset=run["dataset"], condition=run["condition"], seed=run["seed"],
        split="test", planned_ids=ids, checkpoint=str(ckpt.resolve()), checkpoint_artifacts=checkpoint_hashes,
        sources_sha256=sources, device=str(device), precision="float32", sdpa_backend="math")
    metadata.update(gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda_runtime=torch.version.cuda, deterministic_algorithms=True, tf32=False)
    out = checked_output(args.output, [ckpt, *(Path(p) for p in sources), ROOT / "src", ROOT / "configs"])
    with output_lock(out):
        archived = None
        if out.exists():
            old = load_json(out / "run.json")
            if any(old.get(k) != v for k,v in metadata.items()):
                raise ValueError("Existing prediction differs; use a new output directory")
            if old.get("status") == "complete":
                check_hashes({str(out / k):v for k,v in old["files_sha256"].items()})
                print(f"Reusing verified predictions: {out}; no inference")
                return
            if old.get("status") not in ("started", "failed"):
                raise ValueError("Unrecognized prediction state; nothing replaced")
            # Preserve an interrupted identical inference before retrying the same
            # standard path. Both move targets are resolved inside the workspace.
            protected = [ckpt, *(Path(p) for p in sources), ROOT / "src", ROOT / "configs"]
            archive = checked_output(out.with_name(f"{out.name}.incomplete-{uuid.uuid4().hex[:12]}"), protected)
            checked_output(out, protected)
            out.rename(archive)
            archived = str(archive)
            print(f"Preserved incomplete identical prediction: {archive}; restarting inference")
        model = build_model(run["condition"], cfg, settings["input_dims"]).to(device)
        model.input_dims = settings["input_dims"]
        model.load_state_dict(load_file(ckpt / "model.safetensors"), strict=True)
        with np.load(ckpt / "normalizer.npz", allow_pickle=False) as norm:
            x = (x - norm["mean"]) / norm["std"]
        if not np.isfinite(x).all():
            raise FloatingPointError("Non-finite test features")
        new = start_run(out, dict(metadata, archived_incomplete_run=archived))
        try:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            arrays, _ = evaluate_model(model, x, run["condition"], cfg, device, run["best_epoch"])
            save_outputs(out, ids, arrays, run["condition"], run["best_epoch"])
            check_hashes(sources)
            check_hashes({str(ckpt / k):v for k,v in checkpoint_hashes.items()})
            finish_run(out, new, files_sha256=file_manifest(out),
                peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
        except BaseException as exc:
            save_json(out / "run.json", dict(new, status="failed", error_type=type(exc).__name__, error=str(exc)))
            raise
    print(f"Saved {len(ids)} full test predictions and raw states: {out}")


def check(args):
    cfg, base = protocol(args.config)
    from .summarize import check_sources
    for dataset in base["datasets"]:
        for split in ("train", "dev", "test"):
            x, ids, _, _, _ = pair(base, dataset, split)
            print(f"Verified {dataset}/{split}: {len(ids)} paired frozen features, shape={x.shape}; no inference")
    for split in ("dev", "test"):
        check_sources(base, ROOT / cfg["baseline_runs_root"], ROOT / cfg["baseline_feature_root"], split, cfg["seeds"], False)
    print("Required baseline files present. Ready for manual training; no model run started.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check"); c.add_argument("--config", default="configs/mechanism_anchors.json")
    t = sub.add_parser("train")
    t.add_argument("--config", default="configs/mechanism_anchors.json")
    t.add_argument("--dataset", required=True, choices=("twitter2015", "twitter2017"))
    t.add_argument("--condition", choices=CONDITIONS, required=True)
    t.add_argument("--seed", type=int, choices=(42, 13, 87), required=True)
    t.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    t.add_argument("--output", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        {"check": check, "train": train, "predict": predict}[args.command](args)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
