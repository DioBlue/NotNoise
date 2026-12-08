"""Manual CLIP-projector-RoBERTa stages; no training starts on import/check."""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .common import (ROOT, LABELS, config, digest, environment, file_hash, finish_run,
                     load_json, prepared, resolve_device, save_json, seed_everything,
                     start_run, write_jsonl, append_jsonl)
from .clip_roberta_data import (Bank, Collator, asset_identity, check_disjoint,
    code_identity, ensure_cache, extract, labels_for, load_rows, roberta_tokenizer, verify_files)
from .clip_roberta_model import build_model, optimizer_for, tensor_state_hash
from .evaluate import metrics
from .training_run import checked_output, output_lock

SELECTION = "dev macro_f1 max; ties NLL min; ties earliest epoch"


def protocol(path):
    c = config(path); base = config(c["base_config"])
    if c["experiment"] != "clip_roberta_v1" or c["conditions"] != ["T", "V"]:
        raise ValueError("Expected registered T/V protocol")
    if c["datasets"] != ["twitter2015", "twitter2017"] or c["seeds"] != [42, 13, 87]:
        raise ValueError("Keep both datasets and all paired seeds")
    if base["view"] != "group_clean" or c["clip_length"] != 77:
        raise ValueError("v1 requires group_clean and native CLIP context 77")
    if c["roberta_mode"] not in ("frozen", "finetune"):
        raise ValueError("Unknown RoBERTa update scope")
    for key in ("aspect_length", "native_length", "prefix_tokens", "projector_hidden", "feature_batch_size"):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(key)
    if c["aspect_length"] + c["prefix_tokens"] + 4 > 512 or c["native_length"] > 512 or c["native_length"] <= c["aspect_length"] + 4:
        raise ValueError("Invalid RoBERTa token budget")
    if not 0 <= c["dropout"] < 1:
        raise ValueError("Invalid dropout")
    t = c["training"]
    for key in ("epochs", "batch_size", "micro_batch_size", "cpu_threads"):
        if type(t[key]) is not int or t[key] < 1:
            raise ValueError(key)
    if t["micro_batch_size"] > t["batch_size"]:
        raise ValueError("Microbatch exceeds effective batch")
    for key in ("projector_lr", "roberta_lr", "gradient_clip_norm"):
        if not math.isfinite(t[key]) or t[key] <= 0:
            raise ValueError(key)
    if not 0 <= t["warmup_ratio"] < 1 or not math.isfinite(t["weight_decay"]) or t["weight_decay"] < 0:
        raise ValueError("Invalid optimizer settings")
    for key in ("runs_root", "cache_root", "check_root"):
        checked_output(ROOT / c[key], [ROOT / "models", ROOT / "data", ROOT / "src", ROOT / "datasets"])
    return c, base


def identity(c, assets, device):
    return dict(config=c, assets=assets, code=code_identity(), environment=environment(),
                device=str(device), cuda_runtime=torch.version.cuda,
                gpu_name=torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
                precision="float32", selection=SELECTION, class_order=list(LABELS))


def run_path(c, dataset, condition, seed):
    return ROOT / c["runs_root"] / c["roberta_mode"] / dataset / condition / f"s{seed}"


def receipt_path(c, device):
    version = digest(dict(config=c, code=code_identity(), environment=environment()))[:16]
    return ROOT / c["check_root"] / c["roberta_mode"] / str(device) / f"receipt_{version}.json"


def require_receipt(c, assets, device):
    r = load_json(receipt_path(c, device))
    if r.get("status") != "passed" or r["identity"] != identity(c, assets, device):
        raise ValueError("Run resource-check for this exact code/config/assets/device first")


def evaluate(model, bank, collate, device, batch_size):
    model.eval(); parts = []
    with torch.no_grad():
        for start in range(0, len(bank), batch_size):
            ix = np.arange(start, min(start + batch_size, len(bank)))
            out = model(**collate(bank, ix, device))
            if not torch.isfinite(out).all():
                raise FloatingPointError("Nonfinite logits")
            parts.append(out.float().cpu())
    logits = torch.cat(parts).numpy()
    lp = torch.from_numpy(logits).log_softmax(-1).numpy()
    return dict(logits=logits, log_probabilities=lp, probabilities=np.exp(lp))


def scored(arrays, y):
    from sklearn.metrics import confusion_matrix
    return dict(metrics=metrics(y, arrays["logits"].argmax(-1)),
                confusion_matrix=confusion_matrix(y, arrays["logits"].argmax(-1), labels=[0, 1, 2]).tolist(),
                nll=float(-arrays["log_probabilities"][np.arange(len(y)), y].mean(dtype=np.float64)))


def predictions(bank, arrays, epoch):
    return [dict(id=id_, condition=bank.condition, status="ok", selected_epoch=epoch,
                 prediction=int(arrays["logits"][i].argmax()),
                 **{k: v[i].tolist() for k, v in arrays.items()}) for i, id_ in enumerate(bank.ids)]


def fit(model, train, dev, y, dy, collate, c, seed, device, out):
    t = c["training"]; optimizer = optimizer_for(model, t)
    total_steps = math.ceil(len(train) / t["batch_size"]) * t["epochs"]
    warm = max(1, int(total_steps * t["warmup_ratio"])) if t["warmup_ratio"] else 0
    def lr_factor(step):
        if step < warm:
            return (step + 1) / warm
        return max(0.0, (total_steps - step) / max(1, total_steps - warm))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    rng = torch.Generator().manual_seed(seed)
    best_key, best_epoch, best_state = None, None, None
    updates, started = 0, time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with (out / "steps.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, t["epochs"] + 1):
            model.train(); order = torch.randperm(len(train), generator=rng).numpy()
            total_loss = 0.0
            for start in range(0, len(order), t["batch_size"]):
                ix = order[start:start + t["batch_size"]]
                optimizer.zero_grad(set_to_none=True); value = 0.0
                for sub in range(0, len(ix), t["micro_batch_size"]):
                    mi = ix[sub:sub + t["micro_batch_size"]]
                    logits = model(**collate(train, mi, device))
                    # Sum / actual effective batch handles final uneven groups.
                    loss = torch.nn.functional.cross_entropy(logits, torch.as_tensor(y[mi], device=device), reduction="sum") / len(ix)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite CE")
                    loss.backward(); value += float(loss.detach())
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), t["gradient_clip_norm"], error_if_nonfinite=True))
                lr = [g["lr"] for g in optimizer.param_groups]
                optimizer.step(); scheduler.step(); updates += 1; total_loss += value * len(ix)
                append_jsonl(log, dict(epoch=epoch, step=updates, indices=ix.tolist(), loss=value,
                                       grad_norm=norm, learning_rates=lr, seconds=time.perf_counter() - started))
                if updates % 20 == 0:
                    print(f"epoch={epoch} step={updates}/{total_steps} CE={value:.4f}", flush=True)
            epoch_reports = {}
            for split, bank, gold in (("train", train, y), ("dev", dev, dy)):
                arrays = evaluate(model, bank, collate, device, t["micro_batch_size"])
                report = scored(arrays, gold); epoch_reports[split] = report
                write_jsonl(out / f"{split}_by_epoch/epoch_{epoch:02d}.jsonl", predictions(bank, arrays, epoch))
                save_json(out / f"{split}_by_epoch/epoch_{epoch:02d}.metrics.json", report)
            dr = epoch_reports["dev"]; key = (dr["metrics"]["macro_f1"], -dr["nll"])
            if best_key is None or key > best_key:
                best_key, best_epoch, best_state = key, epoch, model.trainable_state()
            save_json(out / f"epochs/{epoch:02d}.json", dict(epoch=epoch, train_ce=total_loss / len(train),
                      **epoch_reports, best_epoch=best_epoch, completed_steps=updates))
            print(f"epoch={epoch}/{t['epochs']} dev F1={key[0]:.4f} dev NLL={-key[1]:.4f} selected={best_epoch}", flush=True)
    save_file(model.trainable_state(), out / "last.safetensors")
    save_file(best_state, out / "model.safetensors")
    # Read back from disk before the selected outputs, rather than using memory.
    model.load_trainable(load_file(out / "model.safetensors"))
    for split, bank, gold in (("train", train, y), ("dev", dev, dy)):
        arrays = evaluate(model, bank, collate, device, t["micro_batch_size"])
        write_jsonl(out / f"selected_{split}/predictions.jsonl", predictions(bank, arrays, best_epoch))
        save_json(out / f"selected_{split}/metrics.json", scored(arrays, gold))
    return dict(best_epoch=best_epoch, completed_epochs=t["epochs"], completed_steps=updates,
                expected_steps=total_steps, seconds=time.perf_counter() - started,
                peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)


def all_files(folder):
    return {p.relative_to(folder).as_posix(): file_hash(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name not in ("run.json", "failure.json")}


def train(c, base, dataset, condition, seed, device, assets):
    require_receipt(c, assets, device)
    tb = Bank(c, base, dataset, "train", condition, device, assets)
    db = Bank(c, base, dataset, "dev", condition, device, assets)
    check_disjoint(dict(train=tb.rows, dev=db.rows))
    y, ys = labels_for(base, dataset, "train", tb.ids)
    dy, dys = labels_for(base, dataset, "dev", db.ids)
    if set(y) != {0, 1, 2}:
        raise ValueError("Training data must contain all three classes")
    sources = {**tb.sources, **db.sources, **ys, **dys}
    planned = dict(**identity(c, assets, device), dataset=dataset, condition=condition, seed=seed, sources=sources)
    folder = run_path(c, dataset, condition, seed)
    with output_lock(folder):
        if folder.exists():
            meta = load_json(folder / "run.json"); verify_files(folder, meta)
            if meta["identity"] != planned:
                raise ValueError("Existing training differs; use a new runs_root")
            print(f"Verified complete run: {folder}", flush=True); return
        meta = start_run(folder, dict(identity=planned, train_ids=tb.ids, dev_ids=db.ids))
        try:
            seed_everything(seed)
            model = build_model(c, base, native=condition == "N").to(device)
            before = tensor_state_hash(model.roberta.state_dict())
            initial = tensor_state_hash(model.trainable_state())
            # Paired runs must start from identical downstream trainable weights.
            other = run_path(c, dataset, "V" if condition == "T" else "T", seed)
            if condition != "N" and (other / "run.json").exists():
                om = load_json(other / "run.json")
                if om.get("initial_trainable_sha256", initial) != initial:
                    raise ValueError("Paired initialization differs")
            save_json(folder / "initialization.json", dict(trainable_sha256=initial,
                roberta_sha256=before, trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
            collate = Collator(c, roberta_tokenizer(base))
            # Record exactly what RoBERTa sees, including native truncation.
            traces = []
            for split, bank in (("train", tb), ("dev", db)):
                for i in range(len(bank)):
                    batch = collate(bank, [i], "cpu")
                    tr = dict(id=bank.ids[i], split=split, input_ids=batch["input_ids"][0].tolist(),
                              attention_mask=batch["attention_mask"][0].tolist())
                    if condition == "N":
                        row = bank.rows[i]
                        full = collate.tokenizer(row["target"], row["text"], truncation=False)["input_ids"]
                        tr.update(original_tokens=len(full), truncated=len(full) > c["native_length"])
                    traces.append(tr)
            write_jsonl(folder / "roberta_inputs.jsonl", traces)
            result = fit(model, tb, db, y, dy, collate, c, seed, device, folder)
            after = tensor_state_hash(model.roberta.state_dict())
            if c["roberta_mode"] == "frozen" and before != after:
                raise ValueError("Frozen RoBERTa changed")
            finish_run(folder, meta, files=all_files(folder), initial_trainable_sha256=initial,
                       roberta_before_sha256=before, roberta_after_sha256=after,
                       checkpoint_scope="trainable parameters only; base assets required", **result)
        except BaseException as exc:
            save_json(folder / "failure.json", dict(error=repr(exc))); raise


def verified_training(c, base, dataset, condition, seed, device, assets):
    folder = run_path(c, dataset, condition, seed)
    m = load_json(folder / "run.json"); verify_files(folder, m)
    expected = dict(**identity(c, assets, device), dataset=dataset, condition=condition, seed=seed,
                    sources=m["identity"]["sources"])
    if m["identity"] != expected or m["completed_epochs"] != c["training"]["epochs"] or m["completed_steps"] != m["expected_steps"]:
        raise ValueError("Training identity/completion mismatch")
    for name, sha in m["identity"]["sources"].items():
        if file_hash(name) != sha:
            raise ValueError(f"Training source changed: {name}")
    return folder, m


def require_all_trained(c, base, device, assets):
    for ds in c["datasets"]:
        for seed in c["seeds"]:
            for cond in c["conditions"]:
                verified_training(c, base, ds, cond, seed, device, assets)


def predict(c, base, dataset, condition, seed, device, assets):
    require_all_trained(c, base, device, assets)
    checkpoint, cm = verified_training(c, base, dataset, condition, seed, device, assets)
    bank = Bank(c, base, dataset, "test", condition, device, assets)
    check_disjoint({s: load_rows(base, dataset, s) for s in ("train", "dev", "test")})
    folder = checkpoint / "test"
    planned = dict(identity=identity(c, assets, device), sources=bank.sources,
                   checkpoint_sha256=file_hash(checkpoint / "model.safetensors"), ids=bank.ids)
    with output_lock(folder):
        # Predictions live outside the hashed training artifact, see all_files.
        if folder.exists():
            previous = load_json(folder / "run.json"); verify_files(folder, previous)
            if any(previous[k] != v for k, v in planned.items()):
                raise ValueError("Test contract changed; preserve this version and choose a new runs_root")
            for path, sha in previous["label_sources"].items():
                if file_hash(path) != sha: raise ValueError("Test labels changed")
            print(f"Verified existing test predictions: {folder}"); return
        meta = start_run(folder, planned)
        seed_everything(seed); model = build_model(c, base, native=condition == "N").to(device)
        model.load_trainable(load_file(checkpoint / "model.safetensors"))
        arrays = evaluate(model, bank, Collator(c, roberta_tokenizer(base)), device, c["training"]["micro_batch_size"])
        write_jsonl(folder / "predictions.jsonl", predictions(bank, arrays, cm["best_epoch"]))
        # Test labels are read only after all predictions have been written.
        y, sources = labels_for(base, dataset, "test", bank.ids)
        save_json(folder / "metrics.json", scored(arrays, y))
        finish_run(folder, meta, files=all_files(folder), label_sources=sources)


def resource_check(c, base, device, assets):
    """Small engineering updates on train inputs only; never production weights."""
    target = receipt_path(c, device)
    if target.exists():
        require_receipt(c, assets, device)
        print(f"Verified existing receipt: {target}"); return
    n = c["training"]["micro_batch_size"]
    rows = load_rows(base, c["datasets"][0], "train")[:n]
    if len(rows) != n:
        raise ValueError("Resource microbatch exceeds train size")
    results = []; initial = None
    from tempfile import TemporaryDirectory
    for cond in ("T", "V", "N"):
        seed_everything(42)
        feats = None
        if cond != "N":
            feats, _, stats = extract(c, base, rows, cond, device)
        model = build_model(c, base, native=cond == "N").to(device)
        state = model.trainable_state(); init_hash = tensor_state_hash(state)
        if cond == "T": initial = init_hash
        if cond == "V" and initial != init_hash:
            raise ValueError("Paired initial weights differ")
        before = tensor_state_hash(model.roberta.state_dict())
        tok = roberta_tokenizer(base)
        # Worst configured sequence length; repeated valid vocabulary token is
        # synthetic, labels are synthetic. No dev/test selection takes place.
        width = c["native_length"] if cond == "N" else c["aspect_length"] + c["prefix_tokens"] + 4
        ids = torch.full((n, width), tok.unk_token_id, dtype=torch.long, device=device)
        ids[:, 0] = tok.bos_token_id; ids[:, -1] = tok.eos_token_id
        batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids))
        if cond != "N": batch["features"] = torch.as_tensor(feats, device=device)
        model.train(); opt = optimizer_for(model, c["training"])
        if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(**batch), torch.arange(n, device=device) % 3)
            loss.backward()
            if cond != "N" and not any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.projector.parameters()):
                raise ValueError("No projector gradient through RoBERTa")
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["training"]["gradient_clip_norm"], error_if_nonfinite=True)
            opt.step()
        frozen_ok = before == tensor_state_hash(model.roberta.state_dict())
        if c["roberta_mode"] == "frozen" and not frozen_ok: raise ValueError("Frozen backbone changed")
        model.eval()
        with torch.no_grad(): expected = model(**batch).cpu()
        with TemporaryDirectory(dir=ROOT / "tmp") as td:
            path = Path(td) / "engineering.safetensors"
            save_file(model.trainable_state(), path)
            model.load_trainable(state)
            model.load_trainable(load_file(path))
        with torch.no_grad(): actual = model(**batch).cpu()
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        results.append(dict(condition=cond, initial_sha256=init_hash, frozen_unchanged=frozen_ok,
                            checkpoint_reload_exact=True, loss=float(loss.detach()),
                            micro_batch=n, sequence_length=width, seconds=time.perf_counter() - started,
                            peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None))
        del model, opt, state, batch, loss
        if device.type == "cuda": torch.cuda.empty_cache()
    save_json(target, dict(status="passed", identity=identity(c, assets, device), checks=results,
                           note="Engineering only; synthetic labels; no formal training, no test data"))
    print(f"Resource check passed: {target}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["check", "resource-check", "cache", "train", "predict", "summary"])
    p.add_argument("--config", default="configs/clip_roberta.json")
    p.add_argument("--dataset", choices=["twitter2015", "twitter2017"])
    p.add_argument("--condition", choices=["T", "V", "N"])
    p.add_argument("--split", choices=["train", "dev", "test"])
    p.add_argument("--seed", type=int, choices=[42, 13, 87])
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--output")
    a = p.parse_args(); c, base = protocol(a.config)
    torch.set_num_threads(c["training"]["cpu_threads"])
    seed_everything(42); device = resolve_device(a.device)
    assets = asset_identity(c, base)
    if a.command == "check":
        from transformers import CLIPTokenizerFast
        tok = CLIPTokenizerFast.from_pretrained(ROOT / c["tokenizer_path"], local_files_only=True)
        if len(tok) != 49408 or tok.eos_token_id != 49407:
            raise ValueError("CLIP tokenizer vocabulary mismatch")
        result = {}; rt = roberta_tokenizer(base)
        for ds in c["datasets"]:
            parts = {s: load_rows(base, ds, s) for s in ("train", "dev")}
            check_disjoint(parts); result[ds] = {}
            for s, rows in parts.items():
                labels_for(base, ds, s, [r["id"] for r in rows])
                aspects = rt([r["target"] for r in rows], add_special_tokens=False)["input_ids"]
                if any(not a or len(a) > c["aspect_length"] for a in aspects):
                    raise ValueError("Aspect exceeds configured budget")
                texts = tok([r["text"] for r in rows], truncation=False)["input_ids"]
                result[ds][s] = dict(n=len(rows), clip_truncated=sum(len(x)>c["clip_length"] for x in texts),
                                     max_clip_tokens=max(map(len,texts)), max_aspect_tokens=max(map(len,aspects)))
        print(dict(status="passed", train_dev_counts=result, test_access=False, assets=len(assets)))
    elif a.command == "resource-check":
        (ROOT / "tmp").mkdir(exist_ok=True)
        resource_check(c, base, device, assets)
    elif a.command == "cache":
        if a.dataset is None or a.split is None or a.condition not in ("T", "V"): p.error("cache needs dataset/split/T|V")
        if a.split == "test": require_all_trained(c, base, device, assets)
        ensure_cache(c, base, a.dataset, a.split, a.condition, device, assets)
    elif a.command in ("train", "predict"):
        if a.dataset is None or a.condition is None or a.seed is None: p.error("dataset/condition/seed required")
        (train if a.command == "train" else predict)(c, base, a.dataset, a.condition, a.seed, device, assets)
    else:
        if a.split not in ("dev", "test") or a.output is None: p.error("summary needs --split dev|test and --output NEW_FILE")
        path = Path(a.output)
        if path.exists(): raise FileExistsError(path)
        records = []
        for ds in c["datasets"]:
            values = {}
            for cond in c["conditions"]:
                values[cond] = []
                for seed in c["seeds"]:
                    folder, _ = verified_training(c, base, ds, cond, seed, device, assets)
                    where = folder / ("test" if a.split == "test" else "selected_dev")
                    if a.split == "test": verify_files(where, load_json(where / "run.json"))
                    m = load_json(where / "metrics.json")["metrics"]
                    values[cond].append(m)
                records.append(dict(dataset=ds, condition=cond, seeds=c["seeds"],
                    per_seed=values[cond], summary={k: dict(mean=float(np.mean([m[k] for m in values[cond]])),
                    sample_sd=float(np.std([m[k] for m in values[cond]], ddof=1))) for k in ("accuracy", "macro_f1")}))
            records.append(dict(dataset=ds, condition="V-minus-T", paired_seed_differences={
                k: [v[k]-t[k] for t, v in zip(values["T"], values["V"])] for k in ("accuracy", "macro_f1")}))
        save_json(path, dict(split=a.split, records=records))


if __name__ == "__main__":
    main()
