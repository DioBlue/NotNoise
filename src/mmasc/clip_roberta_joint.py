"""Manual J v3 stages. check/plan never instantiate model weights or run training."""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .common import (ROOT, LABELS, config, digest, environment, file_hash, finish_run,
                     load_json, resolve_device, save_json, seed_everything, start_run, write_jsonl)
from .clip_roberta import evaluate, scored, predictions, all_files, SELECTION
from .clip_roberta_data import asset_identity, check_disjoint, labels_for, load_rows, verify_files
from .clip_roberta_model import tensor_state_hash
from .clip_roberta_joint_model import BLOCKS, build_model, optimizer_for, parameter_counts, scope_modules
from .clip_roberta_joint_data import OnlineBank, collator
from .clip_roberta_matrix_fit import fit
from .training_run import checked_output, output_lock


def protected_output(path, protected):
    resolved = checked_output(path, protected)
    for item in protected:
        if resolved.is_relative_to(Path(item).resolve()):
            raise ValueError(f"Output is inside protected input/old version: {item}")
    return resolved


def protocol(path):
    c = config(path); base = config(c["base_config"])
    if c["experiment"] != "clip_roberta_joint_v3" or c["blocks"] != list(BLOCKS):
        raise ValueError("Expected full registered J v3 matrix")
    if c["conditions"] != ["J"] or c["datasets"] != ["twitter2015", "twitter2017"] or c["seeds"] != [42, 13, 87]:
        raise ValueError("Keep all modalities/datasets/paired seeds")
    if base["view"] != "group_clean" or c["clip_length"] != 77:
        raise ValueError("Expected group_clean/native CLIP context")
    for k in ("aspect_length", "prefix_tokens", "projector_hidden"):
        if type(c[k]) is not int or c[k] < 1: raise ValueError(k)
    if c["aspect_length"] + 2*c["prefix_tokens"] + 6 > 512 or not 0 <= c["dropout"] < 1:
        raise ValueError("Bad template/dropout")
    if c["input_order"] != ["aspect", "T", "V"] or c["separator"] != "double_eos":
        raise ValueError("Registered order/separators changed")
    if c["prefix_tokens"] != 8 or c["projector_hidden"] != 512:
        raise ValueError("Keep v2 per-modality projector budget")
    t = c["training"]
    for k in ("epochs", "batch_size", "micro_batch_size", "cpu_threads"):
        if type(t[k]) is not int or t[k] < 1: raise ValueError(k)
    if t["micro_batch_size"] > t["batch_size"]: raise ValueError("Microbatch exceeds batch")
    for k in ("clip_lr", "roberta_lr", "projector_lr", "gradient_clip_norm"):
        if not math.isfinite(t[k]) or t[k] <= 0: raise ValueError(k)
    if not 0 <= t["warmup_ratio"] < 1 or not math.isfinite(t["weight_decay"]) or t["weight_decay"] < 0:
        raise ValueError("Invalid optimizer settings")
    protected = [ROOT / x for x in ("models", "data", "src", "datasets", "runs/clip_roberta_v1",
                                    "runs/clip_roberta_finetune_v1", "runs/clip_roberta_matrix_v2",
                                    "reports/clip_roberta_matrix_checks_v2", "reports/clip_roberta_checks_v1", "cache")]
    for k in ("runs_root", "check_root"):
        protected_output(ROOT / c[k], protected)
        if not Path(c[k]).name.startswith("clip_roberta_joint"):
            raise ValueError("Use a separate clip_roberta_joint* version directory")
    r, h = [(ROOT / c[k]).resolve() for k in ("runs_root", "check_root")]
    if r == h or r in h.parents or h in r.parents: raise ValueError("Run/check roots must be separate")
    return c, base


def cells(c):
    return [(b, ds, co, s) for b in c["blocks"] for ds in c["datasets"]
            for co in c["conditions"] for s in c["seeds"]]


def code_identity():
    names = ["common.py", "evaluate.py", "training_run.py", "clip_roberta.py", "clip_roberta_data.py",
             "clip_roberta_model.py", "clip_roberta_matrix.py", "clip_roberta_matrix_data.py",
             "clip_roberta_matrix_model.py", "clip_roberta_matrix_fit.py",
             "clip_roberta_joint.py", "clip_roberta_joint_data.py", "clip_roberta_joint_model.py"]
    return {n: file_hash(ROOT / "src/mmasc" / n) for n in names}


def identity(c, base, assets, device):
    return dict(config=c, base_config=base, assets=assets, code=code_identity(), environment=environment(),
                device=str(device), cuda_runtime=torch.version.cuda,
                gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                precision="float32", selection=SELECTION, class_order=list(LABELS), encoding="online")


def run_path(c, block, dataset, condition, seed):
    return ROOT / c["runs_root"] / block / dataset / condition / f"s{seed}"


def receipt_path(c, base, block, condition, assets, device):
    key = digest(identity(c, base, assets, device))[:20]
    return ROOT / c["check_root"] / f"{block}_{condition}_{device}_{key}.json"


def require_receipt(c, base, block, condition, assets, device):
    r = load_json(receipt_path(c, base, block, condition, assets, device))
    if r.get("status") != "passed" or r["identity"] != identity(c, base, assets, device) or (r["block"], r["condition"]) != (block, condition):
        raise ValueError("Exact J v3 resource-check receipt required")


def state_hashes(model):
    return {s: tensor_state_hash(module.state_dict()) for s, module in scope_modules(model).items()}


def assert_scopes(model, before, after):
    cu, ru = BLOCKS[model.block]
    for name, updating in (("clip.text", cu), ("clip.vision", cu), ("roberta", ru)):
        if not updating and before[name] != after[name]:
            raise ValueError(f"Frozen {name} changed")


def trace_inputs(out, bank, collate, batch_size):
    records = []
    for start in range(0, len(bank), batch_size):
        _, rows = collate.batch(bank, np.arange(start, min(start + batch_size, len(bank))), "cpu", trace=True)
        records.extend(rows)
    write_jsonl(out, records)


def train(c, base, block, dataset, condition, seed, device, assets):
    require_receipt(c, base, block, condition, assets, device)
    tb, db = [OnlineBank(base, dataset, s, condition) for s in ("train", "dev")]
    check_disjoint(dict(train=tb.rows, dev=db.rows))
    y, ys = labels_for(base, dataset, "train", tb.ids)
    dy, dys = labels_for(base, dataset, "dev", db.ids)
    if set(y) != {0, 1, 2}: raise ValueError("Missing training class")
    planned = dict(**identity(c, base, assets, device), block=block, dataset=dataset, condition=condition,
                   seed=seed, sources={**tb.sources, **db.sources, **ys, **dys})
    folder = run_path(c, block, dataset, condition, seed)
    with output_lock(folder):
        if folder.exists():
            _, meta = verified_training(c, base, block, dataset, condition, seed, device, assets)
            if meta["identity"] != planned: raise ValueError("Training contract changed")
            print(f"Verified complete training: {folder}"); return
        meta = start_run(folder, dict(identity=planned, train_ids=tb.ids, dev_ids=db.ids))
        try:
            seed_everything(seed)
            model = build_model(c, base, condition, block).to(device)
            before = state_hashes(model)
            downstream = {k: v for k, v in before.items() if not k.startswith("clip.")}
            for b, ds, co, s in cells(c):
                if ds != dataset or s != seed: continue
                p = run_path(c, b, ds, co, s) / "initialization.json"
                if p.exists() and load_json(p)["downstream"] != downstream:
                    raise ValueError("Paired downstream initialization differs")
            save_json(folder / "initialization.json", dict(downstream=downstream, states=before,
                                                          parameters=parameter_counts(model)))
            collate = collator(c, base, condition)
            for name, bank in (("train", tb), ("dev", db)):
                trace_inputs(folder / f"inputs_{name}.jsonl", bank, collate, c["training"]["micro_batch_size"])
            result = fit(model, tb, db, y, dy, collate, c, seed, device, folder)
            after = state_hashes(model); assert_scopes(model, before, after)
            finish_run(folder, meta, files=all_files(folder), states_before=before, states_selected=after,
                       checkpoint_scope="all trainable parameters incl both CLIP towers when U; frozen assets required", **result)
        except BaseException as exc:
            save_json(folder / "failure.json", dict(error=repr(exc))); raise


def verified_training(c, base, block, dataset, condition, seed, device, assets):
    folder = run_path(c, block, dataset, condition, seed)
    m = load_json(folder / "run.json"); verify_files(folder, m)
    expected = dict(**identity(c, base, assets, device), block=block, dataset=dataset, condition=condition,
                    seed=seed, sources=m["identity"]["sources"])
    nsteps = math.ceil(len(m["train_ids"]) / c["training"]["batch_size"]) * c["training"]["epochs"]
    if m["identity"] != expected or m["completed_epochs"] != c["training"]["epochs"] or m["completed_steps"] != nsteps:
        raise ValueError("Training identity/completion mismatch")
    for name, sha in m["identity"]["sources"].items():
        if file_hash(name) != sha: raise ValueError(f"Training source changed: {name}")
    return folder, m


def require_all_trained(c, base, device, assets):
    for block, ds, cond, seed in cells(c):
        verified_training(c, base, block, ds, cond, seed, device, assets)


def predict(c, base, block, dataset, condition, seed, device, assets):
    require_all_trained(c, base, device, assets)
    checkpoint, cm = verified_training(c, base, block, dataset, condition, seed, device, assets)
    bank = OnlineBank(base, dataset, "test", condition)
    check_disjoint({s: load_rows(base, dataset, s) for s in ("train", "dev", "test")})
    folder = checkpoint / "test"
    planned = dict(identity=identity(c, base, assets, device), block=block, dataset=dataset, condition=condition,
                   seed=seed, sources=bank.sources, checkpoint_sha256=file_hash(checkpoint / "model.safetensors"), ids=bank.ids)
    with output_lock(folder):
        if folder.exists():
            m = load_json(folder / "run.json"); verify_files(folder, m)
            if any(m[k] != v for k, v in planned.items()): raise ValueError("Test contract changed")
            for path, sha in m["label_sources"].items():
                if file_hash(path) != sha: raise ValueError("Test labels changed")
            print(f"Verified existing test: {folder}"); return
        meta = start_run(folder, planned)
        try:
            seed_everything(seed); model = build_model(c, base, condition, block).to(device)
            model.load_trainable(load_file(checkpoint / "model.safetensors"))
            collate = collator(c, base, condition)
            trace_inputs(folder / "inputs.jsonl", bank, collate, c["training"]["micro_batch_size"])
            arrays = evaluate(model, bank, collate, device, c["training"]["micro_batch_size"])
            write_jsonl(folder / "predictions.jsonl", predictions(bank, arrays, cm["best_epoch"]))
            y, sources = labels_for(base, dataset, "test", bank.ids)  # only after predictions are saved
            save_json(folder / "metrics.json", scored(arrays, y))
            finish_run(folder, meta, files=all_files(folder), label_sources=sources)
        except BaseException as exc:
            save_json(folder / "failure.json", dict(error=repr(exc))); raise


def resource_check(c, base, block, condition, device, assets):
    """Explicit opt-in engineering updates; do not call while training is deferred."""
    path = receipt_path(c, base, block, condition, assets, device)
    with output_lock(path):
        if path.exists():
            require_receipt(c, base, block, condition, assets, device); print(f"Verified {path}"); return
        seed_everything(42)
        bank = OnlineBank(base, c["datasets"][0], "train", condition)
        n = c["training"]["micro_batch_size"]
        if n > len(bank): raise ValueError("Resource batch exceeds training data")
        batch = collator(c, base, condition)(bank, np.arange(n), device)
        width = c["aspect_length"] + 2*c["prefix_tokens"] + 6
        # Maximum configured reader length, synthetic query and labels.
        ids = torch.full((n, width), 3, dtype=torch.long, device=device)
        ids[:, 0] = 0; ids[:, -1] = 2
        a, k = c["aspect_length"], c["prefix_tokens"]
        ids[:, a+1:a+3] = 2; ids[:, a+k+3:a+k+5] = 2
        batch.update(input_ids=ids, attention_mask=torch.ones_like(ids))
        model = build_model(c, base, condition, block).to(device)
        before = state_hashes(model); counts = parameter_counts(model)
        opt = optimizer_for(model, c["training"]); model.train()
        if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter(); grads = {}
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(**batch), torch.arange(n, device=device) % 3)
            if not torch.isfinite(loss): raise FloatingPointError("Resource loss")
            loss.backward()
            for name in counts:
                module = scope_modules(model)[name]
                grads[name] = any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in module.parameters())
                if grads[name] != bool(counts[name]["trainable"]): raise ValueError(f"Gradient scope: {name}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["training"]["gradient_clip_norm"], error_if_nonfinite=True)
            opt.step()
        after = state_hashes(model); assert_scopes(model, before, after)
        for name in counts:
            if counts[name]["trainable"] and before[name] == after[name]: raise ValueError(f"No update: {name}")
        model.eval()
        with torch.no_grad(): expected = model(**batch).cpu()
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            p = Path(td) / "model.safetensors"; save_file(model.trainable_state(), p)
            del opt, model
            if device.type == "cuda": torch.cuda.empty_cache()
            seed_everything(42); restored = build_model(c, base, condition, block).to(device).eval()
            restored.load_trainable(load_file(p))
            with torch.no_grad(): torch.testing.assert_close(restored(**batch).cpu(), expected, rtol=0, atol=0)
        save_json(path, dict(status="passed", identity=identity(c, base, assets, device), block=block,
                  condition=condition, parameters=counts, gradients=grads, before=before, after=after,
                  seconds=time.perf_counter()-started,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                  note="Two engineering updates; synthetic labels/query; train inputs only; not production weights"))
        print(f"Resource check passed: {path}")


def summary(c, base, device, assets, split, output):
    path = protected_output(Path(output), [ROOT / c["runs_root"], ROOT / c["check_root"], ROOT / "runs", ROOT / "src", ROOT / "configs", ROOT / "models", ROOT / "data", ROOT / "cache"])
    if path.exists(): raise FileExistsError(path)
    require_all_trained(c, base, device, assets)
    rows = []
    for b in c["blocks"]:
        for ds in c["datasets"]:
            scores = {}
            for co in c["conditions"]:
                scores[co] = []
                for s in c["seeds"]:
                    folder, cm = verified_training(c, base, b, ds, co, s, device, assets)
                    where = folder / ("test" if split == "test" else "selected_dev")
                    if split == "test":
                        tm = load_json(where / "run.json"); verify_files(where, tm)
                        if (tm["identity"] != identity(c, base, assets, device)
                                or (tm["block"], tm["dataset"], tm["condition"], tm["seed"]) != (b, ds, co, s)):
                            raise ValueError("Test run identity mismatch")
                        if tm["checkpoint_sha256"] != file_hash(folder / "model.safetensors"):
                            raise ValueError("Test checkpoint mismatch")
                        for p, sha in {**tm["sources"], **tm["label_sources"]}.items():
                            if file_hash(p) != sha: raise ValueError(f"Test source changed: {p}")
                    scores[co].append(load_json(where / "metrics.json")["metrics"])
                rows.append(dict(block=b, dataset=ds, condition=co, seeds=c["seeds"], per_seed=scores[co],
                    summary={k: dict(mean=float(np.mean([m[k] for m in scores[co]])),
                        sample_sd=float(np.std([m[k] for m in scores[co]], ddof=1))) for k in ("accuracy", "macro_f1")}))
    save_json(path, dict(kind="supervised_joint_matrix_only", split=split, records=rows,
                         zero_shot_reference="separate reports; never aggregate with supervised seeds"))


def preflight(c, base):
    # Tokenizers/config/media only, no pretrained model construction or inference.
    co = collator(c, base, "J"); result = {}
    for ds in c["datasets"]:
        parts = {s: load_rows(base, ds, s) for s in ("train", "dev")}; check_disjoint(parts)
        result[ds] = {}
        for split, rows in parts.items():
            labels_for(base, ds, split, [r["id"] for r in rows])
            a = co.template.tokenizer([r["target"] for r in rows], add_special_tokens=False)["input_ids"]
            if any(not x or len(x) > c["aspect_length"] for x in a): raise ValueError("Aspect budget")
            tt = co.clip_tokenizer([r["text"] for r in rows], truncation=False)["input_ids"]
            for r in rows:
                if file_hash(ROOT / r["image_path"]) != r["image_sha256"]: raise ValueError("Image changed")
            result[ds][split] = dict(n=len(rows), max_aspect_tokens=max(map(len,a)),
                max_clip_tokens=max(map(len,tt)), clip_truncated=sum(len(x)>c["clip_length"] for x in tt))
    return dict(status="passed", model_execution=False, test_access=False, train_dev=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["plan", "check", "resource-check", "train", "predict", "summary"])
    p.add_argument("--config", default="configs/clip_roberta_joint_v3.json")
    p.add_argument("--block", choices=list(BLOCKS)); p.add_argument("--condition", choices=["J"], default="J")
    p.add_argument("--dataset", choices=["twitter2015", "twitter2017"])
    p.add_argument("--seed", type=int, choices=[42,13,87]); p.add_argument("--device", default="cuda", choices=["cuda","cpu"])
    p.add_argument("--split", choices=["dev","test"]); p.add_argument("--output")
    a = p.parse_args(); c, base = protocol(a.config)
    if a.command == "plan":
        print(dict(training_runs=len(cells(c)), resource_checks=4, cells=cells(c), training_started=False)); return
    if a.command in ("resource-check","train","predict") and (a.block is None or a.condition is None):
        p.error("--block and --condition required")
    if a.command in ("train","predict") and (a.dataset is None or a.seed is None): p.error("--dataset and --seed required")
    if a.command == "summary" and (a.split is None or a.output is None): p.error("--split and --output NEW_FILE required")
    torch.set_num_threads(c["training"]["cpu_threads"])
    if a.command == "check":
        result = preflight(c, base); result["asset_files"] = len(asset_identity(c, base)); print(result)
        if a.output:
            out = protected_output(a.output, [ROOT / "runs", ROOT / "src", ROOT / "configs", ROOT / "models", ROOT / "data", ROOT / "cache", ROOT / c["check_root"]])
            if out.exists(): raise FileExistsError(out)
            save_json(out, result)
        return
    device = resolve_device(a.device); assets = asset_identity(c, base)
    if a.command == "resource-check": resource_check(c, base, a.block, a.condition, device, assets)
    elif a.command == "summary": summary(c, base, device, assets, a.split, a.output)
    else: (train if a.command == "train" else predict)(c, base, a.block, a.dataset, a.condition, a.seed, device, assets)


if __name__ == "__main__":
    main()
