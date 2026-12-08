"""Immutable v1 fit loop adapted only to the v2 three-scope optimizer.
See clip_roberta.py for original; keeping v1 unchanged is intentional.
"""
import math
import time
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from .common import append_jsonl, save_json, write_jsonl
from .clip_roberta import evaluate, scored, predictions
from .clip_roberta_matrix_model import optimizer_for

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

