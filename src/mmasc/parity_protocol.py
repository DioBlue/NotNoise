"""A0/A1 frozen protocol, immutable artifacts, and explicit stage gates."""
from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path

from .common import (ROOT, config, digest, environment, file_hash, finish_run,
                     load_json, read_jsonl, save_json, start_run)
from .training_run import output_lock

CONDITIONS = tuple(f'V-{c}-{r}' for c in ('C0', 'C1') for r in ('Rcls', 'Rmean', 'Rconst', 'Rq')) + ('T-Rmean', 'T-Rconst', 'T-Rq', 'Q')
TRAINING = dict(hidden_size=128, dropout=.1, epochs=15, batch_size=64,
                learning_rate=.001, weight_decay=.01, gradient_clip_norm=1.,
                log_every_steps=20, cpu_threads=4)
CODE = ('parity_protocol.py', 'parity_inputs.py', 'parity_cache.py', 'parity_model.py',
        'parity_train.py', 'parity_summary.py', 'parity_audit.py', 'parity_checks.py',
        'parity.py', 'common.py', 'features.py', 'joint_features.py', 'probe.py',
        'evaluate.py', 'run_logging.py', 'training_run.py', 'anchors.py', 'observe.py', 'prepare.py')
SELECTION = 'full dev macro_f1 maximum; ties NLL minimum; then earliest epoch'


def code_identity():
    return {n: file_hash(Path(__file__).parent / n) for n in CODE}


def protocol(path='configs/masc_a1.json'):
    c = config(path)
    if (c.get('experiment') != 'masc_a1_v1' or c.get('conditions') != list(CONDITIONS)
            or c.get('seeds') != [42, 13, 87] or c.get('training') != TRAINING
            or c.get('datasets') != ['twitter2015', 'twitter2017']
            or c.get('precision') != 'float32' or c.get('extraction_batch_size') != 32):
        raise ValueError('A1 v1 protocol changed; matched protocol must be revised before test')
    base = config(c['base_config'])
    if base['view'] != 'group_clean' or base['max_text_length'] != 128 or base['datasets'] != c['datasets']:
        raise ValueError('A1 requires unchanged group_clean and text budget')
    for k in ('feature_root', 'runs_root', 'audit_root', 'resource_receipt'):
        p = (ROOT / c[k]).resolve()
        if not p.is_relative_to(ROOT.resolve()) or p == ROOT.resolve():
            raise ValueError('A1 output must remain inside this project')
    return c, base


def hashes(paths):
    return {str(Path(p).resolve()): file_hash(p) for p in paths}


def verify_sources(sources):
    for p, sha in sources.items():
        if file_hash(p) != sha:
            raise ValueError(f'Source changed: {p}')


def files(folder):
    return {p.relative_to(folder).as_posix(): file_hash(p) for p in sorted(folder.rglob('*'))
            if p.is_file() and p.name != 'run.json' and 'source' not in p.relative_to(folder).parts}


def completed(folder, kind=None, current_code=True, sources=False, deep=True):
    folder = Path(folder)
    m = load_json(folder / 'run.json')
    if m.get('status') != 'complete' or (kind and m.get('kind') != kind):
        raise ValueError(f'Incomplete/wrong A1 artifact: {folder}')
    identity = m.get('identity', {})
    if m.get('signature') != digest(identity):
        raise ValueError(f'Artifact identity changed: {folder}')
    if current_code and identity.get('code') != code_identity():
        raise ValueError('A1 code changed; use original code or a new output root for every matched condition')
    for name, sha in m['files_sha256'].items():
        if not deep and name not in ('model.safetensors', 'initial.safetensors', 'history.jsonl'):
            continue
        if file_hash(folder / name) != sha:
            raise ValueError(f'Artifact bytes changed: {folder / name}')
    for name, sha in m['source_hashes'].items():
        if file_hash(folder / 'source' / name) != sha:
            raise ValueError('Artifact code snapshot changed')
    if sources:
        verify_sources(identity['sources'])
    return m


@contextmanager
def artifact(folder, metadata, sources):
    """Write once. Never replace failed, incomplete, or different scientific runs."""
    folder = Path(folder).resolve()
    if not folder.is_relative_to(ROOT.resolve()):
        raise ValueError('Output outside project')
    for p in (folder, *folder.parents):
        if p.is_symlink() or (p.exists() and getattr(p.lstat(), 'st_file_attributes', 0) & 0x400):
            raise ValueError('Output traverses a symlink/junction')
        if p == ROOT.resolve():
            break
    for p in sources:
        if Path(p).resolve().is_relative_to(folder):
            raise ValueError('Output contains a source')
    identity = dict(**metadata, sources=sources, code=code_identity(), environment=environment())
    with output_lock(folder):
        if folder.exists():
            old = completed(folder, sources=True)
            if old['identity'] != identity:
                raise ValueError('Existing artifact differs; preserve it and use a new root')
            print(f'Reusing verified {folder}; no model computation', flush=True)
            yield None
            return
        verify_sources(sources)
        m = start_run(folder, dict(kind=metadata['kind'], identity=identity, signature=digest(identity)))
        try:
            result = {}
            yield result
            verify_sources(sources)
            finish_run(folder, m, **result, files_sha256=files(folder))
        except BaseException as exc:
            save_json(folder / 'run.json', dict(m, status='failed', error_type=type(exc).__name__,
                error=str(exc), partial_outputs_preserved=True))
            raise


def run_path(c, dataset, condition, seed, split='train'):
    return ROOT / c['runs_root'] / dataset / condition / f's{seed}' / split


def require_all_trained(c):
    """A direct predict/cache-test call cannot bypass the 72-run test gate."""
    result = {}
    for ds in c['datasets']:
        for condition in CONDITIONS:
            for seed in c['seeds']:
                p = run_path(c, ds, condition, seed)
                m = completed(p, 'a1_training', deep=False)
                expected = dict(config=c, dataset=ds, condition=condition, seed=seed)
                if any(m['identity'].get(k) != v for k, v in expected.items()):
                    raise ValueError('Completed run belongs to a different grid')
                validate_training(m,p)
                result.update(hashes([p / 'run.json']))
    return result


def validate_training(m,folder):
    history=read_jsonl(Path(folder)/'history.jsonl')
    n=len(m['identity']['train_ids'])
    steps=15*math.ceil(n/64)
    if (m.get('completed_epochs')!=15 or m.get('completed_steps')!=steps
            or m.get('expected_steps')!=steps or [r['epoch'] for r in history]!=list(range(1,16))
            or history[-1]['global_step']!=steps):
        raise ValueError('Incomplete A1 15-epoch/actual-batch64 budget')
    chosen=max(history,key=lambda r:(r['dev']['macro_f1'],-r['dev_loss'],-r['epoch']))['epoch']
    if m.get('best_epoch')!=chosen:
        raise ValueError('Checkpoint selection differs from full dev history')
