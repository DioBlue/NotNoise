"""Fixed FT-v1 contract, protected output paths, and content-bound provenance."""
from __future__ import annotations

import math
import shutil
from contextlib import contextmanager
from pathlib import Path

from .common import ROOT, config, digest, environment, file_hash, load_json, start_run
from .anchors import check_hashes
from .training_run import checked_output, output_lock

CONDITIONS = ('T', 'V', 'J', 'C-A50', 'C-A10', 'F-full')
OLD = {'T': 'text', 'V': 'image', 'J': 'joint'}
IMPLEMENTATION = ('ft_protocol.py', 'ft_data.py', 'ft_model.py', 'finetune.py',
                  'ft_checks.py', 'ft_summary.py', 'anchor_models.py', 'anchors.py',
                  'features.py', 'probe.py', 'joint_features.py', 'common.py',
                  'evaluate.py', 'run_logging.py', 'training_run.py')
PROTECTED = ('runs/round1', 'runs/joint_baseline_v1', 'runs/mechanism_anchors_v1',
             'cache/features/round1', 'cache/features/joint_baseline_v1',
             'models', 'datasets', 'data', 'src', 'configs', '.venv', 'literature')


def protocol(path='configs/encoder_ft.json'):
    c = config(path)
    if set(c) != {'experiment','baseline_config','anchor_config','runs_root','feature_root','resource_receipt',
                  'seeds','q_policy','precision','gradient_checkpointing','training'}:
        raise ValueError('Unknown/missing FT-v1 configuration fields')
    if c['experiment'] != 'encoder_ft_v1' or c['seeds'] != [42, 13, 87]:
        raise ValueError('Expected registered encoder_ft_v1 and all three seeds')
    if c['q_policy'] != 'frozen_independent_cached' or c['precision'] != 'float32':
        raise ValueError('This implementation requires frozen q0 and FP32')
    if c['gradient_checkpointing'] is not True:
        raise ValueError('FT-v1 resource protocol requires RNG-preserving checkpointing')
    t = c['training']
    if type(t['batch_size']) is not int or t['batch_size'] not in (64, 32, 16):
        raise ValueError('Choose a common real batch of 64, 32 or 16')
    if t['micro_batch_size'] != t['batch_size'] or t['gradient_accumulation_steps'] != 1:
        raise ValueError('Real batch must equal micro/update batch; no accumulation for CMD/Diff')
    expected = dict(epochs=15, text_lr=2e-5, vision_lr=1e-5, head_lr=1e-3,
                    weight_decay=.01, gradient_clip_norm=1., log_every_steps=20, cpu_threads=4)
    if set(t) != set(expected) | {'batch_size','micro_batch_size','gradient_accumulation_steps'}:
        raise ValueError('Unknown training fields; no implicit scheduler/precision/budget overrides')
    if any(t.get(k) != v for k, v in expected.items()):
        raise ValueError('Changed FT-v1 training budget/optimizer; define a reviewed protocol first')
    base = config(c['baseline_config'])
    anchor = config(c['anchor_config'])
    if base['experiment'] != 'joint_baseline_v1' or anchor['experiment'] != 'mechanism_anchors_v1':
        raise ValueError('Incorrect frozen references')
    c = dict(c, ecml=anchor['ecml'], misa=anchor['misa'], hidden_size=anchor['training']['hidden_size'])
    if c['hidden_size'] != 128 or c['ecml']['dropout'] != .1:
        raise ValueError('Keep existing head sizes/dropout')
    if any(base['probe'][k] != v for k,v in dict(hidden_size=128,activation='relu',dropout=.1,epochs=15,
                  batch_size=64,learning_rate=.001,weight_decay=.01,early_stopping=False).items()):
        raise ValueError('Original F0 baseline protocol changed')
    if c['ecml']['annealing'] != {'C-A50': 50, 'C-A10': 10} or c['ecml']['conflict_weight'] != 1:
        raise ValueError('Full ECML objectives required')
    if any(c['misa'][k] != v for k,v in dict(cmd_weight=1.,diff_weight=.3,recon_weight=1.,cmd_moments=5).items()):
        raise ValueError('Full MISA objectives required')
    if any(c['misa'][k] != v for k,v in dict(head_dropout=.5,attention_dropout=.1,attention_heads=2,feedforward_dim=2048).items()):
        raise ValueError('Keep original MISA structure')
    for key, prefix in [('runs_root','runs/encoder_ft_v1'), ('feature_root','cache/features/encoder_ft_v1')]:
        p = (ROOT / c[key]).resolve()
        if not p.is_relative_to((ROOT / prefix).resolve()) or p == (ROOT / prefix).resolve():
            raise ValueError(f'{key} must be a separate child of {prefix}')
    return c, base


def methods(block):
    if block not in ('F0', 'S', 'H', 'U'):
        raise ValueError('Unknown FT block')
    return ('T', 'V', 'J', 'F-full') if block == 'H' else CONDITIONS


def canonical(block, condition):
    if condition not in methods(block):
        raise ValueError('Condition not in this block')
    return ('U', 'T') if (block, condition) == ('H', 'T') else (
        ('F0', 'V') if (block, condition) == ('H', 'V') else (block, condition))


def folder(c, ds, block, condition, seed):
    block, condition = canonical(block, condition)
    if block == 'F0' and c['training']['batch_size'] == 64:
        if condition in OLD:
            return ROOT / 'runs/joint_baseline_v1/probe' / ds / OLD[condition] / f's{seed}'
        return ROOT / 'runs/mechanism_anchors_v1' / ds / condition / f's{seed}'
    return ROOT / c['runs_root'] / block / ds / condition / f's{seed}'


def code_identity():
    return {name: file_hash(Path(__file__).parent / name) for name in IMPLEMENTATION}


def receipt_identity(c, base):
    from .common import model_identity
    import torch
    return dict(config=c, data_config=base, implementation=code_identity(), environment=environment(),
                models={name:model_identity(base,name) for name in ('text','vision')},
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)


def require_receipt(c, base):
    path = ROOT / c['resource_receipt']
    r = load_json(path)
    if r.get('status') != 'passed' or r.get('identity') != receipt_identity(c, base):
        raise ValueError('Missing/stale resource and encoding check; run resource-check for this config')
    return {str(path):file_hash(path)}


def budget(n, c):
    t = c['training']
    return dict(epochs=t['epochs'], steps_per_epoch=math.ceil(n/t['batch_size']),
                planned_steps=t['epochs']*math.ceil(n/t['batch_size']),
                planned_samples_seen=n*t['epochs'], real_batch=t['batch_size'],
                micro_batch=t['micro_batch_size'], accumulation=1, drop_last=False,
                dev_evaluations=t['epochs'], checkpoint_selections=1)


def safe_output(path, sources=()):
    out = checked_output(path, [ROOT/p for p in PROTECTED] + [Path(p) for p in sources])
    # checked_output protects ancestors; also prohibit writing *inside* old evidence.
    for name in PROTECTED:
        p = (ROOT/name).resolve()
        if out == p or out.is_relative_to(p):
            raise ValueError(f'Protected existing evidence/source directory: {out}')
    return out


@contextmanager
def run_context(path, metadata):
    out = safe_output(path, metadata.get('sources_sha256', {}))
    identity = dict(metadata, implementation=code_identity(), environment=environment())
    signature = digest(identity)
    with output_lock(out):
        replaced = None
        if out.exists():
            old = load_json(out/'run.json')
            if old.get('ft_identity') != identity or old.get('ft_signature') != signature:
                raise ValueError('Existing run differs; nothing overwritten. Use a reviewed new protocol/root.')
            check_hashes({str(out/'source'/k):v for k,v in identity['implementation'].items()})
            replaced = dict(status=old['status'], run_sha256=file_hash(out/'run.json'))
            safe_output(out, metadata.get('sources_sha256', {}))
            print(f'Identical FT operation verified; replacing only {out}', flush=True)
            shutil.rmtree(out)
        run = start_run(out, dict(metadata, ft_identity=identity, ft_signature=signature, replaced_run=replaced))
        try:
            yield out, run
        except BaseException as exc:
            from .common import save_json
            save_json(out/'run.json', dict(run,status='failed',error_type=type(exc).__name__,
                      error=str(exc),partial_logs_preserved=True))
            raise


def completed(path, current_code=True):
    path = Path(path)
    r = load_json(path/'run.json')
    if r.get('status') != 'complete' or r.get('ft_signature') != digest(r.get('ft_identity')):
        raise ValueError(f'Incomplete/modified FT operation: {path}')
    if current_code and r['ft_identity']['implementation'] != code_identity():
        raise ValueError('Implementation changed since operation; preserve protocol and inspect revision')
    check_hashes({str(path/k):v for k,v in r['files_sha256'].items()})
    check_hashes({str(path/'source'/k):v for k,v in r['ft_identity']['implementation'].items()})
    check_hashes(r['sources_sha256'])
    return r
