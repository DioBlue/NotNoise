"""Label-blind q0, text tokenization, exact C0 and geometric C1 transforms."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from .common import ROOT, digest, file_hash, indexed, model_identity, prepared, read_jsonl, visible
from .joint_features import verified
from .parity_protocol import hashes
from .probe import load_features


def manifests(base, dataset, split):
    p = prepared(base, dataset, split)
    rows = read_jsonl(p)
    ids = list(indexed(rows))
    if not ids or any('label' in r or r['split'] != split for r in rows):
        raise ValueError('Expected nonempty label-separated official-split inputs')
    return rows, ids, hashes([p])


def q_source(base, dataset, split):
    """Read q-only cache; cross-check every value against original V prefix."""
    rows, ids, sources = manifests(base, dataset, split)
    root = ROOT / base['independent_feature_root'] / dataset
    folder = root / 'target' / split
    q, qids, qm = load_features(folder)
    traces = indexed(read_jsonl(folder / 'records.jsonl'))
    if (qm['kind'] != 'frozen_features' or qm['dataset'] != dataset or qm['split'] != split
            or qm['condition'] != 'target' or qm['input_manifest_sha256'] != file_hash(prepared(base, dataset, split))
            or file_hash(folder / 'records.jsonl') != qm['records_sha256'] or set(qids) != set(ids)
            or q.shape != (len(ids), 768) or q.dtype != np.float32 or set(traces) != set(ids)):
        raise ValueError('q-only cache provenance mismatch')
    for k in ('models', 'max_text_length', 'view'):
        if qm['config'][k] != base[k]:
            raise ValueError('q-only cache protocol mismatch')
    for n in ('common.py', 'features.py'):
        if file_hash(folder / 'source' / n) != qm['source_hashes'][n]:
            raise ValueError('q-only source changed')
    signature = digest(dict(condition='target', models={'text': model_identity(base, 'text')},
        max_length=base['max_text_length'], pooling='non_special_masked_mean', exif_transpose=True,
        precision='float32', device=qm['device'], batch_size=qm['batch_size'], versions=qm['environment'],
        code=qm['source_hashes']['features.py'], common_code=qm['source_hashes']['common.py']))
    if signature != qm['encoder_signature']:
        raise ValueError('q encoder signature mismatch')
    pos = {id_: j for j, id_ in enumerate(qids)}
    q = q[[pos[i] for i in ids]]
    vx, vids, vm, vt = verified(base, root / 'image' / split, dataset, 'image', split)
    vp = {id_: j for j, id_ in enumerate(vids)}
    if not np.array_equal(q, vx[[vp[i] for i in ids], :768]):
        raise ValueError('q0 differs from original image-cache prefix')
    for row in rows:
        t = traces[row['id']]
        if (t.get('condition') != 'target' or t.get('status') != 'ok'
                or t['visible_input'] != visible(row, 'target')
                or t['visible_input_hash'] != digest(visible(row, 'target'))
                or t['input_token_ids'] != vt[row['id']]['input_token_ids']):
            raise ValueError('q trace mismatch')
    for view in ('target', 'image'):
        sources.update(hashes(root / view / split / n for n in ('run.json', 'features.npz', 'records.jsonl', 'source/features.py', 'source/common.py')))
    return q, rows, ids, traces, vt, sources


def geometry(size, coverage):
    w, h = map(int, size)
    if min(w, h) < 1 or coverage not in ('C0', 'C1'):
        raise ValueError('Invalid image size/coverage')
    if coverage == 'C0':
        rw, rh = (224, int(224*h/w)) if w <= h else (int(224*w/h), 224)
        ox, oy = -((rw-224)//2), -((rh-224)//2)
        valid = [0, 0, 224, 224]
    else:
        rw, rh = (224, max(1, int(224*h/w))) if w >= h else (max(1, int(224*w/h)), 224)
        ox, oy = (224-rw)//2, (224-rh)//2
        valid = [ox, oy, ox+rw, oy+rh]
    sx, sy = rw/w, rh/h
    def inverse(box):
        return [(box[0]-ox)/sx, (box[1]-oy)/sy, (box[2]-ox)/sx, (box[3]-oy)/sy]
    units = []
    for y in range(7):
        for x in range(7):
            box = [x*32, y*32, (x+1)*32, (y+1)*32]
            b = [max(box[0],valid[0]),max(box[1],valid[1]),min(box[2],valid[2]),min(box[3],valid[3])]
            area = max(0,b[2]-b[0])*max(0,b[3]-b[1])
            original = inverse(b) if area else None
            units.append(dict(unit_id=f'patch_{y*7+x:02d}', pixel_box=box, valid_fraction=area/1024,
                source_box=original, source_box_normalized=None if original is None else [original[0]/w,original[1]/h,original[2]/w,original[3]/h]))
    crop = inverse(valid)
    return dict(coverage=coverage, oriented_size=[w,h], resized_size=[rw,rh],
        original_to_canvas=[[sx,0,ox],[0,sy,oy],[0,0,1]],
        canvas_to_original=[[1/sx,0,-ox/sx],[0,1/sy,-oy/sy],[0,0,1]],
        valid_canvas_box=valid, retained_source_box=crop,
        retained_area_fraction=(crop[2]-crop[0])*(crop[3]-crop[1])/(w*h),
        valid_canvas_area_fraction=rw*rh/(224*224) if coverage=='C1' else 1.,
        units=units, coordinate_convention='EXIF-oriented pixel edges; row-major patches; not receptive-field attribution')


def image_input(payload, processor, coverage):
    """Only image allowlist accepted; no target/text/gold forwarded to CLIP."""
    if set(payload) != {'image_path', 'image_sha256'}:
        raise ValueError('Visual content must receive only path and media hash')
    path = ROOT / payload['image_path']
    if file_hash(path) != payload['image_sha256']:
        raise ValueError('Image bytes changed')
    with Image.open(path) as im:
        original_size, mode, orientation = list(im.size), im.mode, im.getexif().get(274, 1)
        image = ImageOps.exif_transpose(im).convert('RGB').copy()
    g = geometry(image.size, coverage)
    g.update(raw_size=original_size, raw_mode=mode, exif_orientation=orientation, rgb_conversion=True)
    if coverage == 'C0':
        tensor = processor(images=image, return_tensors='pt')['pixel_values'][0]
    else:
        import torch
        rw, rh = g['resized_size']; x, y, _, _ = g['valid_canvas_box']
        resized = np.asarray(image.resize((rw,rh), Image.Resampling.BICUBIC), dtype=np.float32)/255.
        mean = np.array(processor.image_mean, dtype=np.float32)
        std = np.array(processor.image_std, dtype=np.float32)
        pixels = np.broadcast_to(mean, (224,224,3)).copy()
        pixels[y:y+rh,x:x+rw] = resized
        tensor = torch.from_numpy(((pixels-mean)/std).transpose(2,0,1).copy())
    return tensor, g


def text_tokens(tokenizer, text, max_length=128):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Empty text')
    full = tokenizer(text, truncation=False)
    t = tokenizer(text, truncation=True, max_length=max_length,
        return_special_tokens_mask=True, return_offsets_mapping=True)
    keep = [i for i,(a,s) in enumerate(zip(t['attention_mask'],t['special_tokens_mask'])) if a and not s]
    if not keep:
        raise ValueError('No non-special text tokens')
    trace = dict(input_token_ids=t['input_ids'], special_tokens_mask=t['special_tokens_mask'],
        unit_token_indices=keep, unit_offsets=[list(t['offset_mapping'][i]) for i in keep],
        original_tokens=len(full['input_ids']), retained_tokens=len(t['input_ids']),
        truncated=len(full['input_ids'])>len(t['input_ids']), target_prepended=False)
    return {k:t[k] for k in ('input_ids','attention_mask')}, trace
