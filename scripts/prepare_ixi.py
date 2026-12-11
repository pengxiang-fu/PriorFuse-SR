"""Cache complete local T2 cohort; never use a slice-level subject split."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nibabel as nib
import numpy as np
from cpnet.io import sha256, atomic_json


def prepare(item):
    path, cache, split, fingerprint = item
    image = nib.load(path)
    a = image.get_fdata(dtype=np.float32)
    if a.ndim != 3 or not np.isfinite(a).all():
        raise ValueError(f'Invalid volume: {path}')
    lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        raise ValueError(f'Constant volume: {path}')
    # Native grid, all axial-index slices; no hidden resampling or skull stripping.
    a = np.ascontiguousarray(((a - lo) / (hi - lo)).transpose(2, 1, 0))
    ranges = np.ptp(a, axis=(1, 2))
    valid = np.flatnonzero(ranges > 0).tolist()
    sid = Path(path).name.split('.')[0]
    dest = Path(cache) / f'{sid}.npy'
    tmp = dest.with_suffix('.tmp')
    with open(tmp, 'wb') as f:
        np.save(f, a, allow_pickle=False)
    os.replace(tmp, dest)
    return {'id': sid, 'split': split, 'source': str(path), 'source_sha256': sha256(path),
            'cache': str(dest), 'cache_sha256': sha256(dest), 'shape_native': list(image.shape),
            'shape_cache_SHW': list(a.shape), 'spacing_mm': list(map(float, image.header.get_zooms())),
            'orientation': list(nib.aff2axcodes(image.affine)), 'affine': image.affine.tolist(),
            'minimum': lo, 'maximum': hi, 'slices': valid,
            'constant_slices_excluded': int(len(a) - len(valid))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True, help='Directory of preprocessed IXI T2 brain NIfTI volumes')
    p.add_argument('--cache', required=True, help='Directory for normalized full-volume NumPy caches')
    p.add_argument('--manifest', default='data/ixi_t2.json')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--split-file', help='Optional fixed subject split, e.g. configs/subject_split.json')
    args = p.parse_args()
    args.source = str(Path(args.source).resolve())
    args.cache = str(Path(args.cache).resolve())
    files = sorted(Path(args.source).glob('*.nii.gz'))
    if len(files) < 10:
        raise ValueError('Missing full IXI cohort')
    ids = [f.name.split('.')[0] for f in files]
    if len(set(ids)) != len(ids):
        raise ValueError('Repeated subject IDs')
    # Stratify by acquisition site with a stable hash (a disclosed missing detail).
    groups = {}
    for path in files:
        site = path.name.split('-')[1]
        groups.setdefault(site, []).append(path)
    assignment = {}
    for site, group in groups.items():
        ranked = sorted(group, key=lambda f: hashlib.sha256(f'{args.seed}:{f.name}'.encode()).hexdigest())
        ntrain, nval = int(.7 * len(group)), int(.1 * len(group))
        for i, path in enumerate(ranked):
            assignment[str(path)] = 'train' if i < ntrain else 'val' if i < ntrain + nval else 'test'
    if args.split_file:
        fixed = json.loads(Path(args.split_file).read_text())['subjects']
        expected = [sid for part in ('train', 'val', 'test') for sid in fixed[part]]
        if len(set(expected)) != len(expected) or set(ids) != set(expected):
            raise ValueError('Input cohort does not match the released subject split')
        split_by_id = {sid: part for part in ('train', 'val', 'test') for sid in fixed[part]}
        assignment = {str(path): split_by_id[path.name.split('.')[0]] for path in files}
    Path(args.cache).mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest).resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        raise FileExistsError(f'Refusing to overwrite frozen manifest: {manifest}')
    inputs = [(str(f), args.cache, assignment[str(f)], '') for f in files]
    subjects = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(prepare, inputs):
            subjects.append(record)
            print(json.dumps({'prepared': len(subjects), 'total': len(files), 'id': record['id'],
                              'slices': len(record['slices'])}), flush=True)
    result = {'version': 1, 'source': args.source, 'modality': 'T2', 'seed': args.seed,
              'split_rule': ('fixed subject IDs from supplied split file' if args.split_file else 'site-stratified stable SHA256 order; floor(0.7*n), floor(0.1*n), remainder test'),
              'normalization': 'per-volume min-max [0,1], same transform for LR and HR',
              'geometry': 'native grid; axial index is native axis2; slice array transpose (y,x)',
              'slice_rule': 'all nonconstant slices; no first/last fixed-count trimming',
              'subjects': subjects,
              'counts': {s: sum(x['split'] == s for x in subjects) for s in ('train', 'val', 'test')},
              'slice_counts': {s: sum(len(x['slices']) for x in subjects if x['split'] == s) for s in ('train', 'val', 'test')}}
    atomic_json(manifest, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'subjects'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
