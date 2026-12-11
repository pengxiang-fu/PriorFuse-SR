"""Full-subject evaluation, or an explicitly labelled diagnostic subset."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from skimage.metrics import structural_similarity
from cpnet.data import IXISlices
from cpnet.io import atomic_json, sha256
from cpnet.model import CPNet
from cpnet.variants import build_model


def scores(hr, prediction):
    mse = float(np.mean((hr.astype(np.float64) - prediction.astype(np.float64)) ** 2))
    return {'mse': mse, 'psnr': float(-10 * np.log10(max(mse, 1e-15))),
            'ssim': float(structural_similarity(hr, prediction, data_range=1., gaussian_weights=True,
                                                sigma=1.5, use_sample_covariance=False))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--split', choices=('val', 'test'), default='val')
    p.add_argument('--output', required=True)
    p.add_argument('--max-slices', type=int, default=0, help='0=all; >0 is diagnostic only')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if state['stage'] != 2:
        raise ValueError('SR evaluation requires stage 2')
    cfg = state['config']
    torch.backends.cuda.matmul.allow_tf32 = cfg['training'].get('tf32', False)
    torch.backends.cudnn.allow_tf32 = cfg['training'].get('tf32', False)
    model = build_model(cfg).set_stage(2).to(device).eval()
    model.load_state_dict(state['model'])
    root = Path(__file__).resolve().parents[1]
    manifest = root / cfg['data']['manifest']
    if sha256(manifest) != state['manifest_sha256']:
        raise ValueError('Data manifest changed')
    ds = IXISlices(manifest, args.split, state['scale'], inverse=cfg['data']['inverse'])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    selection = (np.linspace(0, len(ds) - 1, min(args.max_slices, len(ds)), dtype=int)
                 if args.max_slices else range(len(ds)))
    subjects = defaultdict(list)
    start = time.monotonic()
    with open(output / 'slices.jsonl', 'w', buffering=1) as f, torch.inference_mode():
        for n, i in enumerate(selection):
            sample = ds[int(i)]
            y, _, _ = model(sample['lr'][None].to(device))
            pred = y[0, 0].float().cpu().numpy()
            if not np.isfinite(pred).all():
                raise FloatingPointError('Non-finite predicted image')
            row = {'subject': sample['subject'], 'slice': int(sample['slice']),
                   'model': scores(sample['hr'][0].numpy(), pred),
                   'zero_filled': scores(sample['hr'][0].numpy(), sample['lr'][0].numpy())}
            f.write(json.dumps(row) + '\n')
            subjects[row['subject']].append(row)
            if n % 100 == 0:
                print(json.dumps({'done': n + 1, 'total': len(selection), 'seconds': time.monotonic() - start}), flush=True)
    subject_summary = []
    for sid, rows in subjects.items():
        subject_summary.append({'subject': sid, 'slices': len(rows), **{
            method: {metric: float(np.mean([r[method][metric] for r in rows])) for metric in ('mse', 'psnr', 'ssim')}
            for method in ('model', 'zero_filled')}})
    summary = {'split': args.split, 'diagnostic_subset': bool(args.max_slices),
               'checkpoint': str(Path(args.checkpoint).resolve()), 'checkpoint_sha256': sha256(args.checkpoint),
               'checkpoint_step': state['step'], 'scale': state['scale'],
               'subjects': len(subjects), 'slices': len(selection), 'seconds': time.monotonic() - start,
               'protocol': 'full FOV, no clipping, data_range=1; Gaussian SSIM sigma1.5, population covariance',
               'subject_means': {method: {metric: float(np.mean([r[method][metric] for r in subject_summary]))
                                          for metric in ('mse', 'psnr', 'ssim')} for method in ('model', 'zero_filled')},
               'per_subject': subject_summary}
    atomic_json(output / 'report.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_subject'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
