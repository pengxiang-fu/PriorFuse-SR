"""Shared training setup and fixed-slice validation for manuscript baselines."""
from collections import defaultdict
import json
from pathlib import Path
import random
import numpy as np
import torch
from cpnet.io import atomic_json
from scripts.evaluate import scores

def configure(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Run on a scheduler-allocated GPU')

def indices_for_subjects(dataset):
    lookup = {item: i for i, item in enumerate(dataset.samples)}
    return [lookup[(sid, subject['slices'][int((len(subject['slices']) - 1) * fraction)])]
            for sid, subject in dataset.subjects.items() for fraction in (.25, .5, .75)]

def structure_scores(hr, prediction):
    fg = hr > .01
    dy, dx = np.gradient(hr)
    py, px = np.gradient(prediction)
    mag = np.hypot(dy, dx)
    edge = fg & (mag >= np.quantile(mag[fg], .9)) if fg.any() else fg
    error = (prediction.astype(np.float64) - hr) ** 2
    return {'foreground_mse': float(error[fg].mean()) if fg.any() else None,
            'edge_mse': float(error[edge].mean()) if edge.any() else None,
            'gradient_mse_foreground': float(((py-dy)**2+(px-dx)**2)[fg].mean()) if fg.any() else None}

@torch.inference_mode()
def evaluate(model, dataset, device, destination, cpnet=False):
    if model is not None:
        model.eval()
    grouped = defaultdict(list)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    with (destination/'slices.jsonl').open('w', buffering=1) as log:
        for i in indices_for_subjects(dataset):
            sample = dataset[i]
            hr = sample['hr'][0].numpy()
            if model is None:
                prediction = sample['lr'][0].numpy()
            else:
                output = model(sample['lr'][None].to(device))
                prediction = (output[0] if cpnet else output)[0, 0].cpu().numpy()
            if not np.isfinite(prediction).all():
                raise FloatingPointError('Nonfinite validation prediction')
            row = {'subject': sample['subject'], 'slice': sample['slice'],
                   **scores(hr, prediction), **structure_scores(hr, prediction)}
            grouped[sample['subject']].append(row)
            log.write(json.dumps(row)+'\n')
    keys = ['psnr','ssim','mse','foreground_mse','edge_mse','gradient_mse_foreground']
    subjects = {sid: {key: float(np.mean([r[key] for r in rows if r[key] is not None]))
                     if any(r[key] is not None for r in rows) else None for key in keys}
                for sid, rows in grouped.items()}
    report = {'subject_means': subjects,
              'means': {key: float(np.mean([r[key] for r in subjects.values() if r[key] is not None]))
                        for key in keys},
              'subjects': len(subjects), 'slices': sum(map(len, grouped.values())),
              'selection': 'All48VAL subjects x3fixed25/50/75percent slice positions; not full-volume validation or test',
              'foreground_definition': 'HR>.01 proxy, not segmentation',
              'metrics': 'FullFOV data_range1, no clipping/crop; GaussianSSIM sigma1.5 populationcovariance; subject means'}
    atomic_json(destination/'report.json', report)
    if model is not None:
        model.train()
    return report
