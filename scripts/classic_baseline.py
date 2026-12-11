"""Shared training setup and fixed-slice validation for manuscript baselines."""
from collections import defaultdict
import json
from pathlib import Path
import random
import numpy as np
import torch
from priorfuse.io import atomic_json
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


@torch.inference_mode()
def evaluate(model, dataset, device, destination, priorfuse=False):
    model.eval()
    grouped = defaultdict(list)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    with (destination/'slices.jsonl').open('w', buffering=1) as log:
        for i in indices_for_subjects(dataset):
            sample = dataset[i]
            hr = sample['hr'][0].numpy()
            output = model(sample['lr'][None].to(device))
            prediction = (output[0] if priorfuse else output)[0, 0].cpu().numpy()
            if not np.isfinite(prediction).all():
                raise FloatingPointError('Nonfinite validation prediction')
            row = {'subject': sample['subject'], 'slice': sample['slice'],
                   **scores(hr, prediction)}
            grouped[sample['subject']].append(row)
            log.write(json.dumps(row)+'\n')
    keys = ['psnr', 'ssim', 'mse']
    subjects = {sid: {key: float(np.mean([r[key] for r in rows if r[key] is not None]))
                     if any(r[key] is not None for r in rows) else None for key in keys}
                for sid, rows in grouped.items()}
    report = {'subject_means': subjects,
              'means': {key: float(np.mean([r[key] for r in subjects.values() if r[key] is not None]))
                        for key in keys},
              'subjects': len(subjects), 'slices': sum(map(len, grouped.values())),
              'selection': 'All48VAL subjects x3fixed25/50/75percent slice positions; not full-volume validation or test',
              'metrics': 'FullFOV data_range1, no clipping/crop; GaussianSSIM sigma1.5 populationcovariance; subject means'}
    atomic_json(destination/'report.json', report)
    model.train()
    return report
