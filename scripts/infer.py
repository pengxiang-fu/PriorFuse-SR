"""Export same-grid synthetic SR NIfTI, or a pre-normalized zero-filled LR."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nibabel as nib
import numpy as np
import torch
from cpnet.data import kspace_degrade
from cpnet.variants import build_model
from cpnet.io import atomic_json, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--hr-volume', help='Synthetic benchmark: normalize HR, generate the declared LR, and reconstruct')
    inputs.add_argument('--normalized-lr-volume', help='Already normalized, same-grid zero-filled LR; not a smaller raw acquisition grid')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    dest = Path(args.output)
    if dest.exists():
        raise FileExistsError(dest)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if state['stage'] != 2:
        raise ValueError('SR inference requires stage2')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = state['config']['training'].get('tf32', False)
    torch.backends.cudnn.allow_tf32 = state['config']['training'].get('tf32', False)
    model = build_model(state['config']).set_stage(2).cuda().eval()
    model.load_state_dict(state['model'])
    path = args.hr_volume or args.normalized_lr_volume
    image = nib.load(path)
    data = image.get_fdata(dtype=np.float32)
    if data.ndim != 3 or not np.isfinite(data).all():
        raise ValueError('Expected a finite 3D MRI')
    if args.hr_volume:
        lo, hi = float(data.min()), float(data.max())
        if hi <= lo:
            raise ValueError('Constant image')
        data = (data - lo) / (hi - lo)
    else:
        # Preserve supplied LR intensities: do not normalize it independently.
        lo, hi = 0., 1.
    result = np.empty_like(data, dtype=np.float32)
    with torch.inference_mode():
        for z in range(data.shape[2]):
            plane = data[:, :, z].T.copy()
            lr = kspace_degrade(plane, state['scale'], state['config']['data']['inverse']) if args.hr_volume else plane
            if np.ptp(lr) == 0:
                pred = lr
            else:
                pred = model(torch.from_numpy(lr)[None, None].cuda())[0][0, 0].float().cpu().numpy()
            if not np.isfinite(pred).all():
                raise FloatingPointError(f'Non-finite slice {z}')
            result[:, :, z] = pred.T * (hi - lo) + lo
    header = image.header.copy()
    header.set_data_dtype(np.float32)
    export = nib.Nifti1Image(result, image.affine, header)
    q, qc = image.get_qform(coded=True)
    s, sc = image.get_sform(coded=True)
    export.set_qform(q, int(qc)); export.set_sform(s, int(sc))
    dest.parent.mkdir(parents=True, exist_ok=True)
    nib.save(export, dest)
    atomic_json(str(dest) + '.json', {'input': str(Path(path).resolve()), 'checkpoint': str(Path(args.checkpoint).resolve()),
        'checkpoint_sha256': sha256(args.checkpoint), 'step': state['step'], 'scale': state['scale'],
        'synthetic_from_hr': bool(args.hr_volume), 'output_grid': 'input grid/affine, no resampling',
        'constant_slices': 'passed through; absent from training', 'output_clipping': 'none',
        'normalization_min': lo, 'normalization_max': hi})
    print(dest, flush=True)


if __name__ == '__main__':
    main()
