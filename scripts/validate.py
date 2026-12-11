"""Fixed three-slice-per-subject validation, matching the paper protocol."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from priorfuse.bicubic import FourierLatticeBicubic
from priorfuse.classic_baseline import VDSR
from priorfuse.data import IXISlices
from priorfuse.swinir import build_swinir
from priorfuse.variants import build_model
from scripts.classic_baseline import configure, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('priorfuse', 'ablation', 'vdsr', 'swinir', 'bicubic'), required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--scale', type=int, choices=(2, 4), required=True)
    parser.add_argument('--manifest', default='data/ixi_t2.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    device = torch.device(args.device)
    configure(2026, device)
    if args.method == 'bicubic':
        model = FourierLatticeBicubic(args.scale)
    else:
        if not args.checkpoint:
            parser.error('--checkpoint is required for learned models')
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        observed_scale = state.get('scale', state['config'].get('acquisition_scale', state['config'].get('scale')))
        if observed_scale != args.scale:
            raise ValueError('Checkpoint acquisition scale differs from --scale')
        if args.method in ('priorfuse', 'ablation'):
            if state.get('stage') != 2:
                raise ValueError('Validation requires an SR-stage checkpoint')
            model = build_model(state['config']).set_stage(2)
        elif args.method == 'vdsr':
            model = VDSR()
        else:
            model = build_swinir(state['config']['model'])
        model.load_state_dict(state['model'], strict=True)
    dataset = IXISlices(args.manifest, 'val', args.scale, inverse='magnitude')
    report = evaluate(model.to(device), dataset, device, args.output,
                      priorfuse=args.method in ('priorfuse', 'ablation'))
    print(report['means'])


if __name__ == '__main__':
    main()
