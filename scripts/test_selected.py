"""Independent held-out evaluation; frozen checkpoints, no fitting or selection."""
import argparse
from collections import defaultdict
import csv
import fcntl
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from priorfuse.bicubic import FourierLatticeBicubic
from priorfuse.classic_baseline import VDSR
from priorfuse.data import IXISlices
from priorfuse.io import atomic_json, sha256
from priorfuse.swinir import build_swinir
from priorfuse.variants import build_model
from scripts.evaluate import scores

METHODS = ['priorfuse_full', 'priorfuse_ablation', 'swinir', 'vdsr', 'bicubic']
LABELS = {'priorfuse_full': 'PriorFuse-SR', 'priorfuse_ablation': 'Without guidance and HR pretraining',
          'swinir': 'SwinIR', 'vdsr': 'VDSR', 'bicubic': 'Bicubic'}
MANIFEST = ROOT / 'data/ixi_t2.json'


def selection(ds):
    lookup = {pair: i for i, pair in enumerate(ds.samples)}
    return [lookup[(sid, s['slices'][int((len(s['slices']) - 1) * f)])]
            for sid, s in ds.subjects.items() for f in (.25, .5, .75)]


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    entries = json.loads((ROOT / 'configs/selected_checkpoints.json').read_text())
    for entry in entries.values():
        for key in ('checkpoint', 'validation_report'):
            if entry.get(key):
                entry[key] = str((ROOT / entry[key]).resolve())
    manifest_hash = sha256(MANIFEST)
    for key, entry in entries.items():
        scale = int(key[1]); method = key.split('/')[1]
        if entry['checkpoint']:
            path = Path(entry['checkpoint'])
            state = torch.load(path, map_location='cpu', weights_only=False)
            assert state['step'] == 10000, key
            observed_scale = state.get('scale', state['config'].get('acquisition_scale',
                                            state['config'].get('scale')))
            assert observed_scale == scale, (key, observed_scale)
            assert state['manifest_sha256'] == manifest_hash, key
            if method.startswith('priorfuse'):
                assert state['stage'] == 2
                if method == 'priorfuse_full': assert state['origin']['step'] == 100000
                else: assert state.get('origin') is None
            entry['sha256'] = sha256(path)
            entry['step'] = state['step']
            del state
        else:
            entry['sha256'] = None
        entry['validation_report_sha256'] = sha256(entry['validation_report'])
    data = json.loads(MANIFEST.read_text())
    ids = {k: sorted(s['id'] for s in data['subjects'] if s['split'] == k)
           for k in ('train', 'val', 'test')}
    assert [len(ids[k]) for k in ('train', 'val', 'test')] == [343, 48, 101]
    assert not any(set(ids[a]) & set(ids[b]) for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')])
    ds = IXISlices(MANIFEST, 'test', 2, inverse='magnitude')
    samples = [{'subject': ds.samples[i][0], 'slice': ds.samples[i][1]} for i in selection(ds)]
    assert len(samples) == 303
    atomic_json(out / 'protocol.json', {
        'split': 'test', 'subjects': 101, 'slices': 303,
        'selection': 'All 101 held-out TEST subjects, three fixed 25/50/75-percent valid-slice positions each; same prespecified sampling as VAL, not full-volume evaluation',
        'manifest_sha256': manifest_hash, 'subject_ids': ids, 'samples': samples,
        'checkpoints': entries, 'SR_steps': 10000, 'HR_pretraining_steps_full': 100000,
        'metrics': 'Full 240x240 FOV, data_range1, no clipping or border crop; Gaussian SSIM sigma1.5 population covariance; average slices per subject, then subjects',
        'degradation': 'Whole-slice central Fourier truncation x2/x4, zero-filled inverse magnitude, unchanged HR normalization',
        'precision': 'float32, no autocast, TF32 off, eval/inference mode',
        'preflight': 'One prespecified VAL subject, verify checkpoint inference against existing archived subject means before TEST inference',
        'no_adaptation': 'No training, checkpoint reselection, test-time adaptation, or test-driven tuning',
        'source_sha256': {str(f.relative_to(ROOT)): sha256(f) for folder in ('priorfuse', 'scripts', 'third_party')
                          for f in sorted((ROOT / folder).rglob('*.py'))},
    })
    print('FROZEN_TEST_PROTOCOL', str(out / 'protocol.json'), flush=True)


def load_model(entry, method, scale, device):
    if method == 'bicubic': return FourierLatticeBicubic(scale).to(device).eval()
    assert sha256(entry['checkpoint']) == entry['sha256'], 'Checkpoint changed after protocol freeze'
    state = torch.load(entry['checkpoint'], map_location='cpu', weights_only=False)
    if method.startswith('priorfuse'): model = build_model(state['config']).set_stage(2)
    elif method == 'swinir': model = build_swinir(state['config']['model'])
    elif method == 'vdsr': model = VDSR()
    else: raise ValueError(method)
    model.load_state_dict(state['model'], strict=True)
    del state
    return model.to(device).eval()


def predict(model, sample, method, device):
    result = model(sample['lr'][None].to(device))
    if method.startswith('priorfuse'): result = result[0]
    pred = result[0, 0].float().cpu().numpy()
    assert pred.shape == (240, 240) and np.isfinite(pred).all()
    return pred


@torch.inference_mode()
def preflight(model, entry, method, scale, device, dest):
    archive = json.loads(Path(entry['validation_report']).read_text())
    ds = IXISlices(MANIFEST, 'val', scale, inverse='magnitude')
    sid = next(iter(ds.subjects))
    rows = []
    for i in selection(ds):
        sample = ds[i]
        if sample['subject'] != sid: break
        rows.append(scores(sample['hr'][0].numpy(), predict(model, sample, method, device)))
    values = {k: float(np.mean([r[k] for r in rows])) for k in ('psnr', 'ssim', 'mse')}
    expected = archive['subject_means'][sid]
    differences = {k: abs(values[k] - expected[k]) for k in values}
    assert differences['psnr'] < 1e-3 and differences['ssim'] < 1e-5, differences
    atomic_json(dest / 'validation_preflight.json', {'subject': sid, 'slices': 3,
                'observed': values, 'archived': expected, 'absolute_difference': differences, 'passed': True})
    print('PREFLIGHT_OK', scale, method, differences, flush=True)


@torch.inference_mode()
def evaluate_one(out, protocol, scale, method, device):
    dest = out / f'x{scale}' / method
    if (dest / 'report.json').exists():
        report = json.loads((dest / 'report.json').read_text())
        assert report['split'] == 'test' and report['subjects'] == 101 and report['slices'] == 303
        print('ALREADY_COMPLETE', scale, method, flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    entry = protocol['checkpoints'][f'x{scale}/{method}']
    model = load_model(entry, method, scale, device)
    preflight(model, entry, method, scale, device, dest)
    ds = IXISlices(MANIFEST, 'test', scale, inverse='magnitude')
    indices = selection(ds)
    selected = [{'subject': ds.samples[i][0], 'slice': ds.samples[i][1]} for i in indices]
    assert selected == protocol['samples']
    predictions = np.lib.format.open_memmap(dest / 'predictions.npy', mode='w+', dtype='float32', shape=(303, 240, 240))
    grouped = defaultdict(list)
    started = time.monotonic()
    with (dest / 'slices.jsonl').open('w', buffering=1) as log:
        for n, i in enumerate(indices, 1):
            sample = ds[i]
            prediction = predict(model, sample, method, device)
            predictions[n - 1] = prediction
            row = {'subject': sample['subject'], 'slice': int(sample['slice']),
                   **scores(sample['hr'][0].numpy(), prediction)}
            grouped[row['subject']].append(row)
            log.write(json.dumps(row) + '\n')
            if n == 1 or n % 30 == 0 or n == 303:
                progress = {'split': 'test', 'scale': scale, 'method': method, 'done': n, 'total': 303,
                            'seconds': time.monotonic() - started}
                atomic_json(out / f'status_x{scale}.json', progress)
                print('TEST_PROGRESS', json.dumps(progress), flush=True)
    predictions.flush(); del predictions
    subjects = {sid: {k: float(np.mean([r[k] for r in rows])) for k in ('psnr', 'ssim', 'mse')}
                for sid, rows in grouped.items()}
    assert sorted(subjects) == protocol['subject_ids']['test']
    assert all(len(rows) == 3 for rows in grouped.values())
    report = {'split': 'test', 'method': method, 'label': LABELS[method], 'scale': scale,
              'subjects': len(subjects), 'slices': len(indices),
              'selection': protocol['selection'], 'metrics': protocol['metrics'],
              'means': {k: float(np.mean([r[k] for r in subjects.values()])) for k in ('psnr', 'ssim', 'mse')},
              'subject_means': subjects, 'checkpoint': entry['checkpoint'], 'checkpoint_sha256': entry['sha256'],
              'manifest_sha256': protocol['manifest_sha256'], 'protocol_sha256': sha256(out / 'protocol.json'),
              'seconds': time.monotonic() - started, 'job_id': os.environ.get('SLURM_JOB_ID'),
              'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
              'slices_sha256': sha256(dest / 'slices.jsonl'), 'predictions_sha256': sha256(dest / 'predictions.npy')}
    if entry['checkpoint']: assert sha256(entry['checkpoint']) == entry['sha256']
    atomic_json(dest / 'report.json', report)
    print('TEST_COMPLETE', scale, method, json.dumps(report['means']), flush=True)
    del model
    if device.type == 'cuda': torch.cuda.empty_cache()


def table(out):
    with (out / '.table.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        all_reports = {}
        for method in ('bicubic', 'vdsr', 'swinir', 'priorfuse_ablation', 'priorfuse_full'):
            row = {'key': method, 'method': LABELS[method]}
            for scale in (2, 4):
                path = out / f'x{scale}' / method / 'report.json'
                report = json.loads(path.read_text()) if path.exists() else None
                row[f'x{scale}'] = report['means'] if report else None
                if report: all_reports[f'x{scale}/{method}'] = report
            rows.append(row)
        complete = len(all_reports) == 10
        summary = {'split': 'test', 'complete': complete, 'completed_evaluations': len(all_reports),
                   'subjects': 101, 'slices_per_evaluation': 303, 'results': rows,
                   'protocol_sha256': sha256(out / 'protocol.json')}
        if complete:
            gains = {}
            for scale in ('x2', 'x4'):
                full = next(r for r in rows if r['key'] == 'priorfuse_full')[scale]
                bases = [r for r in rows if r['key'] in ('bicubic', 'vdsr', 'swinir')]
                best_psnr = max(bases, key=lambda r: r[scale]['psnr'])
                best_ssim = max(bases, key=lambda r: r[scale]['ssim'])
                scratch = next(r for r in rows if r['key'] == 'priorfuse_ablation')[scale]
                gains[scale] = {'best_psnr_baseline': best_psnr['key'], 'best_ssim_baseline': best_ssim['key'],
                    'psnr_dB': full['psnr'] - best_psnr[scale]['psnr'],
                    'ssim_relative_percent': 100 * (full['ssim'] / best_ssim[scale]['ssim'] - 1),
                    'joint_ablation_psnr_dB': full['psnr'] - scratch['psnr'],
                    'joint_ablation_ssim_relative_percent': 100 * (full['ssim'] / scratch['ssim'] - 1)}
            summary['gains'] = gains
            for report in all_reports.values():
                assert set(report['subject_means']) == set(next(iter(all_reports.values()))['subject_means'])
        atomic_json(out / 'comparison_test.json', summary)
        csvbuf = io.StringIO(); writer = csv.writer(csvbuf)
        writer.writerow(['Method', 'x2 PSNR(dB)', 'x2 SSIM', 'x4 PSNR(dB)', 'x4 SSIM'])
        text = '| Method | x2 PSNR (dB) | x2 SSIM | x4 PSNR (dB) | x4 SSIM |\n|---|---:|---:|---:|---:|\n'
        for r in rows:
            values = [r['method']]
            for scale in ('x2', 'x4'):
                values.extend([f"{r[scale]['psnr']:.2f}", f"{r[scale]['ssim']:.4f}"] if r[scale] else ['Pending', 'Pending'])
            writer.writerow(values); text += '| ' + ' | '.join(values) + ' |\n'
        text += '\nIndependent TEST: 101 subjects, three fixed slices each (303), subject-averaged. Frozen 10k-step checkpoints; no retraining or test adaptation.\n'
        (out / 'comparison_test.csv').write_text(csvbuf.getvalue())
        (out / 'comparison_test.md').write_text(text)
        return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--phase', choices=('prepare', 'evaluate', 'table'), required=True)
    parser.add_argument('--scale', type=int, choices=(2, 4))
    args = parser.parse_args(); out = Path(args.output)
    if args.phase == 'prepare': prepare(out); table(out); return
    if args.phase == 'table': print(json.dumps(table(out), indent=2)); return
    assert args.scale in (2, 4)
    protocol = json.loads((out / 'protocol.json').read_text())
    assert sha256(MANIFEST) == protocol['manifest_sha256']
    for path, expected in protocol['source_sha256'].items(): assert sha256(ROOT / path) == expected, path
    torch.manual_seed(2026); np.random.seed(2026); torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    assert torch.cuda.is_available(), 'Use a scheduler-allocated GPU'
    for method in METHODS:
        evaluate_one(out, protocol, args.scale, method, device)
        table(out)
    atomic_json(out / f'status_x{args.scale}.json', {'complete': True, 'scale': args.scale, 'split': 'test'})


if __name__ == '__main__': main()
