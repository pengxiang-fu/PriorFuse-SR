import argparse
import dataclasses
import json
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from cpnet.data import IXISlices, StepSampler
from cpnet.model import CPNet
from cpnet.model import WindowMSA, FeedForward
from cpnet.variants import build_model
from cpnet.io import atomic_json, save_checkpoint, sha256, source_hashes


def initialize_transformer(model, std):
    """Swin-style small MLP/attention initialization; a disclosed engineering setting."""
    for module in model.modules():
        layers = []
        if isinstance(module, WindowMSA):
            layers = [module.qkv, module.proj]
        elif isinstance(module, FeedForward):
            layers = [module.net[0], module.net[2]]
        for layer in layers:
            torch.nn.init.trunc_normal_(layer.weight, std=std)
            if layer.bias is not None:
                torch.nn.init.zeros_(layer.bias)


def make_scheduler(optimizer, stage_config):
    warmup = stage_config.get('warmup', 0)
    if not warmup:
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=stage_config['milestones'], gamma=.5)
    def multiplier(completed_steps):
        ramp = min((completed_steps + 1) / warmup, 1.)
        decays = sum(completed_steps >= m for m in stage_config['milestones'])
        return ramp * .5 ** decays
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def evaluate(model, dataset, device, count=16):
    """Fixed subset of VALIDATION only. No test-set tuning during training."""
    from skimage.metrics import structural_similarity
    model.eval()
    rows = []
    indices = np.linspace(0, len(dataset) - 1, min(count, len(dataset)), dtype=int)
    with torch.inference_mode():
        for i in indices:
            sample = dataset[int(i)]
            pred, _, stats = model(sample['lr'][None].to(device))
            out = pred[0, 0].float().cpu().numpy()
            hr = sample['hr'][0].numpy()
            if not np.isfinite(out).all():
                raise FloatingPointError('Non-finite validation image')
            mse = float(np.mean((out.astype(np.float64) - hr) ** 2))
            rows.append({'subject': sample['subject'], 'slice': int(sample['slice']),
                         'mse': mse, 'psnr': -10 * np.log10(max(mse, 1e-15)),
                         'ssim': float(structural_similarity(hr, out, data_range=1.,
                                               gaussian_weights=True, sigma=1.5, use_sample_covariance=False)),
                         'codes_used': int(stats['codes_used'])})
    model.train()
    return {'psnr': float(np.mean([r['psnr'] for r in rows])),
            'ssim': float(np.mean([r['ssim'] for r in rows])), 'slices': rows,
            'note': 'fixed validation subset; full FOV, no clamping, not final test'}


@torch.no_grad()
def initialize_codebook(model, dataset, device, seed, patch_count=32, point_count=32768, rounds=12):
    """Standard train-only k-means initialization, not a claimed innovation.

    No labels or data from val/test; uses the same declared patch distribution.
    It only initializes the trainable embeddings; no EMA/restarts during fit.
    """
    rng = np.random.default_rng(seed + 987)
    samples = []
    for i in range(0, patch_count, 4):
        batch = torch.stack([dataset[(int(rng.integers(len(dataset))), 10**8 + j)]['hr']
                             for j in range(i, min(i + 4, patch_count))]).to(device)
        z = model.encoder(model.sfe(batch)).permute(0, 2, 3, 1).reshape(-1, model.config.dim)
        samples.append(z)
    points = torch.cat(samples)
    gen = torch.Generator(device=device).manual_seed(seed + 988)
    points = points[torch.randperm(len(points), generator=gen, device=device)[:point_count]].float()
    k = model.config.codebook_size
    centers = points[torch.randperm(len(points), generator=gen, device=device)[:k]].clone()
    for _ in range(rounds):
        ids = []
        for f in points.split(model.config.vq_chunk):
            dist = f.square().sum(-1, keepdim=True) + centers.square().sum(-1)[None] - 2 * f @ centers.T
            ids.append(dist.argmin(-1))
        ids = torch.cat(ids)
        sums = torch.zeros_like(centers)
        sums.index_add_(0, ids, points)
        counts = torch.bincount(ids, minlength=k)
        good = counts > 0
        centers[good] = sums[good] / counts[good, None]
    model.quantizer.embedding.weight.copy_(centers)
    return {'method': 'train-only latent kmeans', 'patches': patch_count, 'points': len(points),
            'rounds': rounds, 'nonempty_clusters': int((counts > 0).sum()),
            'seed': seed + 988, 'center_norm_mean': float(centers.norm(dim=-1).mean())}



def validate_scratch_no_guide(config, stage, requested, init=None, resume=None):
    """Narrow explicit exception: no random codebook may guide an SR model."""
    if not requested:
        return False
    variant=config.get('variant',{})
    if (stage!=2 or init or resume or variant.get('version')!=7
            or variant.get('mode')!='no_guide'
            or config.get('ablation',{}).get('initialization')!='random_no_guide'):
        raise ValueError('Scratch initialization is only allowed for the explicitly configured no-guide pretraining ablation')
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--stage', type=int, choices=(1, 2), required=True)
    p.add_argument('--scale', type=int, choices=(2, 4), default=2)
    p.add_argument('--init', help='completed stage-1 checkpoint to initialize stage 2')
    p.add_argument('--resume', help='resume same-stage state including optimizer/scheduler')
    p.add_argument('--run', required=True)
    p.add_argument('--steps', type=int, help='explicit diagnostic override; not a paper-length run')
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--val-count', type=int, default=None)
    p.add_argument('--require-init-steps', type=int, default=0)
    p.add_argument('--device', default='cuda')
    p.add_argument('--scratch-no-guide', action='store_true', help='explicit random-initialization control; only version7 no-guide ablation')
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads(Path(args.config).read_text())
    scratch_no_guide = validate_scratch_no_guide(cfg,args.stage,args.scratch_no_guide,args.init,args.resume)
    stage_cfg = cfg['training'][f'stage{args.stage}']
    steps = args.steps or stage_cfg['steps']
    run = Path(args.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    # Avoid accidental restart overwriting already trained weights.
    if (run / 'last.pt').exists() and not args.resume:
        raise FileExistsError(f'Use --resume to continue existing run: {run}')
    seed = cfg['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Use a scheduler-allocated GPU')
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = cfg['training'].get('tf32', False)
    torch.backends.cudnn.allow_tf32 = cfg['training'].get('tf32', False)
    model = build_model(cfg).to(device)
    if cfg['training'].get('transformer_init_std'):
        initialize_transformer(model, cfg['training']['transformer_init_std'])
    origin = None
    if args.init:
        state = torch.load(args.init, map_location='cpu', weights_only=False)
        if args.stage != 2 or state['stage'] != 1 or state['step'] < args.require_init_steps:
            raise ValueError('Stage 2 requires the requested completed stage-1 pretraining')
        if state['model_config'] != dataclasses.asdict(model.config):
            raise ValueError('Stage-1 architecture/config differs')
        pretrained = (model.stage1_initialization_state(state['model'])
                      if hasattr(model, 'stage1_initialization_state') else state['model'])
        missing, unexpected = model.load_state_dict(pretrained, strict=False)
        allowed_missing = getattr(model, 'pretrained_missing_prefixes', ('retrieval.',))
        if unexpected or any(not key.startswith(allowed_missing) for key in missing):
            raise ValueError(f'Unexpected pretrained mismatch: {missing}, {unexpected}')
        origin = {'checkpoint': str(Path(args.init).resolve()), 'sha256': sha256(args.init), 'step': state['step']}
        del state
    if scratch_no_guide:
        from cpnet.no_guide import NoGuideCPNet
        if not isinstance(model,NoGuideCPNet):
            raise ValueError('Scratch ablation must not perform codebook retrieval')
    if args.stage == 2 and not args.init and not args.resume and not scratch_no_guide:
        raise ValueError('Refusing stage 2 with a random untrained prior')
    model.set_stage(args.stage)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=stage_cfg['lr'], betas=tuple(cfg['training']['betas']))
    scheduler = make_scheduler(optimizer, stage_cfg)
    start = 0
    manifest = str((root / cfg['data']['manifest']).resolve())
    manifest_sha = sha256(manifest)
    bank_initialization = None
    if args.init and hasattr(model, 'initialize_stage2_prior'):
        bank_initialization = model.initialize_stage2_prior(origin['sha256'], manifest_sha, seed, args.scale)
    hashes = source_hashes(root)
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        if (state['stage'] != args.stage or state['scale'] != args.scale or
                state['model_config'] != dataclasses.asdict(model.config) or
                state['manifest_sha256'] != manifest_sha or state['source_hashes'] != hashes or
                state['config'] != cfg):
            raise ValueError('Resume protocol/config/source mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start = state['step']
        origin = state.get('origin')
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        del state
    # Immutable runnable source + manifest archive for exact future resume even
    # while independent research modules are edited in the working directory.
    snapshot = run / 'source_snapshot'
    if not snapshot.exists():
        snapshot.mkdir()
        for relative in hashes:
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, target)
        (snapshot / 'data').mkdir(exist_ok=True)
        shutil.copyfile(manifest, snapshot / 'data' / 'ixi_t2.json')
        atomic_json(snapshot / 'config.json', cfg)
    scale = 1 if args.stage == 1 else args.scale
    data_cfg = cfg['data']
    train = IXISlices(manifest, 'train', scale, data_cfg['patch'], data_cfg['augment'], seed,
                      inverse=data_cfg['inverse'])
    val = IXISlices(manifest, 'val', scale, inverse=data_cfg['inverse'])
    batch = cfg['training']['batch_size']
    sampler = StepSampler(len(train), batch, steps, start, seed)
    workers = args.workers if args.workers is not None else cfg['training']['workers']
    loader = DataLoader(train, batch_size=batch, sampler=sampler, num_workers=workers,
                        pin_memory=device.type == 'cuda', persistent_workers=workers > 0,
                        **({'prefetch_factor': 2} if workers else {}))
    frozen_prior = model.quantizer.embedding.weight.detach().clone() if args.stage == 2 else None
    metadata = {'config': cfg, 'stage': args.stage, 'scale': args.scale, 'steps': steps,
                'start_step': start, 'diagnostic_override': args.steps is not None,
                'initialization': 'random_no_guide' if scratch_no_guide else ('resume' if args.resume else 'pretrained' if args.init else 'random_stage1'),
                'torch': torch.__version__, 'python': platform.python_version(),
                'device': torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
                'job_id': os.environ.get('SLURM_JOB_ID'), 'source_hashes': hashes,
                'manifest_sha256': manifest_sha, 'origin': origin,
                'parameters': sum(p.numel() for p in model.parameters()),
                'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                'training_slices': len(train), 'validation_slices': len(val)}
    atomic_json(run / 'metadata.json', metadata)
    if bank_initialization is not None:
        atomic_json(run / 'paired_bank_initialization.json', bank_initialization)
    print(json.dumps(metadata, ensure_ascii=False), flush=True)
    model.train()
    if args.stage == 1 and start == 0 and cfg['training'].get('codebook_init', 'uniform') == 'train_kmeans':
        info = initialize_codebook(model, train, device, seed)
        atomic_json(run / 'codebook_initialization.json', info)
        print('CODEBOOK_INITIALIZATION ' + json.dumps(info), flush=True)
    t0 = time.monotonic()
    log_path = run / 'train.jsonl'
    losses = []
    grad_gate = None
    best = -float('inf')
    if (run / 'summary.json').exists():
        best = json.loads((run / 'summary.json').read_text()).get('best_validation_psnr', best)
        if best is None:
            best = -float('inf')
    checkpoint_every = cfg['training']['checkpoint_every']
    val_every = cfg['training']['validate_every']
    val_count = args.val_count if args.val_count is not None else cfg['training']['validation_count']
    with open(log_path, 'a', buffering=1) as log:
        for step, sample in enumerate(loader, start=start + 1):
            inp = sample['hr' if args.stage == 1 else 'lr'].to(device, non_blocking=True)
            hr = sample['hr'].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred, vq, stats = model(inp)
            l1 = F.l1_loss(pred, hr)
            loss = l1 + vq
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at step {step}')
            loss.backward()
            if step == start + 1:
                grad_gate = {}
                for name in ('sfe', 'encoder', 'decoder', 'reconstruct', 'quantizer', 'fusion'):
                    module = getattr(model, name)
                    grad_gate[name] = sum(float(p.grad.detach().abs().sum()) for p in module.parameters() if p.grad is not None)
                if hasattr(model, 'retrieval'):
                    grad_gate['retrieval'] = sum(float(p.grad.detach().abs().sum()) for p in model.retrieval.parameters() if p.grad is not None)
                for name in getattr(model, 'extra_stage2_modules', ()):
                    module = getattr(model, name)
                    grad_gate[name] = sum(float(p.grad.detach().abs().sum()) for p in module.parameters() if p.grad is not None)
                expected = ['sfe', 'encoder', 'decoder', 'reconstruct', 'quantizer' if args.stage == 1 else 'fusion']
                if args.stage == 2:
                    expected.extend(getattr(model, 'extra_stage2_modules', ()))
                frozen_modules = getattr(model, 'frozen_stage2_modules', ()) if args.stage == 2 else ()
                expected = [name for name in expected if name not in frozen_modules]
                if any(grad_gate[name] != 0 for name in frozen_modules):
                    raise RuntimeError(f'Frozen feature coordinates received gradients: {grad_gate}')
                if args.stage == 2 and cfg.get('variant', {}).get('mode') in ('spatial', 'shuffled', 'conv'):
                    expected.append('retrieval')
                if args.stage == 2 and cfg.get('variant', {}).get('version') == 3 and 'retrieval' not in expected:
                    expected.append('retrieval')
                if any(not np.isfinite(grad_gate[k]) or grad_gate[k] <= 0 for k in expected):
                    raise RuntimeError(f'Dead/nonfinite gradient branch: {grad_gate}')
                if args.stage == 2 and grad_gate['quantizer'] != 0:
                    raise RuntimeError('Frozen codebook received gradients')
                atomic_json(run / 'gradient_gate.json', grad_gate)
                print('GRADIENT_GATE ' + json.dumps(grad_gate), flush=True)
            # Infinite threshold checks norm finiteness without changing gradients.
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            row = {'step': step, 'loss': float(loss.detach()), 'l1': float(l1.detach()),
                   'vq': float(vq.detach()), 'commitment': float(stats['commitment']),
                   'codebook': float(stats['codebook']), 'codes_used': int(stats['codes_used']),
                   'perplexity': float(stats['perplexity']), 'lr_next': optimizer.param_groups[0]['lr'],
                   'seconds': time.monotonic() - t0}
            for key in ('retrieval_changed', 'retrieval_entropy', 'retrieval_confidence',
                        'retrieval_neighbor_influence', 'paired_delta_rms', 'paired_gain',
                        'detail_gain', 'detail_small_weight', 'detail_large_weight', 'detail_relative_rms',
                        'predicted_residual_rms'):
                if key in stats:
                    row[key] = float(stats[key])
            log.write(json.dumps(row) + '\n')
            losses.append(row['l1'])
            if step % 50 == 0 or step == start + 1 or step == steps:
                print(json.dumps(row), flush=True)
            do_val = val_count > 0 and (step % val_every == 0 or step == steps)
            do_save = step % checkpoint_every == 0 or step == steps
            improved = False
            if do_val:
                scores = evaluate(model, val, device, val_count)
                atomic_json(run / f'validation_{step:06d}.json', scores)
                print('VALIDATION ' + json.dumps({k: v for k, v in scores.items() if k != 'slices'}), flush=True)
                improved = scores['psnr'] > best
                best = max(best, scores['psnr'])
            if do_save or improved:
                if frozen_prior is not None and not torch.equal(model.quantizer.embedding.weight, frozen_prior):
                    raise RuntimeError('Stage-2 codebook changed')
                summary = {'stage': args.stage, 'step': step, 'requested_steps': steps,
                           'complete': step == steps, 'diagnostic': args.steps is not None,
                           'elapsed_seconds': time.monotonic() - t0,
                           'first_l1': float(np.mean(losses[:min(8, len(losses))])),
                           'last_l1': float(np.mean(losses[-min(8, len(losses)):])),
                           'best_validation_psnr': best if np.isfinite(best) else None,
                           'last': row, 'prior_frozen_verified': frozen_prior is not None,
                           'peak_gpu_bytes': torch.cuda.max_memory_allocated() if device.type == 'cuda' else None}
                # Save readable metrics even if a storage quota blocks checkpointing.
                atomic_json(run / 'summary.json', summary)
                state = {'model': model.state_dict(), 'model_config': dataclasses.asdict(model.config),
                         'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                         'step': step, 'stage': args.stage, 'scale': args.scale,
                         'config': cfg, 'source_hashes': hashes, 'manifest_sha256': manifest_sha,
                         'origin': origin, 'torch_rng': torch.get_rng_state(),
                         'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []}
                save_checkpoint(run / 'last.pt', state)
                if improved:
                    save_checkpoint(run / 'best.pt', state)
    print('TRAINING_COMPLETE ' + str(run), flush=True)


if __name__ == '__main__':
    main()
