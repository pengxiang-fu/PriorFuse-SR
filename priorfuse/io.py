import hashlib
import json
import os
from pathlib import Path
import torch


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    os.replace(tmp, path)


def save_checkpoint(path, state):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    # Actually reload before replacing the previous valid checkpoint.
    loaded = torch.load(tmp, map_location='cpu', weights_only=False)
    if loaded['step'] != state['step']:
        raise RuntimeError('Checkpoint validation failed')
    del loaded
    os.replace(tmp, path)


def source_hashes(root):
    root = Path(root)
    paths = list((root / 'priorfuse').glob('*.py')) + list((root / 'scripts').glob('*.py'))
    return {str(p.relative_to(root)): sha256(p) for p in sorted(paths)}
