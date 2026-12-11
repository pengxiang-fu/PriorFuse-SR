"""Build the full PriorFuse-SR model or its manuscript ablation.

Legacy package/class names are retained for existing checkpoints.
"""
from .model import CPNet
from .no_guide import NoGuideCPNet


def build_model(config):
    variant = config.get('variant')
    if not variant:
        return CPNet(config['model'])
    if variant.get('version') == 7 and variant.get('mode') == 'no_guide':
        return NoGuideCPNet(config['model'])
    raise ValueError('This project retains only the full model and the no-guide ablation')
