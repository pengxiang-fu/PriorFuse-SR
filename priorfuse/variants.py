"""Build the full PriorFuse-SR model or its joint ablation."""
from .model import PriorFuseSR
from .no_guide import NoGuidePriorFuseSR


def build_model(config):
    variant = config.get('variant')
    if not variant:
        return PriorFuseSR(config['model'])
    if variant.get('version') == 7 and variant.get('mode') == 'no_guide':
        return NoGuidePriorFuseSR(config['model'])
    raise ValueError('Only the full model and joint no-guide ablation are supported')
