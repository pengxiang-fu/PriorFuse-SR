"""Official SwinIR, pinned source, grayscale same-grid MRI restoration branch.

This is not a claim to reproduce the Chinese paper's unspecified SwinIR setup.
The official x1 restoration head fits our already-HR-grid Fourier magnitude LR.
The acquisition remains x4. Model topology/source otherwise remain upstream.
"""
import importlib.util
from pathlib import Path


def source_paths():
    root=Path(__file__).resolve().parents[1]/'third_party/SwinIR'
    return {'official':root/'models/network_swinir.py','adapted':root/'models/network_swinir_torch.py','license':root/'LICENSE'}


def build_swinir(config):
    paths=source_paths()
    spec=importlib.util.spec_from_file_location('official_swinir_mri',paths['adapted'])
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.SwinIR(**config)
