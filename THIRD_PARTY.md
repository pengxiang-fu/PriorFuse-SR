# Third-party source

## SwinIR

- Upstream: https://github.com/JingyunLiang/SwinIR
- Pinned commit: `6545850fbf8df298df73d81f3e8cba638787c8bd`
- License: Apache-2.0, retained in `third_party/SwinIR/LICENSE`.
- `models/network_swinir.py` retains the original upstream source.
- `models/network_swinir_torch.py` only changes the import of `DropPath`, `to_2tuple`, and `trunc_normal_` to equivalent local helpers in `priorfuse/swinir_compat.py`.
- The MRI configuration uses a single-channel, same-grid restoration head. This is not the original RGB SR benchmark configuration.

`tests/test_swinir_baseline.py` checks the dependency-only source change and retained license.

## VDSR

`priorfuse/classic_baseline.py` independently implements the 20-layer architecture described by Kim et al., *Accurate Image Super-Resolution Using Very Deep Convolutional Networks*, CVPR 2016. MRI training uses Adam/L1/warmup, rather than claiming the original SGD/MSE setup.
