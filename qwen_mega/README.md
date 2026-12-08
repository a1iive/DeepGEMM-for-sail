# Qwen MegaMoE wheel for PPU

`deep-gemm-qwen-mega` packages the T-HEAD W4A4 MegaMoE backend that RTP-LLM uses for the Qwen3.8-Flash-Next MXFP4/FP8 checkpoint. It imports as `deep_gemm_qwen_mega` and uses its own `_qwen_mega_C` extension and JIT cache. The default cache is `~/.deep_gemm_qwen_mega`. Use `DG_QWEN_MEGA_JIT_CACHE_DIR` to set its location explicitly.

## Build

Use Linux x86-64, Python 3.12, PPU SDK 2.2.0, and the RTP-compatible PyTorch 2.11 CUDA-ABI build. The active Python environment needs setuptools, setuptools-scm, wheel, and the SDK-compatible compiler toolchain.

```sh
PPU_SDK=/usr/local/PPU_SDK PYTHON_BIN=python3.12 bash qwen_mega/build-wheel.sh /path/to/dist
```

The build stages the T-HEAD `1.1.0+v1.1.0` commit `0f9756f27305e97c0f4794f27ac2f2f19155b059` and its pinned Actlize and fmt submodules. `torch-abi.patch` and `cuda_torch_bridge.hpp` bridge the host-side Torch API to the SDK. `prepare-source.py` assigns a separate distribution, Python module, extension entry point, and cache directory while retaining the upstream device kernel sources. It also preserves the upstream and third-party license files in the wheel.

## Verify

Install this wheel, `deep-gemm` and `deep-gemm-mega` together into an isolated directory using the corresponding versions in the RTP-LLM PPU dependency lock. Use the same Python and SDK environment when running the checks.

```sh
python -P qwen_mega/check-coexistence.py /path/to/install-site
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/path/to/install-site \
  python -P qwen_mega/check-installed-kernels.py /path/to/install-site
```

The first check covers all six import orders, independent file ownership, and both MegaMoE native workspace interfaces. The second runs a BF16 GEMM from each installed package on the same PPU and checks the outputs against a CPU reference. For RTP integration, the M890P TP4/EP4 checks cover eager Prefill B1/B2 and Decode graph capture and replay with the `qwen_mxfp4_mega_ppu` strategy.
