"""Execute native GEMMs from all three installed wheels on an allocated PPU."""

import importlib
import json
from pathlib import Path
import sys

import torch


root = Path(sys.argv[1]).resolve(strict=True)
shape = 128
indices = torch.arange(shape * shape, dtype=torch.int32).reshape(shape, shape)
host_a = (indices % 5 - 2).bfloat16()
host_b = (indices % 7 - 3).bfloat16()
expected = (host_a.float() @ host_b.float().T).bfloat16()
a, b = host_a.cuda(), host_b.cuda()
modules = [importlib.import_module(name) for name in ('deep_gemm', 'deep_gemm_mega', 'deep_gemm_qwen_mega')]
receipts = []
for module in modules:
    path = Path(module.__file__).resolve(strict=True)
    assert path.is_relative_to(root), path
    gemm = getattr(module, 'bf16_gemm_nt', None)
    if gemm is None:
        gemm = module.gemm_bf16_bf16_bf16_nt
    out = torch.empty((shape, shape), device=a.device, dtype=torch.bfloat16)
    gemm(a, b, out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    receipts.append(dict(package=module.__name__, path=str(path), rows=shape, exact=True))
print(json.dumps(dict(device=torch.cuda.get_device_name(0), gemm_receipts=receipts), indent=2))
