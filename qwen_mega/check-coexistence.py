"""Check the three actual wheel installs and native APIs in every import order."""

import itertools
import json
import os
from pathlib import Path
import subprocess
import sys


DISTRIBUTIONS = {
    'deep-gemm': ('deep_gemm', 'deep_gemm_cpp'),
    'deep-gemm-mega': ('deep_gemm_mega', 'deep_gemm_mega_cpp'),
    'deep-gemm-qwen-mega': ('deep_gemm_qwen_mega', '_qwen_mega_C'),
}


def check_order(root, order):
    import importlib
    from importlib import metadata

    modules = {}
    owned = {}
    prefix = root.resolve(strict=True)
    imports = []
    for distribution in order:
        package, extension = DISTRIBUTIONS[distribution]
        meta = metadata.distribution(distribution)
        assert Path(meta.locate_file('')).resolve() == prefix, (distribution, meta.locate_file(''))
        record = {Path(meta.locate_file(row)).resolve() for row in meta.files}
        assert record and all(p.is_relative_to(prefix) and p.is_file() for p in record), distribution
        for p in record:
            assert p not in owned, (p, owned.get(p), distribution)
            owned[p] = distribution
        module = importlib.import_module(package)
        native = importlib.import_module(f'{package}.{extension}')
        locations = [Path(m.__file__).resolve() for m in (module, native)]
        assert all(p in record for p in locations), (distribution, locations)
        modules[distribution] = (module, native)
        imports.append(dict(distribution=distribution, version=meta.version,
                            package=str(locations[0]), native=str(locations[1]),
                            record_files=len(record)))

    official, _ = modules['deep-gemm']
    deepseek, deepseek_native = modules['deep-gemm-mega']
    qwen, qwen_native = modules['deep-gemm-qwen-mega']
    assert any(callable(getattr(official, name, None)) for name in ('bf16_gemm_nt', 'gemm_bf16_bf16_bf16_nt'))
    assert deepseek.mega._C is deepseek_native
    assert qwen.mega._C is qwen_native
    assert callable(qwen.preprocess_mxfp4_weight_for_act_and_quant_fusing)
    assert callable(qwen.preprocess_mxfp4_scales)
    assert callable(qwen.mega_moe_pre_dispatch)
    assert callable(qwen.fp4_fp4_mega_moe)
    ds_bytes, ds_slice = deepseek_native.get_symm_buffer_size_for_mega_moe(8, 256, 128, 6, 4096, 2048, 'fp4xfp4', 'swiglu', 0)
    qw_bytes, qw_slice = qwen_native.get_symm_buffer_size_for_mega_moe(4, 512, 128, 10, 2560, 640, 'fp4xfp4', 'swiglu', 0)
    assert ds_bytes > 0 and qw_bytes == 16276992 and callable(ds_slice) and callable(qw_slice)
    assert (Path(deepseek.__file__).parent / 'configs/dsv4_flash_bm64/ZW-M890P_fp4_megamoe.lut').is_file()
    for kind in ('sparse', 'signal'):
        assert (Path(deepseek.__file__).parent / f'lib/lib{kind}_gin.so').is_file()

    other_modes = {name: api.get_compile_mode() for name, (api, _) in modules.items()
                   if name != 'deep-gemm-qwen-mega' and callable(getattr(api, 'get_compile_mode', None))}
    saved = qwen.get_compile_mode()
    qwen.set_compile_mode(1)
    try:
        assert qwen.get_compile_mode() == 1
        assert all(modules[name][0].get_compile_mode() == mode for name, mode in other_modes.items())
    finally:
        qwen.set_compile_mode(saved)
    print(json.dumps(dict(order=order, imports=imports, deepseek_workspace_bytes=ds_bytes,
                          qwen_workspace_bytes=qw_bytes,
                          independent_compile_mode={name: str(mode) for name, mode in other_modes.items()})))


def main():
    root = Path(sys.argv[1]).resolve(strict=True)
    if len(sys.argv) > 2:
        check_order(root, sys.argv[2:])
        return
    env = dict(os.environ, PYTHONPATH=str(root), CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    rows = []
    for order in itertools.permutations(DISTRIBUTIONS):
        result = subprocess.run([sys.executable, '-P', str(Path(__file__).resolve()), str(root), *order],
                                cwd=root.parent, env=env, check=True, text=True, stdout=subprocess.PIPE)
        rows.append(json.loads(result.stdout.splitlines()[-1]))
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
