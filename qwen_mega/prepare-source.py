"""Isolate the pinned T-HEAD DeepGEMM source in a fresh build checkout."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path


COMMIT = "0f9756f27305e97c0f4794f27ac2f2f19155b059"
PACKAGE = "deep_gemm_qwen_mega"
DISTRIBUTION = "deep-gemm-qwen-mega"
EXTENSION = "_qwen_mega_C"
VERSION = "0.1.0+ppu2.2.0.torch2.11.cu130.0f9756f"
BRIDGE_SHA256 = "6d6801ac174d12fd9b8131e77989010c5bc5c77df75d501890ecb36ed63f91c5"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Source differed from the pinned revision at {old!r}")
    return text.replace(old, new)


def change(path, old, new):
    path.write_text(replace_once(path.read_text(), old, new))


def isolate_setup(path):
    text = path.read_text()
    text = text.replace("/deep_gemm/include", f"/{PACKAGE}/include")
    text = text.replace("'deep_gemm/include'", f"'{PACKAGE}/include'")
    text = text.replace("'deep_gemm', 'envs.py'", f"'{PACKAGE}', 'envs.py'")
    text = replace_once(text, "CppExtension(name='deep_gemm._C',",
                        f"CppExtension(name='{PACKAGE}.{EXTENSION}',")
    text = replace_once(text, "name='deep_gemm',", f"name='{DISTRIBUTION}',")
    text = replace_once(text, "    package_version = get_package_version(ppu_sdk_version)",
                        f"    get_package_version(ppu_sdk_version)\n    package_version = '{VERSION}'")
    text = replace_once(text, "packages=find_packages('.'),",
                        f"packages=find_packages(include=['{PACKAGE}', '{PACKAGE}.*']),\n"
                        "        license_files=['LICENSE'],")
    text = replace_once(text, "            'deep_gemm': [", f"            '{PACKAGE}': [")
    text = replace_once(text, "                'deep_gemm_tuner/configs/*',",
                        "                'deep_gemm_tuner/configs/*',\n                'licenses/*',")
    text = replace_once(text, '    extra_cxx_args = ["-O3", "-std=c++17", "-DUSE_HGGC"]',
                        '    extra_cxx_args = ["-O3", "-std=c++17", "-DUSE_HGGC", "-fvisibility=hidden", "-fno-gnu-unique"]')
    text = replace_once(text, "                        extra_compile_args={",
                        '                        extra_link_args=["-Wl,--version-script=" + os.path.join(current_dir, "csrc/qwen_mega_exports.map")],\n'
                        "                        extra_compile_args={")
    path.write_text(text)


def isolate_python(source):
    package = source / "deep_gemm"
    package.rename(source / PACKAGE)
    for path in sorted((source / PACKAGE).rglob("*.py")):
        original = path.read_text()
        text = re.sub(r"(?m)^(\s*from \.+)_C(?= import\b)", rf"\g<1>{EXTENSION}", original)
        text = re.sub(r"(?m)^(\s*from \.+ import )_C\s*$", rf"\g<1>{EXTENSION} as _C", text)
        text = re.sub(r"(?m)^(\s*from )deep_gemm(?=[. ])", rf"\g<1>{PACKAGE}", text)
        text = re.sub(r"(?m)^(\s*import )deep_gemm$", rf"\g<1>{PACKAGE} as deep_gemm", text)
        if text != original:
            compile(text, str(path), "exec")
            path.write_text(text)


def isolate_native(source):
    # Local pybind registrations allow the same C++ types in the other wheels.
    for rel, binding in (
        ("apis/activation.hpp", '(m, "ActivationMode")'),
        ("apis/activation.hpp", '(m, "QuantMode")'),
        ("apis/layout.hpp", '(m, "PreprocessMode")'),
        ("apis/epilogue_class.hpp", '(submodule, "Epilogue")'),
    ):
        change(source / "csrc" / rel, binding, binding[:-1] + ", pybind11::module_local())")
    (source / "csrc/qwen_mega_exports.map").write_text(
        "{\n  global: PyInit__qwen_mega_C;\n  local: *;\n};\n"
    )
    cache = source / "csrc/jit/compiler.hpp"
    change(cache, '/ ".deep_gemm";', f'/ ".{PACKAGE}";')
    change(cache, 'get_env<std::string>("DG_JIT_CACHE_DIR")',
           'get_env<std::string>("DG_QWEN_MEGA_JIT_CACHE_DIR")')


def copy_licenses(source):
    output = source / PACKAGE / "licenses"
    output.mkdir()
    for name in ("actlize_v1.0.0", "fmt"):
        root = source / "third-party" / name
        files = [p for p in root.iterdir() if p.is_file() and p.name.upper().startswith(("LICENSE", "NOTICE", "COPYING"))]
        if not files:
            raise ValueError(f"Missing licensing files for {name}")
        for path in files:
            shutil.copyfile(path, output / f"{name}-{path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Fresh checkout with the verified Torch ABI bridge")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    bridge = source / "csrc/rtp_cuda_torch_bridge.hpp"
    assert commit == COMMIT, commit
    assert hashlib.sha256(bridge.read_bytes()).hexdigest() == BRIDGE_SHA256, bridge
    isolate_setup(source / "setup.py")
    isolate_python(source)
    isolate_native(source)
    copy_licenses(source)
    print(json.dumps(dict(source_commit=commit, host_abi_bridge_sha256=BRIDGE_SHA256,
                          distribution=DISTRIBUTION, package=PACKAGE, extension=EXTENSION,
                          version=VERSION)))


if __name__ == "__main__":
    main()
