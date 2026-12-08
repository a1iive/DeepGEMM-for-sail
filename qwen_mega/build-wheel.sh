#!/usr/bin/env bash
set -euo pipefail

recipe=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname -- "$recipe")
revision=0f9756f27305e97c0f4794f27ac2f2f19155b059
python=${PYTHON_BIN:-python3}
dist=${1:-"$root/dist"}
: "${PPU_SDK:?Set PPU_SDK to the PPU SDK 2.2.0 root}"
export PPU_SDK=$(cd -- "$PPU_SDK" && pwd)
export CUDA_HOME=${CUDA_HOME:-"$PPU_SDK/CUDA_SDK"}
export PATH="$PPU_SDK/bin:$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=""
test -x "$PPU_SDK/bin/hgcc"
cuda_headers="$CUDA_HOME/targets/x86_64-linux/include"
test -f "$cuda_headers/cuda_runtime_api.h"

sdk_version=$(printf 'PPU_VERSION __HGGCCC_VER_MAJOR__ __HGGCCC_VER_MINOR__ __HGGCCC_VER_BUILD__\n' \
  | "$PPU_SDK/bin/hgcc" -E -x cu /dev/stdin -o /dev/stdout | awk '$1 == "PPU_VERSION" {print $2 "." $3 "." $4}')
if [[ "$sdk_version" != 2.2.0 ]]; then
    printf 'Expected PPU SDK 2.2.0, found %s\n' "$sdk_version" >&2
    exit 1
fi
"$python" - <<'PY'
import platform
import sys
import torch
import setuptools_scm
import wheel

assert (platform.system(), platform.machine()) == ("Linux", "x86_64")
assert sys.version_info[:2] == (3, 12)
assert torch.__version__.split("+")[0].startswith("2.11.")
assert torch.version.cuda == "13.0"
assert torch.compiled_with_cxx11_abi()
PY

mkdir -p -- "$dist"
dist=$(cd -- "$dist" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/qwen-mega-wheel.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
source="$work/source"
git clone --quiet --shared --no-checkout "$root" "$source"
git -C "$source" checkout --quiet --detach "$revision"
git -C "$source" submodule update --init --depth 1 --recursive --checkout

git -C "$source" apply --check "$recipe/torch-abi.patch"
git -C "$source" apply "$recipe/torch-abi.patch"
cp -- "$recipe/cuda_torch_bridge.hpp" "$source/csrc/rtp_cuda_torch_bridge.hpp"
"$python" "$recipe/prepare-source.py" "$source"

export MAX_JOBS=${MAX_JOBS:-2}
export CPLUS_INCLUDE_PATH="$source/csrc:$cuda_headers${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
unset DG_JIT_CACHE_DIR DG_QWEN_MEGA_JIT_CACHE_DIR DG_JIT_PRINT_COMPILER_COMMAND DG_JIT_DISABLE_SHORTCUT_CACHE
cd -- "$source"
"$python" setup.py bdist_wheel --dist-dir "$work/dist"
shopt -s nullglob
wheels=("$work/dist"/deep_gemm_qwen_mega-*.whl)
test "${#wheels[@]}" -eq 1
wheel="${wheels[0]}"
target="$dist/${wheel##*/}"
if [[ -e "$target" ]]; then
    cmp -- "$wheel" "$target"
else
    cp -- "$wheel" "$target"
fi
sha256sum -- "$target"
