#!/usr/bin/env bash
set -euo pipefail

usage() { echo "Usage: $0 [--base REF] [--all]"; exit "${1:-0}"; }
base=upstream/main
all=0
while (($#)); do
  case $1 in
    --base) (($# >= 2)) || usage 2; base=$2; shift 2 ;;
    --all) all=1; shift ;;
    -h|--help) usage ;;
    *) usage 2 ;;
  esac
done
root=$(cd "$(dirname "$0")/.." && pwd)
command -v docker >/dev/null || { echo 'docker is required' >&2; exit 2; }
image=nvidia/cuda:13.1.1-devel-ubuntu24.04
units=$(mktemp)
gen=$(mktemp -d)
trap 'rm -f "$units"; rm -rf "$gen"' EXIT
printf '#define QE_BUILD_ID "buildcheck"\n' >"$gen/qe_build_id.h"
if ((all)); then
  { find "$root/src/kernels" -type f -name '*.cu'; printf '%s\n' "$root/src/capi.cpp" "$root/src/config.cpp" "$root/src/safetensors.cpp" "$root/src/model.cpp" "$root/src/dflash.cpp" "$root/src/engine.cpp" "$root/src/build_id.cpp"; } | sort -u >"$units"
else
  # A bad --base ref used to fail inside the diff below and leave an empty unit list that exited 0.
  git -C "$root" rev-parse --verify --quiet "$base" >/dev/null || { echo "bad --base ref: $base" >&2; exit 2; }
  changed=$(git -C "$root" diff --name-only "$base"...HEAD; git -C "$root" diff --name-only)
  while IFS= read -r file; do
    [[ -n $file ]] || continue
    case $file in
      src/*.cpp|src/*.cu|tests/*.cpp) printf '%s\n' "$root/$file" >>"$units" ;;
      *.h|*.hpp|*.cuh|*.inc)
        # Compile translation units that directly include the changed header.
        while IFS= read -r source; do
          grep -Fq "$(basename "$file")" "$source" && printf '%s\n' "$source" >>"$units" || true
        done < <(find "$root/src" "$root/tests" -type f \( -name '*.cpp' -o -name '*.cu' \))
        ;;
    esac
  done <<<"$changed"
fi
sort -u -o "$units" "$units"
[[ -s $units ]] || { echo "No affected translation units for $base"; exit 0; }
failed=0
while IFS= read -r source; do
  rel=${source#"$root/"}
  case $source in
    *.cpp) compiler=g++; args=(-std=c++20 -march=znver3 -fsyntax-only -I/r/src -I/r/src/kernels -I/r/src/gptoss -I/usr/local/cuda/include -I/gen -DQE_CUDA_ARCHS=\"86\" -DQE_GEMM_KERNEL_SET_HASH=\"buildcheck\" -DQE_GEMM_V1_LEGACY_KERNEL_SET_HASH=\"buildcheck\") ;;
    *.cu) compiler=nvcc; args=(-std=c++20 -arch=sm_86 --use_fast_math -lineinfo --expt-relaxed-constexpr --extra-device-vectorization -Xptxas -warn-spills -I/r/src -I/r/src/kernels -I/r/src/flash -I/r/src/glm -I/gen -Xcompiler=-march=znver3 -DQE_CUDA_ARCHS=\"86\" -DQE_GEMM_KERNEL_SET_HASH=\"buildcheck\" -DQE_GEMM_V1_LEGACY_KERNEL_SET_HASH=\"buildcheck\" -c -o /tmp/buildcheck.o) ;;
  esac
  if [[ $rel == src/glm/glm_cpu_isa.cpp ]]; then
    for isa in 1 0; do
      echo "Checking $rel (GLM_ISA_AVX512=$isa)"
      if ! docker run --rm --network=none --cpus=8 --memory=16g -v "$root:/r:ro" -v "$gen:/gen:ro" "$image" \
          g++ -std=c++20 -march=znver3 -O3 -mtune=znver4 -fsyntax-only -I/r/src -I/usr/local/cuda/include -I/gen \
          -DGLM_ISA_AVX512="$isa" /r/"$rel"; then failed=1; fi
    done
    continue
  fi
  echo "Checking $rel"
  if ! docker run --rm --network=none --cpus=8 --memory=16g -v "$root:/r:ro" -v "$gen:/gen:ro" "$image" \
      "$compiler" "${args[@]}" "/r/$rel"; then failed=1; fi
done <"$units"
exit "$failed"
