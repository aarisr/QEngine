#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 --write-baseline FILE | --baseline FILE | --compare-files BASE CURRENT"
  exit "${1:-0}"
}
[[ $# -gt 0 ]] || usage 2
mode=$1; shift
if [[ $mode == --compare-files ]]; then
  [[ $# == 2 ]] || usage 2
  base=$1 current=$2
elif [[ $mode == --baseline || $mode == --write-baseline ]]; then
  [[ $# == 1 ]] || usage 2
  baseline=$1
else
  usage 2
fi

compare() {
  awk -F '\t' '
    NR==FNR { if (FNR==1) next; b[$1]=$2 FS $3 FS $4 FS $5; next }
    FNR==1 { next }
    {
      if (!($1 in b)) { print "new kernel: " $1; next }
      split(b[$1], old, FS)
      bad=0
      for (i=2; i<=5; i++) if (($i+0) > (old[i-1]+0)) bad=1
      if (bad) { print "regression: " $1 " registers=" $2 " stack=" $3 " spill_store=" $4 " spill_load=" $5; failed=1 }
    }
    END { exit failed }
  ' "$1" "$2"
}

if [[ $mode == --compare-files ]]; then
  compare "$base" "$current"
  exit $?
fi
command -v docker >/dev/null || { echo 'docker is required' >&2; exit 2; }
root=$(cd "$(dirname "$0")/.." && pwd)
image=nvidia/cuda:13.1.1-devel-ubuntu24.04
metrics=$(mktemp)
gen=$(mktemp -d)
trap 'rm -f "$metrics"; rm -rf "$gen"' EXIT
printf '#define QE_BUILD_ID "buildcheck"\n' >"$gen/qe_build_id.h"
printf 'kernel\tregisters\tstack\tspill_store\tspill_load\n' >"$metrics"
while IFS= read -r cu; do
  if ! result=$(docker run --rm --network=none --cpus=8 --memory=16g -v "$root:/r:ro" -v "$gen:/gen:ro" "$image" bash -lc \
    "nvcc -std=c++20 -arch=sm_86 --use_fast_math -lineinfo --expt-relaxed-constexpr --extra-device-vectorization -I/r/src -I/gen -DQE_CUDA_ARCHS=\\\"86\\\" -DQE_GEMM_KERNEL_SET_HASH=\\\"buildcheck\\\" -DQE_GEMM_V1_LEGACY_KERNEL_SET_HASH=\\\"buildcheck\\\" -Xptxas=-v -Xptxas=-warn-spills -c /r/$cu -o /tmp/kernel.o 2>&1"); then
    printf '%s\n' "$result" >&2
    exit 1
  fi
  if [[ -z $result || $result != *"ptxas info"* ]]; then printf '%s\n' "$result" >&2; exit 1; fi
  printf '%s\n' "$result" | awk -v file="$cu" '
    /ptxas info.*Function properties/ { fn=$0; sub(/^.*Function properties for /,"",fn); sub(/:.*/,"",fn) }
    /bytes stack frame/ { stack=$1 }
    /bytes spill stores/ { stores=$5; loads=$9 }
    /Used [0-9]+ registers/ {
      split($0, used, "Used "); split(used[2], fields, " ")
      print file "::" fn "\t" fields[1] "\t" stack "\t" stores "\t" loads
    }
  ' >>"$metrics"
done < <(find "$root/src" -type f -name '*.cu' | sed "s|$root/||" | sort)
if [[ $mode == --write-baseline ]]; then cp "$metrics" "$baseline"; else compare "$baseline" "$metrics"; fi
