#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# A regression in any tracked metric must make the comparison fail.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf 'kernel\tregisters\tstack\tspill_store\tspill_load\nsample_kernel\t32\t0\t0\t0\n' >"$tmp/base"
printf 'kernel\tregisters\tstack\tspill_store\tspill_load\nsample_kernel\t33\t0\t0\t0\n' >"$tmp/current"
if "$root/tools/ptxas_diff.sh" --compare-files "$tmp/base" "$tmp/current"; then
  echo 'expected register regression to fail' >&2
  exit 1
fi
