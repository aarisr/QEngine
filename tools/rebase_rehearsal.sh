#!/usr/bin/env bash
# Rehearse the next upstream rebase of the QEngine fork without touching the working tree.
#
# Usage: tools/rebase_rehearsal.sh <new-upstream-ref> [report-file]
#
# Replays the fork series (REBASE_BASE..REBASE_TOP, default v1.6.2..origin/al0/r7) in a
# throwaway worktree checked out at <new-upstream-ref>, and reports per patch:
#   clean     the cherry-pick applied
#   conflict  the cherry-pick stopped: files and conflict hunks are listed, then aborted
#   empty     the change is already in the new upstream
# After the replay it compiles and runs the tree's CPU unit tests (the no-GPU ctest targets
# of CMakeLists.txt) and ranks patches and files by rebase cost.

set -eu

BASE="${REBASE_BASE:-v1.6.2}"
TOP="${REBASE_TOP:-origin/al0/r7}"
NEW_UP="${1:?usage: rebase_rehearsal.sh <new-upstream-ref> [report-file]}"
REPORT="${2:-$(git rev-parse --show-toplevel)/rebase_rehearsal_report.md}"

REPO="$(git rev-parse --show-toplevel)"
NEW="$(git rev-parse --verify "$NEW_UP^{commit}")"
BASEC="$(git rev-parse --verify "$BASE^{commit}")"
TOPC="$(git rev-parse --verify "$TOP^{commit}")"

mapfile -t SERIES < <(git rev-list --reverse "$BASEC..$TOPC")
[ "${#SERIES[@]}" -gt 0 ] || { echo "no patches in $BASE..$TOP" >&2; exit 1; }

WORK="$(mktemp -d)"
git worktree add --detach -q "$WORK" "$NEW"
trap 'git -C "$REPO" worktree remove --force "$WORK" >/dev/null 2>&1 || true; rm -rf "$WORK"' EXIT

log() { printf '%s\n' "$*" >>"$REPORT"; }
: >"$REPORT"

log "# Rebase rehearsal"
log
log "- new upstream: \`$NEW_UP\` ($NEW)"
log "- series: \`$BASE\`..$TOP ($BASEC..$TOPC), ${#SERIES[@]} patches"
log
log "| # | patch | status | conflict files | conflict hunks | files | +/- lines |"
log "|---|-------|--------|----------------|----------------|-------|-----------|"

declare -a SHA SUBJ ST CF CH NF LN ERR
n=0
for c in "${SERIES[@]}"; do
  n=$((n + 1))
  SHA[n]="${c:0:7}"
  SUBJ[n]="$(git log -1 --format='%s' "$c")"
  numstat="$(git show --numstat --format='' "$c")"
  NF[n]="$(printf '%s\n' "$numstat" | grep -c '^[0-9-]' || true)"
  read -r a b <<<"$(awk -F'\t' '{p += $1; m += $2} END {print p + 0, m + 0}' <<<"$numstat")"
  LN[n]="$a/$b"

  if git -C "$WORK" cherry-pick "$c" >"$WORK/.cp" 2>&1; then
    st=clean; cf=-; ch=-
  else
    U="$(git -C "$WORK" diff --name-only --diff-filter=U || true)"
    if [ -n "$U" ]; then
      st=conflict
      cf="$(printf '%s\n' "$U" | tr '\n' ' ' | sed 's/ $//')"
      ch=0
      while IFS= read -r f; do
        [ -f "$WORK/$f" ] && ch=$((ch + $(grep -c '^<<<<<<<' "$WORK/$f" || true)))
      done <<<"$U"
    elif [ -n "$(git -C "$WORK" rev-parse -q --verify CHERRY_PICK_HEAD || true)" ]; then
      st=empty; cf=-; ch=-
    else
      st=error; cf=-; ch=-; ERR[n]="$(head -1 "$WORK/.cp" 2>/dev/null | cut -c1-100)"
    fi
    git -C "$WORK" cherry-pick --abort 2>/dev/null || git -C "$WORK" reset --hard -q
  fi

  ST[n]="$st"; CF[n]="$cf"; CH[n]="$ch"
  log "| $n | \`${SHA[n]}\` ${SUBJ[n]} | $st | $cf | $ch | ${NF[n]} | ${LN[n]} |"
done

n_clean=0; n_conf=0; n_empty=0; n_err=0; n_conf_files=0; n_conf_hunks=0
for k in $(seq 1 "$n"); do
  case ${ST[k]} in
    clean) n_clean=$((n_clean + 1)) ;;
    conflict)
      n_conf=$((n_conf + 1))
      nf=$(printf '%s' "${CF[k]}" | wc -w); chh=${CH[k]}
      n_conf_files=$((n_conf_files + nf)); n_conf_hunks=$((n_conf_hunks + chh)) ;;
    empty) n_empty=$((n_empty + 1)) ;;
    *) n_err=$((n_err + 1)) ;;
  esac
done

log
log "## Summary"
log
log "- clean: $n_clean / $n  conflict: $n_conf ($n_conf_files files, $n_conf_hunks hunks)  empty: $n_empty  error: $n_err"
for k in $(seq 1 "$n"); do
  if [ "${ST[k]}" = error ]; then log "- error in \`${SHA[k]}\`: ${ERR[k]}"; fi
done

# --- CPU checks: the no-GPU ctest targets of the rehearsed tree's CMakeLists.txt --------
log
log "## CPU checks"
log
if [ ! -f "$WORK/CMakeLists.txt" ] || ! command -v g++ >/dev/null; then
  log "- skipped (CMakeLists.txt or g++ missing)"
else
  tests="$(sed -n 's/^foreach(t \([^)]*\)).*/\1/p' "$WORK/CMakeLists.txt" | head -1)"
  tests="$tests $(grep -oE 'add_executable\([A-Za-z0-9_]+ tests/[A-Za-z0-9_]+\.cpp\)' "$WORK/CMakeLists.txt" \
    | sed -E 's/^add_executable\(([A-Za-z0-9_]+).*/\1/' || true)"
  tests="$(printf '%s\n' $tests | sort -u | grep -v '^$' | grep -v '_bench$' || true)"
  bld="$WORK/.rehearsal-build"; mkdir -p "$bld"
  n_ok=0; n_bfail=0; n_rfail=0; n_skip=0
  for t in $tests; do
    [ -f "$WORK/tests/$t.cpp" ] || { n_skip=$((n_skip + 1)); continue; }
    if ! g++ -O1 -std=c++20 -I"$WORK/src" "$WORK/tests/$t.cpp" -pthread -o "$bld/$t" 2>"$bld/$t.log"; then
      # CMake's load_drop_unit compiles src/safetensors.cpp alongside; retry once with it
      if g++ -O1 -std=c++20 -I"$WORK/src" "$WORK/tests/$t.cpp" "$WORK/src/safetensors.cpp" -pthread -o "$bld/$t" 2>>"$bld/$t.log"; then :; else
        n_bfail=$((n_bfail + 1)); log "- $t: **build failed** ($(head -1 "$bld/$t.log" | cut -c1-120))"
        continue
      fi
    fi
    if (cd "$WORK" && timeout 300 "$bld/$t") >>"$bld/$t.log" 2>&1; then
      n_ok=$((n_ok + 1))
    else
      n_rfail=$((n_rfail + 1)); log "- $t: **run failed** ($(tail -1 "$bld/$t.log" | cut -c1-120))"
    fi
  done
  log "- passed: $n_ok  run failed: $n_rfail  build failed: $n_bfail  absent (skipped, as CMake does): $n_skip"
fi

# --- rebase cost: this run's conflicts first, then the static churn of the series -------
# patch score = 1000 * conflict hunks + 100 * conflict files + files touched (+/- lines shown)
log
log "## Patch cost ranking"
log
order="$(for k in $(seq 1 "$n"); do
  cf=${CF[k]}; ch=${CH[k]}
  [ "$cf" = "-" ] && cf=0 || cf=$(printf '%s\n' "$cf" | wc -w)
  [ "$ch" = "-" ] && ch=0
  printf '%d\t%d\t%s\n' $((ch * 1000 + cf * 100 + NF[k])) "$k" "${SHA[k]}"
  done | sort -t$'\t' -k1,1rn | cut -f2)"
rank=0
for k in $order; do
  rank=$((rank + 1))
  cf=${CF[k]}; [ "$cf" = "-" ] && cf="-"
  ch=${CH[k]}; [ "$ch" = "-" ] && ch="-"
  log "| $rank | \`${SHA[k]}\` ${SUBJ[k]} | ${ST[k]} | $cf | $ch | ${NF[k]} | ${LN[k]} |"
done

# per-file churn across the whole series: patches touching it, lines changed
log
log "## File cost ranking (churn across the series)"
log
log "| file | patches | +/- lines |"
log "|------|---------|-----------|"
filetab="$(git rev-list "$BASEC..$TOPC" | while read -r c; do git show --numstat --format='' "$c"; done \
  | awk -F'\t' '{p[$3]++; l[$3] += ($1 == "-" ? 0 : $1) + $2} END {for (f in p) printf "%d\t%s\t%d\n", l[f], f, p[f]}' \
  | sort -k1,1rn -k3,3rn | head -25 \
  | awk -F'\t' '{ printf "| %s | %d | %d |\n", $2, $3, $1 }')"
log "$filetab"

log
log "_Rehearsed with: $(git --version) / $(g++ --version 2>/dev/null | head -1 || true)_"
log "_Per-patch detail: see the table above; conflict files are listed per patch._"
echo
cat "$REPORT"
