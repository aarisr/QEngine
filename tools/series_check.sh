#!/usr/bin/env bash
# Check a patch series commit by commit, without a GPU and without network access.
#
#   tools/series_check.sh [--self-test] [BASE [TIP]]      (default: upstream/main al0/main)
#
# For every commit in BASE..TIP:
#   applies  does it cherry-pick alone onto BASE? "yes*" = the only conflict is the patch ledger
#            (AL0-PATCHES.md, which BASE does not have); the ledger is dropped from that tree.
#   alone    do the translation units it touches (directly or through an include) compile on BASE + commit?
#   series   do all translation units compile at that commit of the series?
#   py       does python3 -m py_compile pass for every .py (server/, tests/) at that commit?
# Compile only: g++ -fsyntax-only for .cpp, nvcc -c for .cu, py_compile (syntax only) for .py. Nothing is linked or run.
# A unit that already fails on BASE is reported as a harness problem and not counted against a patch.
#
# --self-test runs the negative controls instead: deliberately broken copies of TIP and a conflicting commit
# must be reported as failing.
#
# Work files go to <git dir>/series-check. Environment: JOBS (default 8), IMAGE, UNIT_TIMEOUT (seconds, 900).
# Exit status: 0 = ran (the table says what failed), 1 = self-test failed, 2 = harness problem.
set -euo pipefail

IMAGE=${IMAGE:-nvidia/cuda:13.1.1-devel-ubuntu24.04}
JOBS=${JOBS:-8}
UNIT_TIMEOUT=${UNIT_TIMEOUT:-900}
LEDGER=AL0-PATCHES.md

self_test=0
if [ "${1:-}" = --self-test ]; then self_test=1; shift; fi
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
BASE=$(git rev-parse --verify "${1:-upstream/main}^{commit}")
TIP=$(git rev-parse --verify "${2:-al0/main}^{commit}" 2>/dev/null || git rev-parse --verify "origin/${2:-al0/main}^{commit}")
GITDIR=$(git rev-parse --absolute-git-dir)
case $GITDIR in "$ROOT"/*) ;; *) echo "the git directory must be inside the clone" >&2; exit 2 ;; esac
WORK=$GITDIR/series-check/$([ $self_test = 1 ] && echo selftest || echo run)
rm -rf "$WORK"
mkdir -p "$WORK/trees"
: >"$WORK/trees.list"

export_tree() { # NAME TREEISH
    [ -d "$WORK/trees/$1" ] && return 0
    mkdir -p "$WORK/trees/$1"
    git archive "$2" | tar -x -C "$WORK/trees/$1"
    echo "$1" >>"$WORK/trees.list"
}

# apply_alone COMMIT ONTO -> sets APPLIES (yes | yes* | no | empty), ALONE_TREE, CONFLICTS
apply_alone() {
    local c=$1 onto=$2 out rc=0
    ALONE_TREE='' CONFLICTS=''
    if git diff --quiet "$c^" "$c"; then APPLIES=empty; return; fi
    out=$(git merge-tree --write-tree --name-only --no-messages --merge-base="$c^" "$onto" "$c") || rc=$?
    [ $rc -le 1 ] || { echo "git merge-tree failed on $c" >&2; exit 2; }
    ALONE_TREE=$(head -n1 <<<"$out")
    if [ $rc = 0 ]; then APPLIES=yes; return; fi
    CONFLICTS=$(tail -n +2 <<<"$out" | sort -u | tr '\n' ' ')
    if [ "$CONFLICTS" = "$LEDGER " ]; then APPLIES='yes*'; else APPLIES=no ALONE_TREE=''; fi
}

# ---------------------------------------------------------------- runs inside the container
cat >"$WORK/compile.sh" <<'INNER'
#!/usr/bin/env bash
# compile.sh one "UNIT VARIANT": that unit in every tree; results are reused while its include closure is unchanged
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
read -r unit variant <<<"$2"
id=$(echo "$unit.$variant" | tr / _)
out=/tmp/out/$id
memo=/tmp/memo/$id
mkdir -p "$memo"
: >"$out"
n=0
while read -r tree; do
    t=$here/trees/$tree
    [ -f "$t/$unit" ] || continue
    inc="-I$t/src -I/tmp/gen"
    defs="-DNDEBUG -DQE_CUDA_ARCHS='\"86\"' -DQE_GEMM_KERNEL_SET_HASH='\"check\"' -DQE_GEMM_V1_LEGACY_KERNEL_SET_HASH='\"legacy\"'"
    case $unit in
        src/glm/*) defs="$defs -DGLM_SRC_DIR='\"/src\"'" ;;
        tests/gptoss_*) inc="$inc -I$t/src/gptoss" ;;   # include path from the build line in the test
    esac
    case $unit in
        *.cu)
            fast='--use_fast_math'
            case $unit in src/dsv4/*|src/gptoss/*|src/inkling/*) fast='' ;; esac   # their build.sh: IEEE math
            cc="nvcc -std=c++20 $inc $fast --expt-relaxed-constexpr -arch=sm_86 $defs"
            dep="$cc -M $t/$unit"
            run="$cc -c $t/$unit -o /tmp/$id.o" ;;
        *)
            march='-march=znver3'
            case $unit in src/dsv4/*|src/gptoss/*|src/inkling/*) march='' ;;
                          src/glm/glm_cpu*) march='-mtune=znver4' ;; esac
            extra=''
            case $variant in
                isa0) extra="-DGLM_ISA_AVX512=0 -DDSV4_ISA_AVX512=0" ;;
                isa1) extra="-DGLM_ISA_AVX512=1 -DDSV4_ISA_AVX512=1" ;;
            esac
            cc="g++ -std=c++20 $march $inc -I/usr/local/cuda/include $defs $extra"
            dep="$cc -MM $t/$unit"
            run="$cc -fsyntax-only $t/$unit" ;;
    esac
    hit=''
    for m in "$memo"/*.sums; do
        [ -f "$m" ] || continue
        if (cd "$t" && sha256sum --status -c "$m" 2>/dev/null); then hit=${m%.sums}; break; fi
    done
    if [ -z "$hit" ]; then
        n=$((n + 1)); hit=$memo/$n
        deps='?'
        if eval "$dep" >"$hit.d" 2>/dev/null; then
            deps=$(tr ' \\' '\n\n' <"$hit.d" | grep -F "$t/" | grep -v ':$' | xargs -r realpath | sed "s|^$t/||" | sort -u)
            (cd "$t" && sha256sum $deps >"$hit.sums")
            deps=$(echo $deps | tr ' ' ',')
        fi
        timeout "$UNIT_TIMEOUT" bash -c "$run" >"$hit.log" 2>&1
        rc=$?
        # killed (memory, timeout) is a harness problem, never a patch result
        if [ $rc = 124 ] || [ $rc = 137 ] || grep -qE 'Killed|out of memory|cannot allocate' "$hit.log"; then
            [ $rc = 0 ] || rc=H
        fi
        echo "$rc $deps" >"$hit.res"
    fi
    read -r rc deps <"$hit.res"
    printf 'R\t%s\t%s\t%s\t%s\n' "$tree" "$unit:$variant" "$rc" "$deps" >>"$out"
    if [ "$rc" != 0 ]; then
        grep -m4 -E 'error|Killed' "$hit.log" | sed "s|$t/||g" | cut -c1-220 |
            sed "s|^|L\t$tree\t$unit:$variant\t|" >>"$out"
    fi
done <"$here/trees.list"
INNER

cat >"$WORK/container.sh" <<'INNER'
#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p /tmp/out /tmp/memo /tmp/gen
echo '#define QE_BUILD_ID "check"' >/tmp/gen/qe_build_id.h
while read -r tree; do
    (cd "$here/trees/$tree" && find src tests -type f \( -name '*.cpp' -o -name '*.cu' \))
done <"$here/trees.list" | sort -u | while read -r u; do
    case $u in
        */glm_cpu_isa.cpp|*/dsv4_cpu_isa.cpp) echo "$u isa0"; echo "$u isa1" ;;
        *) echo "$u -" ;;
    esac
done >/tmp/units
echo "units: $(wc -l </tmp/units)  trees: $(wc -l <"$here/trees.list")  jobs: $JOBS" >&2
xargs -d '\n' -P "$JOBS" -I{} "$here/compile.sh" one {} </tmp/units
cat /tmp/out/*
INNER
chmod +x "$WORK/compile.sh" "$WORK/container.sh"

run_container() {
    local rel=${WORK#"$ROOT"/}
    docker run --rm --network=none --cpus=8 --memory=16g -v "$ROOT":/r:ro \
        -e JOBS="$JOBS" -e UNIT_TIMEOUT="$UNIT_TIMEOUT" --entrypoint bash "$IMAGE" "/r/$rel/container.sh" >"$WORK/results.tsv"
}

failed() { awk -F'\t' -v t="$1" '$1=="R" && $2==t && $4!="0" {print $3}' "$WORK/results.tsv" | sort; }
nunits() { awk -F'\t' -v t="$1" '$1=="R" && $2==t' "$WORK/results.tsv" | wc -l; }
# pyfailed TREE: relative paths of the .py files that failed py_compile (from that tree's P row), space-joined; empty if none
pyfailed() { awk -F'\t' -v t="$1" '$1=="P" && $2==t && $3!="ok" {print $3}' "$WORK/results.tsv"; }
# touched TREE FILE...: units of TREE whose include closure (or own path) contains one of the files
touched() {
    local t=$1; shift
    awk -F'\t' -v t="$t" -v files="$*" '
        BEGIN { n = split(files, f, " ") }
        $1=="R" && $2==t {
            u = $3; sub(/:[^:]*$/, "", u)
            if ($5 == "?") { print $3; next }
            for (i = 1; i <= n; i++) if (u == f[i] || index("," $5 ",", "," f[i] ",")) { print $3; next }
        }' "$WORK/results.tsv" | sort -u
}
short() { sed 's|^src/||; s|:-$||' | tr '\n' ' ' | sed 's/ $//'; }

# py_gate: host-side python gate - python3 -m py_compile for every .py in every exported tree (except the base);
# appends one P row per tree to results.tsv: P, tree, failing relative paths space-joined (or ok), 0|1
py_gate() {
    local tree f fails errs
    while read -r tree; do
        [ "$tree" = "$BASETREE" ] && continue
        fails=''
        while IFS= read -r f; do
            PYTHONDONTWRITEBYTECODE=1 python3 -m py_compile "$WORK/trees/$tree/$f" >/dev/null 2>&1 || fails="$fails$f "
        done < <(cd "$WORK/trees/$tree" && find . -name '*.py' ! -path '*/__pycache__/*' | sed 's|^\./||' | sort)
        if [ -n "$fails" ]; then errs=1 fails=${fails% }; else fails=ok errs=0; fi
        printf 'P\t%s\t%s\t%s\n' "$tree" "$fails" "$errs" >>"$WORK/results.tsv"
        find "$WORK/trees/$tree" -name __pycache__ -type d -exec rm -rf {} +
    done <"$WORK/trees.list"
}

# ---------------------------------------------------------------- negative controls
if [ $self_test = 1 ]; then
    export_tree good "$TIP"
    hdr=src/flash/shared_prefix_crc.h
    git cat-file -e "$TIP:$hdr" 2>/dev/null || hdr=src/safetensors.h
    for spec in "bad-cpp src/config.cpp" "bad-cu src/kernels/ops.cu" "bad-header $hdr"; do
        read -r name file <<<"$spec"
        export_tree "$name" "$TIP"
        echo 'int series_check_broken = undeclared_symbol;' >>"$WORK/trees/$name/$file"
    done
    # two commits that change the same line differently: the second must not apply onto the first
    mk() {
        local idx=$WORK/index blob
        GIT_INDEX_FILE=$idx git read-tree "$TIP"
        blob=$( (echo "$1"; git show "$TIP:VERSION") | git hash-object -w --stdin)
        GIT_INDEX_FILE=$idx git update-index --cacheinfo "100644,$blob,VERSION"
        git commit-tree "$(GIT_INDEX_FILE=$idx git write-tree)" -p "$TIP" -m control
    }
    apply_alone "$(mk one)" "$(mk two)"
    run_container
    ok=0
    # units that already fail in the unmodified copy are shown, and subtracted from each control
    good=$(failed good)
    [ "$(nunits good)" -gt "$(grep -c . <<<"$good" || true)" ] || { echo "control: nothing passes in the unmodified copy"; ok=1; }
    echo "unmodified  failing units: $(short <<<"${good:-none}")"
    for spec in "bad-cpp src/config.cpp" "bad-cu src/kernels/ops.cu" "bad-header $hdr"; do
        read -r name file <<<"$spec"
        want=$(comm -23 <(touched good "$file") <(printf '%s\n' "$good"))
        got=$(comm -23 <(failed "$name") <(printf '%s\n' "$good"))
        echo "$name ($file)  newly failing: $(short <<<"$got")"
        [ -n "$got" ] && [ "$got" = "$want" ] || { echo "  expected: $(short <<<"$want")"; ok=1; }
    done
    echo "conflicting commit  applies: $APPLIES ($CONFLICTS)"
    [ "$APPLIES" = no ] || ok=1
    [ $ok = 0 ] && echo "SELF-TEST PASSED" || echo "SELF-TEST FAILED"
    exit $ok
fi

# ---------------------------------------------------------------- the series
mapfile -t COMMITS < <(git rev-list --reverse --topo-order "$BASE..$TIP")
[ -z "$(git rev-list --merges "$BASE..$TIP")" ] || { echo "merge commits in the series are not supported" >&2; exit 2; }
BASETREE=$(git rev-parse "$BASE^{tree}")
export_tree "$BASETREE" "$BASE"
declare -A A_APPLIES A_TREE A_CONFL S_TREE
for c in "${COMMITS[@]}"; do
    S_TREE[$c]=$(git rev-parse "$c^{tree}")
    export_tree "${S_TREE[$c]}" "$c"
    apply_alone "$c" "$BASE"
    A_APPLIES[$c]=$APPLIES A_CONFL[$c]=$CONFLICTS A_TREE[$c]=''
    if [ "$APPLIES" = yes ]; then
        A_TREE[$c]=$ALONE_TREE
        export_tree "$ALONE_TREE" "$ALONE_TREE"
    elif [ "$APPLIES" = 'yes*' ]; then
        A_TREE[$c]=$ALONE_TREE-noledger
        export_tree "${A_TREE[$c]}" "$ALONE_TREE"
        rm -f "$WORK/trees/${A_TREE[$c]}/$LEDGER"
    fi
done
run_container
py_gate

base_failed=$(failed "$BASETREE")
echo "base $(git rev-parse --short "$BASE"): $(nunits "$BASETREE") units, failing: $(short <<<"${base_failed:-none}")"
new_vs_base() { comm -23 <(failed "$1") <(printf '%s\n' "$base_failed" | sed '/^$/d'); }

echo
echo "| commit | patch | applies alone | builds alone | cumulative build | py | subject |"
echo "|---|---|---|---|---|---|---|"
prev=$BASETREE prev_failed=''
for c in "${COMMITS[@]}"; do
    # patch number as the commit message states it; "-" if it states none
    patch=$(git log -1 --format=%s "$c" | grep -oiE '(al0|patch) 0[0-9]{3}' | grep -oE '0[0-9]{3}' | head -1 || true)
    [ -n "$patch" ] || patch=$(git log -1 --format=%b "$c" | grep -oE 'al0 fork patch 0[0-9]{3}' | grep -oE '0[0-9]{3}' | head -1 || true)
    mapfile -t files < <(git diff --name-only --no-renames "$c^" "$c")

    alone='-'
    if [ -n "${A_TREE[$c]}" ]; then
        sel=$(touched "${A_TREE[$c]}" "${files[@]}")
        if [ -z "$sel" ]; then
            alone='n/a (no units)'
        else
            bad=$(comm -12 <(printf '%s\n' "$sel") <(new_vs_base "${A_TREE[$c]}"))
            if [ -z "$bad" ]; then alone="yes ($(wc -l <<<"$sel"))"; else alone="NO: $(short <<<"$bad")"; fi
        fi
    fi

    s=${S_TREE[$c]}
    now=$(new_vs_base "$s")
    if [ -z "$now" ]; then
        cum="ok ($(nunits "$s"))"
    else
        cum="FAIL: $(short <<<"$now")"
        newly=$(comm -13 <(printf '%s\n' "$prev_failed") <(printf '%s\n' "$now") | sed '/^$/d')
        [ -n "$newly" ] || cum="$cum (inherited)"
    fi
    prev=$s prev_failed=$now
    pbad=$(pyfailed "$s")
    [ -n "$pbad" ] && pyc="FAIL: $pbad" || pyc=ok

    applies=${A_APPLIES[$c]}
    [ "$applies" != no ] || applies="no: ${A_CONFL[$c]% }"
    echo "| $(git rev-parse --short "$c") | ${patch:--} | $applies | $alone | $cum | $pyc | $(git log -1 --format=%s "$c") |"
done

echo
echo "compiler output of failing units (first lines):"
for c in "${COMMITS[@]}"; do
    for kind in alone series; do
        if [ $kind = alone ]; then t=${A_TREE[$c]}; else t=${S_TREE[$c]}; fi
        [ -n "$t" ] || continue
        awk -F'\t' -v t="$t" -v p="$(git rev-parse --short "$c") $kind" '$1=="L" && $2==t {print p": "$3": "$4}' "$WORK/results.tsv"
    done
done

harness=$(awk -F'\t' '$1=="R" && $4=="H"' "$WORK/results.tsv" | wc -l)
if [ -n "$base_failed" ] || [ "$harness" != 0 ]; then
    echo
    echo "HARNESS PROBLEM: base failures: $(short <<<"${base_failed:-none}"); killed or timed-out results: $harness"
    awk -F'\t' -v t="$BASETREE" '$1=="L" && $2==t {print $3": "$4}' "$WORK/results.tsv"
    exit 2
fi
