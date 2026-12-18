#!/usr/bin/env bash
# shellcheck disable=SC2329  # stage_* functions are called indirectly
# quant-expert local CI. Usage: ci/run.sh [--fast]   (STAGES=a,b to pick stages)
#   fast : preflight, static, unit, cpp (cpp skips without a C++20 compiler)
#   full : + demos (runs every module's __main__ demo with the Agg backend)
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD
FAST=0
for a in "$@"; do
  case "$a" in
    --fast) FAST=1 ;;
    -h|--help) sed -n 2,5p "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 64 ;;
  esac
done
if [ -n "${STAGES:-}" ]; then
  IFS=',' read -r -a RUN_STAGES <<<"$STAGES"
elif [ "$FAST" = 1 ]; then
  RUN_STAGES=(preflight static unit cpp)
else
  RUN_STAGES=(preflight static unit cpp demos)
fi

MODULES=(01-python-quant-core 02-algo-trading-engine 04-time-series-analysis 05-ml-for-finance
  09-options-greeks-lab 10-fixed-income 11-cryptocurrency-analysis 12-factor-models
  13-risk-management 14-monte-carlo-lab 15-stochastic-calculus)
RUN_ID="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/.data/ci/$RUN_ID"
mkdir -p "$OUT"
PY="${QE_PYTHON:-$ROOT/.venv/bin/python}"
BASE_PY="${QE_BASE_PYTHON:-}"
if [ -z "$BASE_PY" ]; then
  if [ -x /usr/local/bin/python3.13 ]; then BASE_PY=/usr/local/bin/python3.13; else BASE_PY=python3; fi
fi
export PYTHONPYCACHEPREFIX="$ROOT/.data/pycache"
export PIP_CACHE_DIR="$ROOT/.data/pip-cache"
export MPLCONFIGDIR="$ROOT/.data/mpl"
export MPLBACKEND=Agg
RESULTS=()
FAILED=0

stage_preflight() {
  if [ ! -x "$PY" ]; then
    echo "creating .venv from $BASE_PY"
    "$BASE_PY" -m venv "$ROOT/.venv" || return 1
    PY="$ROOT/.venv/bin/python"
  fi
  "$PY" -c 'import sys; assert sys.version_info >= (3, 10), sys.version; print(sys.version)' || return 1
  if ! "$PY" -c 'import numpy, scipy, pandas, matplotlib, pytest, ruff' 2>/dev/null; then
    "$PY" -m pip install -q -r requirements.txt ruff || return 1
  fi
}

stage_static() {
  "$PY" -m compileall -q "${MODULES[@]}" tests || return 1
  "$PY" -m ruff check --isolated --no-cache --select F,E9 "${MODULES[@]}" tests || return 1
  if command -v shellcheck >/dev/null; then shellcheck ci/*.sh; else echo "shellcheck not installed; skipped"; fi
}

stage_unit() {
  "$PY" -m pytest -q -p no:cacheprovider tests
}

stage_cpp() {
  local cxx="${CXX:-}"
  if [ -z "$cxx" ]; then
    for c in clang++ g++ c++; do command -v "$c" >/dev/null && { cxx=$c; break; }; done
  fi
  if [ -z "$cxx" ]; then echo "SKIP: no C++ compiler"; return 0; fi
  local dir=07-cpp-low-latency bin="$OUT/cpp"
  mkdir -p "$bin"
  for src in "$dir"/src/*.cpp "$dir"/tests/*.cpp; do
    "$cxx" -std=c++20 -O2 -Wall -Wextra -pthread -I "$dir/include" "$src" \
      -o "$bin/$(basename "$src" .cpp)" || return 1
  done
  "$bin/test_lowlatency" || return 1
  "$bin/orderbook_demo" >/dev/null || return 1
  "$bin/queue_demo" >/dev/null || return 1
  echo "cpp: built and ran with $cxx"
}

stage_demos() {
  local f rc=0 files=()
  while IFS= read -r f; do files+=("$f"); done < <(find "${MODULES[@]}" -name '*.py' | sort)
  while IFS= read -r f; do
    printf 'demo %s ... ' "$f"
    # Run from the report folder so the PNGs a demo saves land there, not in the tree.
    if (cd "$OUT" && "$PY" "$ROOT/$f") >"$OUT/demo-$(basename "$f" .py).log" 2>&1; then
      echo ok
    else
      echo FAIL; rc=1
    fi
  done < <(grep -l "__name__ == .__main__." "${files[@]}")
  return "$rc"
}

for s in "${RUN_STAGES[@]}"; do
  if ! declare -F "stage_$s" >/dev/null; then echo "unknown stage: $s" >&2; exit 64; fi
  printf '== %s\n' "$s"
  start=$(date +%s)
  stage_"$s" >"$OUT/$s.log" 2>&1
  rc=$?
  dur=$(( $(date +%s) - start ))
  status=pass
  if [ $rc -eq 0 ] && grep -q '^SKIP:' "$OUT/$s.log"; then status=skip; fi
  if [ $rc -ne 0 ]; then status=fail; FAILED=1; fi
  tail -n 3 "$OUT/$s.log" | sed 's/^/   /'
  printf '   -> %s (%ss)\n' "$status" "$dur"
  RESULTS+=("$s|$status|$dur")
  [ $rc -ne 0 ] && break
done

{
  echo "# quant-expert CI $RUN_ID"
  echo
  echo "| stage | result | seconds |"
  echo "|---|---|---|"
  for r in "${RESULTS[@]}"; do IFS='|' read -r n st d <<<"$r"; echo "| $n | $st | $d |"; done
} >"$OUT/report.md"
echo "report: $OUT/report.md"
exit $FAILED
