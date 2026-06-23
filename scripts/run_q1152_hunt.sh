#!/usr/bin/env bash
# Trailmix q1152 hunt: GPU GCD pre-filter -> CPU trusted-eval confirm.
# Run from the handoff root. Prereqs:
#   route built:   (cd route && cargo build --release)
#   filter built:  (cd filter && nvcc -O3 -arch=sm_XX -diag-suppress 1650 -diag-suppress 177 gpu_filter.cu -o gpu_filter)
#   (optional) f6ce76d parity files (sched_f6ce76d.bin + q1159_f6ce76d_state.bin) in filter/ for the parity gate
# Usage:  ./scripts/run_q1152_hunt.sh <start> [count]            (T override: T=131072 ./scripts/run_q1152_hunt.sh ...)
set -euo pipefail
HO="$(cd "$(dirname "$0")/.." && pwd)"
START="${1:?usage: run_q1152_hunt.sh <start> [count]}"
COUNT="${2:-1000000}"
T="${T:-163840}"
GF="$HO/filter/gpu_filter"
[ -x "$GF" ] || { echo "build the filter: cd filter && nvcc -O3 -arch=sm_89 -diag-suppress 1650 -diag-suppress 177 gpu_filter.cu -o gpu_filter"; exit 1; }
[ -x "$HO/route/target/release/build_circuit" ] && [ -x "$HO/route/target/release/eval_circuit" ] \
  || { echo "build the route: (cd route && cargo build --release)"; exit 1; }

# parity gate (mandatory if you have the f6ce76d files) -- proves the loader before trusting a run.
if [ -f "$HO/filter/sched_f6ce76d.bin" ] && [ -f "$HO/filter/q1159_f6ce76d_state.bin" ]; then
  echo "[parity] expect CLEAN nonce=200003194569"
  GPU_SCHED="$HO/filter/sched_f6ce76d.bin" GPU_STATE="$HO/filter/q1159_f6ce76d_state.bin" "$GF" 200003194569 1 \
    | grep -E 'CLEAN|nonce/s' || { echo "PARITY FAILED -- stop"; exit 1; }
fi

LOG="$HO/clean_q1152_${START}.log"
echo "[hunt] $COUNT nonces from $START at T=$T  (tuned ~1817 n/s on RTX 4080 SUPER) -> $LOG"
GPU_SCHED="$HO/filter/sched_q1152.bin" GPU_STATE="$HO/filter/state_q1152.bin" "$GF" "$START" "$COUNT" "$T" 2>&1 \
  | tee "$LOG" | grep --line-buffered '^CLEAN nonce=' | \
while read -r line; do
  N="${line#CLEAN nonce=}"
  echo "[confirm] trusted eval nonce=$N  (q1152: FORCE_DIRTY=0 TARGET_Q=1147)"
  ( cd "$HO/route" \
    && TLM_FOLD_FORCE_DIRTY=0 TLM_TARGET_Q=1147 DIALOG_TAIL_NONCE="$N" ./target/release/build_circuit >/dev/null 2>&1 \
    && ./target/release/eval_circuit 2>&1 \
       | grep -E 'classical mismatches|phase-garbage|ancilla-garbage|all .*shots OK|FAIL' \
       | sed "s/^/  nonce=$N :: /" )
  # WIN == classical/phase/ancilla all 0 and "all 9024 shots OK" -> submit (q1152 x round(avg_tof)).
done
echo "[done] survivors logged in $LOG"
