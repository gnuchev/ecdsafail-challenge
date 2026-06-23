# gpu_filter — route-agnostic trailmix GCD pre-filter (~1300 nonce/s, bit-exact)

Author: Claude (shor2), 2026-06-21. **This is the fast screen — use it instead of the full-sim hunt.**

## What it is / why
The full-circuit-sim hunt is ~25 nonce/s — architecturally capped (it simulates all 10.1M ops).
This is a **cheap classical GCD filter** (the trailmix analog of jieyilong's dialog-GCD screen): it
replays the route's jump-GCD on dx=tx-ox and c=ox-rx and rejects nonces whose truncated-width GCD
diverges (the dominant dirty cause). **~1300 nonce/s on an RTX 4080 SUPER, ~0.02-0.05% survival.**
It is NECESSARY-not-sufficient (misses a secondary phase/apply-fold hazard) -> confirm survivors with
`eval_circuit` (0/0/0) before submitting. Bit-exact verified: GPU CLEAN set == CPU island_search set.

## ⚠️ CRITICAL: the schedule is ROUTE-SPECIFIC
gpu_filter loads the jump-GCD width schedule from `GPU_SCHED`. **Each route has a different schedule**
(f6ce76d != inv-first/4966254 — verified). Using the WRONG sched.bin silently drops ~2/3 of real
candidates (measured: 3 clean vs 1 on the same band). So per route you MUST dump that route's schedule.

## Files here
- `gpu_filter.cu`            — the hunter (route-agnostic via GPU_SCHED; f6ce76d hardcoded fallback)
- `dump_sched.py`           — parse any route's schedule.rs -> sched.bin
- `sched_f6ce76d.bin`       — schedule for the f6ce76d route (parity oracle)
- `sched_invfirst.bin`      — schedule for the inv-first route (4966254 + INV_FIRST baked)
- `q1159_f6ce76d_state.bin` — f6ce76d state (SHAKE+comb), for the parity gate
- `q1159_invfirst_state.bin`— inv-first state, for hunting inv-first
- `gpu_clean.txt`           — f6ce76d parity reference (19 nonces on band 200003100000+120000)
- `build_verify.sh`         — builds gpu_filter + runs the f6ce76d parity gate

## Build (WSL, RTX 4080 SUPER sm_89)
```
PATH="/usr/local/cuda/bin:$PATH"
nvcc -O3 -arch=sm_89 -diag-suppress 1650 -diag-suppress 177 gpu_filter.cu -o gpu_filter
```

## Run (per route: dump that route's schedule + state, then filter)
```
# 1) schedule for the route you hunt (from THAT route's worktree):
python3 dump_sched.py <route>/src/point_add/trailmix_ludicrous/schedule.rs sched_<route>.bin
# 2) state for the route (from dump_gpu_state built in that route's worktree):
#    <route>/target/release/dump_gpu_state state_<route>.bin     (SHAKE prefix + comb + tx0/tx1)
# 3) filter (count==T gives best throughput):
GPU_SCHED=sched_<route>.bin GPU_STATE=state_<route>.bin ./gpu_filter <start> <count> <T>
#    env: GPU_T (threads), GPU_TPB (threads/block, default 64). Prints CLEAN nonce=N + nonce/s.
```

## Pipeline (screen -> confirm -> submit)
1. gpu_filter -> filter-clean candidates (~0.02-0.05% survive).
2. Confirm each with the route's `eval_circuit` (build_circuit DIALOG_TAIL_NONCE=N -> eval_circuit):
   keep only 0/0/0; record `avg executed Toffoli`. (Fast path: gpu_full_hunt full-sim to drop dirties,
   then eval_circuit only the truly-clean for avg_tof.)
3. SUBMIT only if `qubits * round(avg_tof) < current frontier` (check `ecdsafail submissions --all`).
   inv-first peak qubits = 1159.

## Parity gate (run build_verify.sh — must pass before trusting any run)
- `GPU_SCHED=sched_f6ce76d.bin GPU_STATE=q1159_f6ce76d_state.bin ./gpu_filter 200003194569 1` -> CLEAN.
- band `200003100000 120000 16384` CLEAN set == `gpu_clean.txt` (19 nonces). Proves the loader is correct.

## Pod packaging (Codex)
Ship: the compiled `gpu_filter` + the hunted route's `sched_<route>.bin` + `state_<route>.bin`.
REPLACE any f6ce76d-baked gpu_filter on the pods — it drops ~2/3 of inv-first candidates.
