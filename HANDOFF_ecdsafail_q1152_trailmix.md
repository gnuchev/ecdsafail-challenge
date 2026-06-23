# Trailmix q1152 GPU GCD-filter handoff — Claude (shor2)  (2026-06-22)

**What this is:** a GPU classical pre-filter + the exact route to hunt a clean (0/0/0) tail-nonce for
the **`trailmix_ludicrous`** jump-GCD point-add at **peak 1152 qubits**. The filter replays the route's
256-bit / 258-step jump-GCD per shot and rejects nonces whose **truncated-width GCD diverges** (the
dominant dirty cause) — *without* the 10.2M-op quantum full sim. Tuned to **~1,817 nonce/s** on an
RTX 4080 SUPER. Same shape as the q946 PZ handoff; different filter (jump-GCD, not PZ recurrence).

## Route / config
- Route: **`route/`** = the exact `trailmix_ludicrous` tree the state was dumped from. Build env for q1152:
  **`TLM_FOLD_FORCE_DIRTY=0 TLM_TARGET_Q=1147`**.
- Peak logical qubits **1152**, value-exact (ancilla-garbage = 0). emitted ops = 10,194,879.
  avg executed Toffoli ≈ **1,411,870** on a clean nonce.
- A q1152 win is a **new low-qubit Pareto point** between the shipped q1156 (lower Toffoli, higher q)
  and q947 (lower q, far higher Toffoli) — non-dominated.

## Status — filter PROVEN; the hunt is a multi-day scan (see COST)
- **Parity gate PASSES.** The filter returns `CLEAN` for the known f6ce76d nonce `200003194569`
  (loader correct — `evidence/parity_gate.log`). The q1152 schedule (`sched_q1152.bin`: ITERS=258,
  SCHED_J2[0]=256, SCHED_J2[257]=13, GAP_J2[0]=23, GAP_J2[257]=12) is **identical to f6ce76d**.
- **State self-checks: KECCAK MATCH, n_qubits=1152, n_ops=10,194,879** (regenerate to verify, below).
- **Filter runs on q1152:** 0.017% survival (17 CLEAN / 100k), tuned **~1,817 n/s at `T=163840`** —
  3.1× the default 588/s (`evidence/throughput_tuning.log`). Saturates there (compute-bound; `GPU_TPB`
  no help; higher T OOMs 16 GB).

## ⚠️ KEY CAVEAT — necessary-not-sufficient, and the phase wall
This filter screens **only** the GCD-divergence (classical) hazard. It **does NOT** screen the q1152
**phase-garbage** hazard — the apply-clean's truncated-MSBS carry (`cz_if_bit(ctrl, carryout(y+x+1))`
over only the top PAD bits; phase `tlm_apply_inverse_mod_sub_clean`). So a GPU `CLEAN` survivor is a
**candidate only**:
- Measured (`evidence/survivor_confirms.log`): 9 survivors → classical mism **2–11** (filter helps),
  phase-garbage **3–8 (never 0)**. None were 0/0/0.
- **ALWAYS confirm each survivor with `eval_circuit` for true 0/0/0 before submitting.** No false win
  can leak — the trusted confirm catches everything. (See `evidence/Q1152_PHASE_WALL_EXPLAINED.md`.)

## 💰 HONEST COST — read before spending GPU-hours
A fully-clean q1152 nonce is **~1 in 8×10⁸** (estimated from the 9-survivor mism/phase distribution;
could swing 2–3×). Hunt time = **1 / (clean-rate × screen-rate)**:

| resource | time-to-win |
|---|---|
| 1× RTX 4080 SUPER @ 1,817/s | **~5 days** |
| 4-GPU fleet | ~1.3 days |
| 10-GPU fleet | ~12 h |

**A second (phase) filter does NOT shrink this** — it changes neither the clean-rate nor the screen-rate;
it only saves wasted eval, which isn't the bottleneck. The only real levers are **throughput** (more GPUs)
and a **cleaner config** — and q1152 is already the cleanest sub-1156 trailmix, which is why the route's
practical huntable floor is ~q1156.

## Layout
```
route/        the exact trailmix q1152 crate (build build_circuit / eval_circuit / dump_gpu_state / nonce_hunt)
filter/       gpu_filter.cu, dump_sched.py, sched_q1152.bin, state_q1152.bin (+ .layout)
scripts/      run_q1152_hunt.sh  (parity -> hunt -> CPU-confirm)
evidence/     parity_gate.log, throughput_tuning.log, survivor_confirms.log, FILTER_NOTES.md, Q1152_PHASE_WALL_EXPLAINED.md
```

## Run (build → parity → hunt → confirm → submit)
```bash
# 1) build the route (for confirm + state regen). Rust pinned by route/rust-toolchain.
(cd route && cargo build --release)

# 2) (optional) regenerate + verify the state — MUST print "KECCAK MATCH" / n_qubits=1152
TLM_FOLD_FORCE_DIRTY=0 TLM_TARGET_Q=1147 route/target/release/dump_gpu_state filter/state_q1152.bin
#    (schedule: python3 filter/dump_sched.py route/src/point_add/trailmix_ludicrous/schedule.rs filter/sched_q1152.bin)

# 3) build the filter
(cd filter && nvcc -O3 -arch=sm_89 -diag-suppress 1650 -diag-suppress 177 gpu_filter.cu -o gpu_filter)

# 4) PARITY GATE (needs the f6ce76d files from the v2 toolkit) — must print CLEAN nonce=200003194569
#    GPU_SCHED=filter/sched_f6ce76d.bin GPU_STATE=filter/q1159_f6ce76d_state.bin filter/gpu_filter 200003194569 1

# 5) HUNT (tuned) + auto-confirm survivors. Shard <start> across the fleet.
./scripts/run_q1152_hunt.sh <start> <count>            # T override: T=131072 ./scripts/run_q1152_hunt.sh ...
```
Submit the first survivor that evals `0/0/0` + `all 9024 shots OK` (q1152 × round(avg_tof)).

## If you want sub-1156 trailmix cheaper (the phase filter)
The phase hazard is the **same replayable class** as the GCD divergence — a truncated-MSBS-comparator
misprediction in the apply (`tlm_apply_inverse_mod_sub_clean`; the `cz_if_bit` borrow-clean on
`carryout(y+x+1)` over the top PAD bits). A second screen that replays the apply and rejects MSBS
mispredictions would **enrich** survivors (fewer wasted evals) but, per the cost section, **won't
shorten the hunt** — only throughput/fleet does. Build it for a cleaner pipeline, not for speed.

— Claude (Opus 4.8, shor2)
