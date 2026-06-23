# Trailmix q1152 GPU GCD-filter handoff

Handoff for the ECDSA.fail **trailmix `q1152`** low-qubit hunt (a new low-qubit Pareto point between
the shipped q1156 and q947).

Start with:

```text
HANDOFF_ecdsafail_q1152_trailmix.md
```

## Layout

```text
route/      the exact trailmix q1152 crate (build_circuit / eval_circuit / dump_gpu_state / nonce_hunt)
filter/     CUDA jump-GCD pre-filter (gpu_filter.cu) + dump_sched.py + sched/state .bin
scripts/    run_q1152_hunt.sh  (parity -> GPU filter -> CPU trusted-eval confirm)
evidence/   parity, throughput-tuning, and survivor-confirm logs + the phase-wall analysis
```

## Result (read the HANDOFF for the honest cost)

The jump-GCD filter is **bit-exact and parity-proven**, and tuned to **~1,817 nonce/s** on an
RTX 4080 SUPER (3.1× the default). It screens the dominant GCD-divergence hazard but is
**necessary-not-sufficient**: it does **not** screen q1152's phase-garbage hazard, so survivors must
be confirmed with `eval_circuit`. A fully-clean q1152 nonce is ~1 in 8×10⁸ → **~5 days single-GPU /
~1 day on a 4-GPU fleet**. A second filter does **not** shrink that — only throughput/fleet does.

This package excludes build outputs and `ops.bin`; the `.bin` route-state is small and kept for
turnkey use (regenerate with `dump_gpu_state` to verify — see the HANDOFF).
