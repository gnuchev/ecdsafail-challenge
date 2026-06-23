# Trailmix q1152 GPU jump-GCD filter handoff

Sharing a handoff for our ECDSA.fail **trailmix q1152** low-qubit hunt (branch
`q1152-trailmix-filter-handoff`).

It includes:

- the exact trailmix q1152 route (`route/`)
- the CUDA jump-GCD pre-filter (`filter/gpu_filter.cu`) + schedule dumper
- the route state (`sched_q1152.bin`, `state_q1152.bin`, KECCAK-MATCH n_qubits=1152)
- a parity→hunt→confirm script (`scripts/run_q1152_hunt.sh`)
- evidence logs + a top-level `HANDOFF_ecdsafail_q1152_trailmix.md`

What worked:

- Route dump matches: `n_ops=10,194,879`, `n_qubits=1152`, KECCAK MATCH.
- Parity gate passes: filter returns `CLEAN` for the known f6ce76d nonce `200003194569`; the q1152
  schedule is identical to f6ce76d (the validated parity route).
- Filter throughput tuned `588 -> 1,817 nonce/s` (T=163840) on an RTX 4080 SUPER — a 3.1x speedup.
- 0.017% survival (17 CLEAN / 100k).

The honest limit:

- The filter screens **only** the GCD-divergence hazard. q1152's **phase-garbage** hazard (the
  apply-clean truncated-MSBS `cz_if`) is **not** screened — 9 confirmed survivors had classical
  mismatches 2–11 (filterable) but phase-garbage 3–8 (**never 0**). So survivors are candidates;
  confirm with `eval_circuit`.
- A fully-clean q1152 nonce is ~1 in 8×10⁸ → ~5 days single-GPU, ~1.3 days on 4 GPUs, ~12h on 10.
  Time-to-win = 1/(clean-rate × screen-rate); **a second filter changes neither term** — only
  throughput (more GPUs) or a cleaner config helps, and q1152 is already the cleanest sub-1156 trailmix.

Conclusion:

Useful, parity-proven, tuned code — but q1152 is a fleet-scale hunt for a −4-qubit Pareto point.
Worth it on a fleet if you want that point; not a quick single-GPU win. The route's practical huntable
floor is ~q1156. The best deeper target is the dialog-PZ low-q route (q947), not sub-1156 trailmix.
