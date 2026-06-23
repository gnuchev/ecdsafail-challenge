# Why the q1152 hunt is fleet-scale: the phase wall

## The two hazards
A trailmix tail-nonce is a **win** only if a trusted `eval_circuit` returns `0/0/0`
(classical mismatches / phase-garbage / ancilla-garbage). q1152 is value-exact in structure
(ancilla-garbage is always 0). The two input-dependent hazards are:

1. **Classical (GCD-divergence)** — the truncated-width jump-GCD diverges on some inputs. **This is
   what the GPU filter screens** (it replays the 256-bit/258-step GCD per shot and rejects divergent
   nonces). The dominant cause; screening it is the filter's whole value.

2. **Phase-garbage** — the apply-clean's borrow correction. `controlled_mod_sub_vented`
   (`tlm_apply_inverse_mod_sub_clean`) computes the borrow as `ctrl AND carryout(y_final + x + 1)`
   over only the **top PAD (MSBS) bits**, HMRs it, and applies a deferred `cz_if_bit(ctrl, carry)`.
   When that **truncated MSBS carry mispredicts** the true carry, the phase correction fires wrong →
   non-zero global phase. **The GPU filter does NOT model this.**

## The evidence (9 filter-survivors, trusted eval)
Filter `CLEAN` survivors from band `1000000000+`, confirmed by `eval_circuit`:

| nonce       | classical mism | phase-garbage |
|-------------|----------------|---------------|
| 1000006051  | 11             | 4             |
| 1000006921  | 3              | 6             |
| 1000019240  | 7              | 5             |
| 1000037002  | 2              | 6             |
| 1000040359  | 5              | 6             |
| 1000044472  | 7              | 6             |
| 1000048005  | 4              | 6             |
| 1000056339  | 8              | 8             |
| 1000062692  | 9              | 3             |

The filter clearly helps the classical axis (survivors drop to mism 2–11 vs. the GCD-divergent bulk),
but **phase-garbage is 3–8 on every survivor and never reaches 0** — it is uncaught noise. A win needs
**both = 0**.

## The cost math (why a second filter doesn't help)
Estimating from this distribution (mism mean ~6.2, phase mean ~5.6, both needed = 0):
`P(0/0/0 | survivor) ≈ e^-6.2 · e^-5.6 ≈ 7.5e-6` → ~1 clean per ~133k survivors. Survivors are 0.017%
of nonces, so a fully-clean q1152 nonce is **~1 in 8×10⁸**.

> **time-to-win = 1 / (clean-rate × screen-rate)**

At the tuned 1,817 n/s that's **~5 days single-GPU** (~1.3 days / 4 GPUs, ~12h / 10). A **phase filter**
would enrich survivors (fewer wasted evals) but it changes **neither** term in that formula — it only
cuts confirmation cost, which was never the bottleneck (survivors arrive ~0.1/s; CPU keeps up). The only
levers that move time-to-win are **screen-rate** (more GPUs / faster filter) and **clean-rate** (a cleaner
config — but q1152 `TARGET_Q=1147` is already the cleanest sub-1156 trailmix; below ~q1156 the throttling
inflates the phase hazard, which is the route's practical huntable floor).

## If you still want a phase filter
It's buildable — the phase hazard is the **same replayable class** as the GCD divergence (a truncated-MSBS
comparator misprediction). Extend the GPU replay to simulate the apply and reject nonces whose MSBS carry
prediction disagrees with the full-width carry. Verify bit-exact (GPU phase-clean set == CPU). Build it for
a cleaner pipeline / lower confirm waste — **not** for a shorter hunt.
