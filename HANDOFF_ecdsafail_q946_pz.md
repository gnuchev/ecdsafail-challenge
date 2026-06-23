# ecdsa.fail q946 PZ filter handoff

Status: useful GPU recurrence filter, but not a winning q946 hunt pipeline as-is.

## Summary

This handoff shares a CUDA filter for the shrunken-PZ TrailMix support recurrence
and the q946 evidence from a stopped cloud hunt. The recurrence filter is
parity-checked and useful as a broad prefilter. The q946/q947 lane, however,
uses a richer affine certificate under `FRESH_SUPPORT_CERTIFIED=1`, and the
current CUDA filter does not model that certificate.

Net result: the code is a good starting point for someone who wants to port the
full affine certificate to GPU or build a better second-stage ranking signal.
It should not be used as a blind q946 nonce farm without improvement.

## Measured q946 facts

Route fingerprint from the q946 dump:

```text
n_ops=241517278
n_qubits=946
n_bits=415686
KECCAK MATCH
PZ HOST MATCH
factor verdicts: 99964/100000 clean
```

CUDA recurrence parity:

```text
pzcheck: N=100000 agree=100000 mismatch=0 (100.0000%)
cpu_clean=99964 gpu_clean=99964
```

Local probe:

```text
scanned 16384 in 38.425s (426.4 nonce/s); clean=15
```

Cloud q946 fleet before shutdown:

```text
nonces scanned: about 55.8M
PZ recurrence survivors: about 41.5k
certificate-clean candidates: 0
trusted wins: 0
```

Trusted full-eval samples:

```text
992000001331  local pilot survivor                  -> 1/0/0
993040197356  best cloud cert near-miss, accepted=15 -> 8/1/0
993040001153  low accepted, first miss dx            -> 4/3/0
993090131602  low accepted, first miss qx_minus_rx   -> 6/3/0
993101179824  mid accepted, first miss dx            -> 10/4/0
```

The `1/0/0` local pilot result is a useful near-miss, but the spread sample did
not reproduce a reliable class signal. We stopped the q946 fleet after this.

## Files

```text
src/gpu_filter_pz.cu
src/dump_pz_gpu_state.rs
src/shrunken_pz_schedule.WITH_DUMP_ACCESSORS.rs
scripts/pz_parity_bootstrap.sh
evidence/
```

This light handoff intentionally excludes generated `ops.bin`, dumped `.bin`
state/factor files, and RunPod archives. Generate route-specific dump artifacts
locally with `dump_pz_gpu_state.rs` before hunting.

## How to use the code

1. Port the dump accessors into the route's active PZ schedule module.

2. Build and run `dump_pz_gpu_state.rs` in that route with the exact route
   environment active. For q946, the relevant route shape was:

```bash
LOWQ_PASSENGER_TOP_LIFETIME_EXPERIMENT=1
LOWQ_Q947_PASSENGER_DIRECT_HCLZ=1
LOWQ_Q947_FRESH_SUPPORT_CERTIFIED=0
LOWQ_Q946_SECOND_OWNERSHIP_RELEASE=1
LOWQ_Q946_FRESH_SUPPORT_CERTIFIED=1
LOWQ_Q946_ACTIVE_BORROWED_ARITH=1
LOWQ_Q946_INDEXED_QCARRY_DIV=1
LOWQ_Q946_INDEXED_QCARRY_MUL=1
LOWQ_Q946_EXTRA_HCLZ_ROWS=292,293,294,295,296,297,298,301,302,303,304,336,337,338,343,344,349,385
```

3. Build the CUDA filter:

```bash
nvcc -O3 -arch=sm_86 -diag-suppress 1650 src/gpu_filter_pz.cu -o gpu_filter_pz
```

4. Run the factor parity gate:

```bash
GPU_PZ_SCHED=<route>_pz_sched.bin \
  ./gpu_filter_pz pzcheck <route>_pz_factors.bin
```

5. Only if parity is 100 percent, run a small probe:

```bash
GPU_STATE=<route>_state.bin \
GPU_PZ_SCHED=<route>_pz_sched.bin \
GPU_T=16384 \
  ./gpu_filter_pz <start> <count> 16384
```

6. Treat `CLEAN nonce=<n>` as a candidate only. It must pass the CPU certificate
   and then trusted `eval_circuit` with `0/0/0`.

## The main trap

For q946/q947, recurrence-clean is weaker than certificate-clean.

The current CUDA filter checks the PZ recurrence:

```text
pz_factor_is_clean(dx)
pz_factor_is_clean(qx_minus_rx)
```

The route's fresh-support mode uses the richer affine certificate:

```text
q949_affine_trace_certificate_u256
```

That certificate includes relation, CLZ-window, narrow compare, offset compare,
and extra width checks that the CUDA recurrence filter does not model. This is
why the q946/q947 recurrence survivor pile was broad but produced zero
certificate-clean candidates.

## Good next steps

1. Port the affine certificate to CUDA and regenerate the factor corpus with
   CPU verdict equal to certificate-clean, not recurrence-clean. Then make the
   L1 parity gate prove the stronger certificate.

2. Find a cheap ranking metric for recurrence survivors that correlates with
   trusted eval distance. `accepted=N before first certificate miss` did not
   correlate in our sample.

3. Reuse the dumper/accessor pattern on other low-q routes, but do not hardcode
   schedules across route variants.

## Safety rule

Do not submit a GPU `CLEAN` line. Submit only after trusted eval says:

```text
classical mismatches    : 0
phase-garbage batches   : 0
ancilla-garbage batches : 0
```

Everything else is a diagnostic candidate.
