# Shrunken-PZ classical GPU filter — build / dump / parity-gate notes

`gpu_filter_pz.cu` is a bit-exact CUDA port of the q975 trailmix **support
screen** (`support_report_for_xof`), replacing the quantum sim with a classical
replay of the per-factor shrunken-PZ register-width recurrence
(`repair_sample`, `shrunken_pz_schedule.rs:509-582`, `repair_margin = 0`).

A nonce is **SUPPORT-CLEAN** iff all 9024 shots pass `pz_factor_is_clean` for
BOTH factors (`dx = tx - ox`, `c = ox - rx`), early-bailing on the first dirty
factor. This matches the CPU `miss_factors == 0` pass condition.

> **NECESSARY, NOT SUFFICIENT.** A GPU CLEAN verdict is a *candidate*. The
> ~1/19 eval-clean phase/value hazard is orthogonal and is NOT modeled here.
> Keep the downstream full CPU/GPU confirm in the loop — a clean nonce is never
> a win on its own.

---

## 1. Dump the inputs (on any box with the q975 Rust tree; no GPU needed)

The dumper links the q975 `quantum_ecc` crate so `configure_sub1000_trailmix_route()`
env defaults are in effect (`TRAILMIX_THIN_SCHEDULE=1`, `THIN_SEED=278`,
`THIN_CLZ_WINDOW=78`, `THIN_MARGIN=0`, `Q_CAP=99`, `Q_TARGET=684`,
`TRAILMIX_FUSE_DIV_CLZ_A=1`, `TRAILMIX_TAIL_NONCE=100002`, …).

```bash
cd tmp-q974/ecdsafail-trailmix-q975-public
# (Windows MSVC host: plain cargo. Linux/WSL: same, or CC=gcc RUSTFLAGS="-C linker=gcc"
#  only if you hit the local rustc ICE noted at trailmix_port/mod.rs top.)
cargo build --release --bin dump_pz_gpu_state

# argv: 1=state.bin  2=pz_sched.bin (optional)  3=pz_factors.bin (optional)
# PZ_N_FACTORS env (default 100000) sets the parity-gate factor count.
./target/release/dump_pz_gpu_state \
    /mnt/r/Coding/shor2/gpu_hunt/pz_dump/q975_state.bin \
    /mnt/r/Coding/shor2/gpu_hunt/pz_dump/q975_pz_sched.bin \
    /mnt/r/Coding/shor2/gpu_hunt/pz_dump/q975_pz_factors.bin
```

Expected stderr (all three self-checks MUST pass before trusting any GPU run):
```
prefix absorbed: n_ops=83555155 body_ops=83555059 my.pt=69 n_qubits=975 ... tx0=0 tx1=1
KECCAK MATCH: my-keccak resumed-from-state == sha3 (64 bytes), probe=100002
schedule: 1 (step,reg) cells have EFF>RAW (expected where RAW=0; ... never-miss)
PZ HOST MATCH: host pz_factor_is_clean == (pz_factor_repairs==0) on 50/50 factors
factor verdicts: 99953/100000 clean (99.9530%)
wrote .../q975_state.bin (GPU1 ...)
wrote .../q975_pz_sched.bin (PZSC, 530 steps, 10 u16 blocks)
wrote .../q975_pz_factors.bin (PZFT, 100000 factors + verdict byte each)
DONE
```

File formats:
- `q975_state.bin` — magic `0x47505531` ("GPU1"). SHAKE prefix (after
  domain + op-count + body ops, i.e. all ops EXCEPT the 96-op tail), tx0/tx1,
  ai=0 (dialog arrays absent), comb 32×256×16 u32, probe nonce + k1/k2.
- `q975_pz_sched.bin` — magic `0x505a5343` ("PZSC"), u32 530, then
  `EFF_A,EFF_B,EFF_CA,EFF_CB,EFF_Q` (5 contiguous u16[530] blocks), then
  `RAW_A,RAW_B,RAW_CA,RAW_CB,RAW_Q`. **Both EFF and RAW are load-bearing** (the
  check is `need = min(max(val,1), RAW)`; miss iff `need > EFF`). 10608 bytes.
- `q975_pz_factors.bin` — magic `0x505a4654` ("PZFT"), u32 N, then N×{32-byte
  U256 LE factor, u8 CPU verdict (`pz_factor_repairs(f)==0`)}. 3,300,008 bytes
  for N=100000.

---

## 2. Build the CUDA filter (on the GPU pod)

```bash
export PATH=$PATH:/usr/local/cuda/bin
nvcc -O3 -arch=sm_89 -diag-suppress 1650 gpu_filter_pz.cu -o gpu_filter_pz
```
(`-arch` to match the pod GPU: sm_89 = Ada/4090, sm_90 = H100.)

---

## 3. Three-layer parity gate (run ALL before any production band)

### Layer 1 — factor-level pzcheck (the hard proof of the recurrence port)
Deterministic, no EC/SHAKE. Runs `pz_factor_is_clean` on every dumped factor and
compares to the CPU verdict byte. **MUST be 100%.**
```bash
GPU_PZ_SCHED=.../q975_pz_sched.bin ./gpu_filter_pz pzcheck .../q975_pz_factors.bin
# want: pzcheck: N=100000 agree=100000 mismatch=0 (100.0000%) ... -> PARITY GATE LAYER 1 PASS (100%)
```
If layer 1 fails: the recurrence port and/or the EFF/RAW arrays diverge from the
CPU. The first-mismatch index it prints localizes the factor; re-run that factor
through `pz_factor_repairs` on the CPU with `TRAILMIX_THIN_TRACE` for the step.

> Note: the random factor distribution is ~99.95% clean per single factor (this
> is expected — the 0.018% survival rate only emerges from the AND over
> 9024 shots × 2 EC-derived factors, not from one random factor). ~50 dirty
> factors per 100k still exercise the dirty-rejection path; bump `PZ_N_FACTORS`
> (e.g. 1,000,000) for denser dirty coverage if layer 1 ever looks marginal.

### Layer 1.5 — input-gen probe (re-verify the new q975_state.bin)
```bash
GPU_STATE=.../q975_state.bin GPU_PZ_SCHED=.../q975_pz_sched.bin \
    ./gpu_filter_pz 0 1 1 probe
# want: probe nonce=100002 k1:OK k2:OK
```
This confirms the SHAKE+comb derivation reproduces the CPU's first (k1,k2) for
the anchor nonce — i.e. the input-gen is byte-identical for the q975 route.

### Layer 2 — nonce-band set equality vs the CPU support screen
Pick a contiguous band around the known-good anchor nonce 100002 (e.g.
100000..300000). The verdict is exact (deterministic 9024-shot × 2-factor AND),
so the CLEAN SETS must be IDENTICAL (sorted set-equal), not merely close.

GPU:
```bash
GPU_STATE=.../q975_state.bin GPU_PZ_SCHED=.../q975_pz_sched.bin \
    ./gpu_filter_pz 100000 200000 4096 > gpu_clean_band.txt
# lines: CLEAN nonce=<n>
```
CPU (q975 tree, support screen over the same band; emits TRAILMIX_TAIL_SEARCH_CANDIDATE
per clean nonce):
```bash
cd tmp-q974/ecdsafail-trailmix-q975-public
TRAILMIX_TAIL_NONCE_SEARCH=200000 TRAILMIX_TAIL_NONCE_START=100000 \
TRAILMIX_TAIL_NONCE_CONTINUE=1 TRAILMIX_TAIL_NONCE_TRACE_CLEAN=1 \
TRAILMIX_TAIL_NONCE_SHOTS=9024 \
    cargo run --release --bin build_circuit   # build path runs search_tail_nonce
# collect the TRAILMIX_TAIL_SEARCH_CANDIDATE nonce= lines.
```
Then `sort` both nonce lists and `diff` — they MUST match exactly.

> The GPU early-bails on the first dirty factor while the CPU accumulates
> `miss_factors`; this is equivalent for the boolean `miss_factors==0`, so set
> parity holds. (Only disable the GPU early-bail if you also want first_miss
> telemetry parity — not needed for set parity.)

### ANCHOR
Nonce **100002** MUST be CLEAN on BOTH sides (it passed all 9024 challenge tests
per the route config comment, `mod.rs:268-271`). If it is dirty on either side,
the gate has FAILED — do not run production.

**Gate passes iff: layer 1 == 100% AND layer 2 sets are identical AND nonce
100002 clean both sides.** Only then run production bands.

---

## 4. Production hunt
```bash
GPU_STATE=.../q975_state.bin GPU_PZ_SCHED=.../q975_pz_sched.bin \
    ./gpu_filter_pz <start> <count> [T]
# GPU_T (default 4096) threads, GPU_TPB (default 64) threads/block.
# stderr prints nonce/s; stdout prints CLEAN nonce=<n> for each survivor.
```
Expected throughput: roughly break-even with the jump-GCD baseline (~900-1100
nonce/s); the EC input-gen floor dominates and is unchanged. Survivors are
CANDIDATES — feed them to the full CPU/GPU confirm.
```
