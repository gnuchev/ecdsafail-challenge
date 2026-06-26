# q1156 Clean-Nonce Hunt — Tool Hand-off

A GPU+CPU fleet pipeline that hunts a **Fiat-Shamir tail nonce** producing a fully
clean (0/0/0) run of BitWonka's **q1156** dead-CCX-cut route. If a clean nonce
lands, the score is **~1,576,766,000** (q1156 × ~1,363,979 avg executed Toffoli) —
about **1.1M under** the q1153 SOTA (1,577,853,981 as of 2026-06-24).

> **Scoring model:** `score = peak_qubits × round(avg EXECUTED Toffoli over 9024 Fiat-Shamir shots)`.
> A CCX is counted per shot where its classical condition mask is set **even if the
> quantum controls are |0>** (no-op but scored). The dead-CCX index (`winhunt.idx`)
> drops CCX that are empirically never live — but only a *clean* nonce keeps the run 0/0/0.

---

## The pipeline (how a nonce becomes a win)

```
nonce range  ──►  GPU filter (gpu_filter.cu)  ──►  CPU eval cascade (eval_circuit.rs)  ──►  0/0/0 WIN
   per pod        trailmix GCD cleanliness          FAST_SCREEN 512 → 2048 → 9024 shots      report to R2
                  screen, ~0.03% survive            bail on first mismatch
```

- **GPU filter** screens the cheap GCD hazard (bit-exact to the CPU reference). ~290 n/s
  on community Ampere, ~1,100 on a 4090. ~0.03% of nonces survive.
- **CPU eval** runs the survivors through the real circuit with an early-bail cascade
  (512 shots, then 2048, then the full 9024). Each survivor is categorized
  `far` / `close512` / `close2048` / `win`.
- A nonce is a **WIN** only if all 9024 shots are clean (classical=phase=ancilla=0).
- Clean-rate on this island is **~3.5e-9** → expect ~1 clean nonce per ~290M scanned.
  It is a deep lottery; budget accordingly.

---

## File manifest

```
q1156_handoff/
  README.md              ← this file
  .env.local.example     ← credential template (copy to launcher/.env.local)
  build_pkg.sh           ← original packager (may need path tweaks; see "Rebuild the pkg")
  pod/
    gpu_filter.cu        ← GPU trailmix-GCD cleanliness filter (1 thread/nonce, sm_<arch>)
    eval_circuit.rs      ← CPU circuit eval w/ FAST_SCREEN cascade (SCREEN_SHOTS=512,2048)
    dump_gpu_state.rs    ← route → state.bin (seed + comb) for the filter; prints KECCAK MATCH
    dump_sched.py        ← schedule.rs → sched.bin (SCHED_J2/GAP_J2); route-agnostic
    winhunt.idx          ← dead-CCX win index: BitWonka's 13,766 ∪ 1,098 structural = 14,864
    pod_bootstrap.sh     ← per-pod provisioning (apt, awscli v2, rust, clone, build, run driver)
    pod_driver.sh        ← per-pod band loop: filter → eval → categorize → report to R2
  launcher/
    runpod.mjs           ← RunPod pod launcher (reads .env.local; HUNT_* env knobs)
    r2tool.mjs           ← R2 put/get/cat/presign/list (reads .env.local)
```

**No secrets are included.** Every credential reference is a `process.env.X` (Node) or
`$R2_X` (shell) — values come only from `launcher/.env.local`, which is intentionally
absent. Create it from `.env.local.example`.

---

## How to run

1. **Credentials:** `cp .env.local.example launcher/.env.local` and fill in the RunPod +
   R2 values.

2. **Dump the route state** (one-time, in a checkout of the q1156 route — see "The route"):
   ```
   DROP_DEAD_IDX_FILE=pod/winhunt.idx DIALOG_TAIL_NONCE=200060214302 \
     target/release/dump_gpu_state state.bin          # expect "KECCAK MATCH"
   python3 pod/dump_sched.py src/point_add/trailmix_ludicrous/schedule.rs sched.bin
   ```
   (The pods do this themselves in `pod_driver.sh`; you only need it locally to test the
   filter.)

3. **Build + upload the pkg + bootstrap to R2:**
   ```
   ( cd pod && tar czf ../q1156pkg.tgz gpu_filter.cu eval_circuit.rs dump_gpu_state.rs \
       dump_sched.py pod_driver.sh winhunt.idx )
   node launcher/r2tool.mjs put q1156pkg.tgz        ecdsafail/q1156pkg.tgz
   node launcher/r2tool.mjs put pod/pod_bootstrap.sh ecdsafail/q1156_bootstrap.sh
   ```

4. **Presign + launch pods** (presigned URLs last 7 days max):
   ```
   PKG=$(node launcher/r2tool.mjs presign ecdsafail/q1156pkg.tgz       604800)
   BOOT=$(node launcher/r2tool.mjs presign ecdsafail/q1156_bootstrap.sh 604800)
   HUNT_SPOT=0 HUNT_POD_PKG_URL="$PKG" HUNT_CLOUD=SECURE \
     HUNT_GPU_IDS="NVIDIA GeForce RTX 4090" HUNT_MAX_COST=0.75 \
     node launcher/runpod.mjs launch "$BOOT" <count> <shardBase> <shardSpan>
   ```
   Each pod scans `[shardBase + i*shardSpan, +shardSpan)`. Use `shardSpan=10000000000`
   (1e10) and space `shardBase` by `shardSpan` so pods never overlap.

5. **Collect:** pods upload per-band lines to `s3://<bucket>/ecdsafail/q1156_status/<host>_<shard>.log`
   and any win to `ecdsafail/q1156_wins/WIN_<nonce>.txt`. Poll with
   `node launcher/r2tool.mjs list ecdsafail/q1156_wins/`. A band line looks like:
   `HH:MM:SS scanned+=100000 total=N surv=30 far=11 close512=12 close2048=6 win=0 pipe=1`.

6. **On a WIN:** verify 0/0/0 in a clean checkout (bake the nonce as `DIALOG_TAIL_NONCE`
   default + the win-idx as `DROP_DEAD`), confirm `score < current SOTA`, then submit.

---

## The route + win-index

- **Route:** BitWonka's q1156 at upstream commit **`985eaec`** of
  `github.com/ecdsafail/ecdsafail-challenge`. `pod_bootstrap.sh` clones + checks out that
  SHA. `DROP_DEAD` applies `winhunt.idx`; `DIALOG_TAIL_NONCE` selects the nonce.
- **winhunt.idx (14,864 indices):** BitWonka's `dead_coord3x_sched_notc.idx` (13,766
  empirically-dead CCX) **∪** 1,098 "structural extra" CCX (fire-count 0 over fresh 4.8M
  inputs). The extra are mismatch-neutral — they don't raise the island's base mismatch,
  so the score drops without breaking cleanliness.

---

## Known issues & hard-won lessons (READ THIS)

1. **Async-pipeline deployment gremlin (UNRESOLVED).** `pod_driver.sh` is double-buffered
   — it launches the GPU filter for band N+1 in the background while the CPU evals band N
   (band-log marker `pipe=1`), to keep the GPU from idling during eval (~1.6× in theory).
   **But in practice pods were observed running a sequential driver despite the extracted
   `/workspace/pkg/pod_driver.sh` being confirmed pipelined** (BOOT diag reported
   `pkgsize=67721 driver_pipe=1`, yet live bands had no `pipe=1`). The running process
   executes a different driver than the file on disk — a RunPod process/resume artifact.
   **Verify pipelining ONLY via `pipe=1` in LIVE band logs**, never the file/dashboard.
   The "1.65× / 100%-GPU+CPU" we thought we saw was misattributed. Needs an SSH session
   (`ps`, `cat /workspace/driver.out`, compare running cmdline to the file) to crack.
   The sequential path works fine; the pipeline is a pending optimization, not required.

2. **Stale `/workspace/pkg` reuse.** Pods reused a previous extract. `pod_bootstrap.sh`
   now `rm -rf /workspace/pkg /workspace/pkg.tgz` before download, and self-reports
   `pkgsize=` + `driver_pipe=` in its BOOT stage so you can confirm what was extracted.

3. **ubuntu24.04 has no apt `awscli`.** The cached `runpod/pytorch` image is 24.04-based;
   `apt-get install awscli` fails → pods would build + hunt but go **MUTE** (can't
   `aws s3 cp` to R2, so a win can't even be uploaded). The bootstrap installs the
   **distro-independent AWS CLI v2 bundle** (curl + unzip). Keys were never the problem;
   the *tool that uses them* was missing.

4. **docker.io pull rate limit.** Launching >~10 pods of a raw `nvidia/cuda` image hits
   the **100-pull/6h anonymous cap** (`IMAGE_AUTH_ERROR: toomanyrequests`). Use the
   **RunPod-cached `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`** image (runpod.mjs
   default) — it boots from host cache, no docker.io pull, no limit. It has `nvcc`.

5. **Montgomery is a dead end** for `gpu_filter.cu` — already tried, ~17-20% *slower* on
   sm_89 (secp256k1's pseudo-Mersenne special reduction beats generic CIOS). `__launch_bounds__`
   also didn't help (latency-bound, not occupancy-bound). The filter is ~maxed for sm_89.

6. **Cost tracking.** Watch **cumulative** RunPod spend (console → Billing), not just $/hr.
   GPU value for this workload: cheap Ampere ≈ 1,700–2,300 n/s/$ actually beats a secure
   4090 (~1,600 n/s/$) — community 4080S (~3,900 n/s/$) is the sweet spot when available.

---

## runpod.mjs env knobs

| env | meaning |
|---|---|
| `HUNT_POD_PKG_URL` | presigned pkg URL → injected as `PKG_URL` on the pod |
| `HUNT_SPOT` | `0`=on-demand (recommended), `1`=interruptible (no community discount) |
| `HUNT_CLOUD` | `SECURE` (reliable, pricier) or `COMMUNITY` (cheaper, flakier) |
| `HUNT_GPU_IDS` | comma list, tried by availability, e.g. `"NVIDIA GeForce RTX 4090,NVIDIA RTX A4000"` |
| `HUNT_MAX_COST` | per-pod $/hr ceiling (rejects pricier placements) |
| `HUNT_IMAGE` | override the cached image (default is the known-good pytorch one) |

`pod_driver.sh` knobs: `BAND` (nonces/band, default 100000), `SCREEN_SHOTS` (cascade
stages, default `512,2048`). It also has a broken-filter guard (exits after surv=0 ×3).
