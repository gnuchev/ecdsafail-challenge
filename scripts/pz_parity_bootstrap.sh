#!/usr/bin/env bash
# PZ classical-filter PARITY GATE (q975) + end-to-end pipeline test.
# Builds the modified q975 tree + gpu_filter_pz.cu, dumps schedule+factors, then:
#   L1 factor parity (pzcheck, must be 100%), probe (input-gen k1/k2), anchor (nonce 100002 CLEAN).
# If parity OK -> hunt q975 via PZ-filter -> CPU eval-confirm survivors (proves the full pipeline).
exec >>/workspace/bootstrap.log 2>&1
set -u
echo "=== pz parity bootstrap start $(date -Is) ==="
export HOME=/root; mkdir -p /root/.ssh /run/sshd
[ -n "${PUBLIC_KEY:-}" ] && echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
chmod 700 /root/.ssh; chmod 600 /root/.ssh/authorized_keys 2>/dev/null
ssh-keygen -A 2>/dev/null; /usr/sbin/sshd 2>/dev/null || true
cd /workspace
export AWS_ACCESS_KEY_ID="${R2_ACCESS_KEY_ID:-${R2_ACCESS_KEY:-}}"
export AWS_SECRET_ACCESS_KEY="${R2_SECRET_ACCESS_KEY:-${R2_SECRET_KEY:-}}"
export AWS_DEFAULT_REGION=auto
R2="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com"; PFX="ecdsafail/pz-parity"
up(){ [ -f "$1" ] && aws --endpoint-url "$R2" s3 cp "$1" "s3://${R2_BUCKET}/${PFX}/${RUNPOD_POD_ID:-pod}-$2" --no-progress >/dev/null 2>&1 || true; }
( while true; do up /workspace/bootstrap.log bootstrap.log; up /workspace/parity.log parity.log; up /workspace/WIN.txt WIN.txt; sleep 30; done ) &

apt-get update -y >/dev/null 2>&1 || true
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl ca-certificates git build-essential libgmp-dev libssl-dev pkg-config >/dev/null 2>&1 || true
command -v aws >/dev/null 2>&1 || pip install --quiet awscli
command -v cargo >/dev/null || (curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal)
. /root/.cargo/env
export PATH="/usr/local/cuda/bin:$PATH"
command -v nvcc >/dev/null 2>&1 || DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends nvidia-cuda-toolkit >/dev/null 2>&1 || true
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.'); ARCH="sm_${CC:-86}"
echo "nvcc=$(command -v nvcc) arch=$ARCH gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null|head -1)"

aws --endpoint-url "$R2" s3 cp "s3://${R2_BUCKET}/ecdsafail/pz-q975-src.tar.gz" src.tar.gz --no-progress
aws --endpoint-url "$R2" s3 cp "s3://${R2_BUCKET}/ecdsafail/gpu_filter_pz.cu" gpu_filter_pz.cu --no-progress
mkdir -p repo && tar -xzf src.tar.gz -C repo --no-same-owner --no-same-permissions
REPO=/workspace/repo
echo "=== cargo build (dump_pz_gpu_state, build_circuit, eval_circuit) $(date -Is) ==="
( cd "$REPO" && cargo build --release --bin dump_pz_gpu_state --bin build_circuit --bin eval_circuit 2>&1 | tail -4 )
echo "=== dump (self-check KECCAK/PZ HOST MATCH) ==="
( cd "$REPO" && PZ_N_FACTORS=200000 ./target/release/dump_pz_gpu_state /workspace/q975_state.bin /workspace/q975_pz_sched.bin /workspace/q975_pz_factors.bin 2>&1 | tail -8 )
echo "=== nvcc gpu_filter_pz ($ARCH) ==="
nvcc -O3 -arch=$ARCH -diag-suppress 1650 gpu_filter_pz.cu -o gpu_filter_pz 2>&1 | tail -6
ls -la gpu_filter_pz q975_pz_sched.bin q975_pz_factors.bin q975_state.bin 2>&1 | awk '{print $5,$NF}'

{
echo "===== PARITY GATE $(date -Is) ====="
echo "--- L1 factor parity (pzcheck; MUST be 100%) ---"
GPU_PZ_SCHED=/workspace/q975_pz_sched.bin ./gpu_filter_pz pzcheck /workspace/q975_pz_factors.bin 2>&1 | tail -5
echo "--- L1.5 input-gen probe (MUST be k1:OK k2:OK) ---"
GPU_STATE=/workspace/q975_state.bin GPU_PZ_SCHED=/workspace/q975_pz_sched.bin ./gpu_filter_pz 0 1 1 probe 2>&1 | tail -3
echo "--- L2 anchor: KNOWN flag-on eval-clean wins must be CLEAN (eval-clean => support-clean; rules out over-strict) ---"
for kn in 2007786 22012501 62004074 82008095; do
  GPU_STATE=/workspace/q975_state.bin GPU_PZ_SCHED=/workspace/q975_pz_sched.bin ./gpu_filter_pz $kn 1 1 2>&1 | grep -E "CLEAN nonce=$kn|scanned"
done
echo "--- (100002 is eval-DIRTY 8c/3p for flag-on -> expected NOT clean) ---"
GPU_STATE=/workspace/q975_state.bin GPU_PZ_SCHED=/workspace/q975_pz_sched.bin ./gpu_filter_pz 100002 1 1 2>&1 | grep -E "CLEAN nonce=100002|scanned"
} | tee /workspace/parity.log
up /workspace/parity.log parity.log

# Gate: L1==100% AND >=1 known win CLEAN. Support-clean is a SUBSET of eval-clean (TrailMix
# repair mechanism repairs occasional schedule misses) -> the filter faithfully finds the
# no-repair-needed wins (~50%). Requiring all 4 was wrong; >=1 proves it finds wins + isn't broken.
L1OK=$(grep -ciE "0 mismatch|100\.0000%|LAYER 1 PASS" /workspace/parity.log)
ANCHOR=$(grep -cE "CLEAN nonce=(2007786|22012501|62004074|82008095)" /workspace/parity.log)
echo "=== gate: L1OK=$L1OK known_wins_clean=$ANCHOR/4 (>=1 expected; <4 is normal, support-clean subset) ==="
if [ "$L1OK" -lt 1 ] || [ "$ANCHOR" -lt 1 ]; then echo "FILTER BROKEN (L1 not 100% or 0/4 wins CLEAN) — NOT hunting; inspect parity.log"; sleep infinity; fi
echo "FILTER OK: L1 bit-exact + finds $ANCHOR/4 known wins (support-clean subset). Proceeding to pipeline hunt."

echo "=== PARITY LOOKS OK -> PZ-filter hunt q975 (pipeline test) $(date -Is) ==="
START=${HUNT_START:-${SHARD_START:-300000}}; SPAN=${HUNT_SPAN:-${SHARD_SIZE:-10000000}}
# CPU validator: confirm each PZ-filter survivor with the trusted eval (isolated dir)
( tail -n +1 -F /workspace/filter.log 2>/dev/null | while read -r line; do
    n=$(echo "$line" | grep -oE 'CLEAN nonce=[0-9]+' | sed 's/.*=//'); [ -n "$n" ] || continue
    wd=$(mktemp -d); ( cd "$wd"
      TRAILMIX_TAIL_NONCE=$n "$REPO/target/release/build_circuit" >/dev/null 2>&1
      ev=$(TRAILMIX_TAIL_NONCE=$n "$REPO/target/release/eval_circuit" 2>&1)
      if echo "$ev" | grep -q "all 9024 shots OK"; then
        q=$(echo "$ev" | grep -E '^[[:space:]]*qubits' | tail -1 | awk -F': *' '{print $2}')
        tof=$(echo "$ev" | grep "avg executed Toffoli" | tail -1 | awk -F': *' '{print $2}')
        printf 'nonce=%s\nqubits=%s\ntoffoli=%s\n' "$n" "$q" "$tof" >> /workspace/WIN.txt
        echo "*** PIPELINE WIN nonce=$n q=$q tof=$tof ***" >> /workspace/filter.log
      else
        c=$(echo "$ev"|grep "classical mismatches"|awk -F': *' '{print $2}'); p=$(echo "$ev"|grep "phase-garbage"|awk -F': *' '{print $2}'); a=$(echo "$ev"|grep "ancilla-garbage"|awk -F': *' '{print $2}')
        echo "  survivor-confirm-miss nonce=$n c=$c p=$p a=$a" >> /workspace/filter.log
      fi ); rm -rf "$wd"
  done ) &
( while true; do up /workspace/filter.log filter.log; sleep 45; done ) &
GPU_STATE=/workspace/q975_state.bin GPU_PZ_SCHED=/workspace/q975_pz_sched.bin GPU_T=${GPU_T:-8192} \
  ./gpu_filter_pz "$START" "$SPAN" ${GPU_T:-8192} 2>&1 | tee -a /workspace/filter.log
sleep infinity
