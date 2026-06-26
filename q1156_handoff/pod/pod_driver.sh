#!/bin/bash
# q1156 hunt driver: FAST_SCREEN cascade + 100K bands + per-band cleanness ladder.
exec >>/workspace/driver.log 2>&1
export HOME=/root PATH=/root/.cargo/bin:/usr/local/cuda/bin:$PATH
EC=/workspace/ec; PKG=/workspace/pkg
BIN="$EC/target/release"; IDX="$PKG/winhunt.idx"
BAND=${BAND:-100000}
export AWS_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY" AWS_DEFAULT_REGION=auto
EP="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com"
HOSTID="$(hostname)_${SHARD_START}"
echo "=== driver start $(date -Is) SHARD_START=$SHARD_START host=$HOSTID FAST_SCREEN band=$BAND ==="
set -e
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
nvcc -O3 -arch=sm_${arch} -diag-suppress 1650 -diag-suppress 177 "$PKG/gpu_filter.cu" -o /workspace/gpu_filter
echo "gpu_filter built arch=$arch"
d=$(mktemp -d); ( cd "$d"; DROP_DEAD_IDX_FILE="$IDX" DIALOG_TAIL_NONCE=200060214302 "$BIN/dump_gpu_state" /workspace/state.bin ) 2>&1 | grep -i keccak; rm -rf "$d"
python3 "$PKG/dump_sched.py" "$EC/src/point_add/trailmix_ludicrous/schedule.rs" /workspace/sched.bin | tail -1
set +e
hb(){ aws s3 cp /workspace/driver.log "s3://${R2_BUCKET}/ecdsafail/q1156_status/${HOSTID}.log" --endpoint-url "$EP" >/dev/null 2>&1; }
eval_one(){
  local N="$1"; [ -z "$N" ] && return
  local d; d=$(mktemp -d); ( cd "$d"
    DROP_DEAD_IDX_FILE="$IDX" DIALOG_TAIL_NONCE="$N" "$BIN/build_circuit" >/dev/null 2>&1
    R=$(SCREEN_SHOTS=512,2048 "$BIN/eval_circuit" 2>&1)
    if echo "$R" | grep -q "SCREEN-DIRTY at 512"; then echo far >> /workspace/cats.txt
    elif echo "$R" | grep -q "SCREEN-DIRTY at 2048"; then echo close512 >> /workspace/cats.txt
    else
      cm=$(echo "$R"|grep -oE "classical mismatches *: *[0-9]+"|grep -oE "[0-9]+$")
      pg=$(echo "$R"|grep -oE "phase-garbage batches *: *[0-9]+"|grep -oE "[0-9]+$")
      ag=$(echo "$R"|grep -oE "ancilla-garbage batches *: *[0-9]+"|grep -oE "[0-9]+$")
      tof=$(echo "$R"|grep -oE "avg executed Toffoli[^0-9]*[0-9.]+"|grep -oE "[0-9.]+$")
      if [ "$cm" = "0" ] && [ "$pg" = "0" ] && [ "$ag" = "0" ]; then
        echo win >> /workspace/cats.txt
        score=$(python3 -c "print(round(float('$tof'))*1156)" 2>/dev/null)
        echo "WIN nonce=$N avg_tof=$tof score=$score host=$HOSTID" > /workspace/WIN_$N.txt
        aws s3 cp /workspace/WIN_$N.txt "s3://${R2_BUCKET}/ecdsafail/q1156_wins/WIN_$N.txt" --endpoint-url "$EP" 2>&1 | tail -1
        echo "*** WIN nonce=$N tof=$tof score=$score ***"
      else echo "close2048($cm)" >> /workspace/cats.txt; fi
    fi )
  rm -rf "$d"
}
export -f eval_one; export BIN IDX R2_BUCKET R2_ACCOUNT_ID AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_DEFAULT_REGION EP HOSTID
# ── double-buffered pipeline: GPU filters band N+1 while CPU evals band N (GPU never idles) ──
run_filter(){ # $1=start -> writes /workspace/surv.$1.txt (one survivor nonce per line)
  GPU_SCHED=/workspace/sched.bin GPU_STATE=/workspace/state.bin /workspace/gpu_filter "$1" "$BAND" 16384 2>/dev/null \
    | grep -oE "CLEAN nonce=[0-9]+" | sed 's/CLEAN nonce=//' > "/workspace/surv.$1.txt" || true
}
END=$((SHARD_START + SHARD_SIZE)); tot=0; zero=0
cur=$SHARD_START
run_filter "$cur" & fpid=$!                                   # prime: GPU starts band 0 immediately
while [ "$cur" -lt "$END" ]; do
  wait "$fpid"                                                # this band's GPU filter finished
  mv -f "/workspace/surv.$cur.txt" /workspace/surv_eval.txt 2>/dev/null
  nxt=$((cur+BAND))
  [ "$nxt" -lt "$END" ] && { run_filter "$nxt" & fpid=$!; }   # GPU starts NEXT band now...
  : > /workspace/cats.txt                                     # ...while the CPU evals THIS band (overlap)
  ns=$(wc -l < /workspace/surv_eval.txt 2>/dev/null || echo 0)
  if [ "${ns:-0}" -eq 0 ]; then zero=$((zero+1)); else zero=0; fi
  if [ "$zero" -ge 3 ]; then echo "$(date +%H:%M:%S) FILTER-BROKEN surv=0 x$zero shard $SHARD_START -> exit"; hb; kill "$fpid" 2>/dev/null; exit 1; fi
  xargs -P "$(nproc)" -I {} bash -c 'eval_one "$@"' _ {} < /workspace/surv_eval.txt 2>/dev/null
  far=$(grep -c far /workspace/cats.txt 2>/dev/null||echo 0); c5=$(grep -c close512 /workspace/cats.txt 2>/dev/null||echo 0)
  c2=$(grep -c close2048 /workspace/cats.txt 2>/dev/null||echo 0); w=$(grep -c '^win' /workspace/cats.txt 2>/dev/null||echo 0)
  tot=$((tot+BAND)); cur=$nxt
  echo "$(date +%H:%M:%S) scanned+=$BAND total=$tot surv=$ns far=$far close512=$c5 close2048=$c2 win=$w pipe=1"
  hb
done
echo "=== driver DONE shard $SHARD_START total=$tot ==="; hb
sleep infinity
