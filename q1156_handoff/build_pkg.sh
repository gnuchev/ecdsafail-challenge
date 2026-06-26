#!/usr/bin/env bash
set -e
H=/mnt/r/Coding/shor2/hunt_q1156
OUT=/mnt/r/Coding/shor2/robust
W=/mnt/r/Coding/shor2/q1156base
BW="$W/src/point_add/dead_coord3x_sched_notc.idx"
SEEDS="1001 2002 3003 4004 5005 6006 7007 8008 9009 1111 2222 3333 4444 5555 6666 7777 8888 9999 1234 5678 4321 8765 1357 2468"
echo "=== generate winhunt.idx = BitWonka (13766) UNION 1098 structural extra ==="
python3 - "$OUT" "$BW" "$H/winhunt.idx" $SEEDS <<'PY'
import sys
out,bw,outidx=sys.argv[1],sys.argv[2],sys.argv[3]; seeds=sys.argv[4:]
def load(p):
    s=set()
    for l in open(p):
        l=l.strip()
        if l and not l.startswith("idx"):
            try: s.add(int(l.split("\t")[0]))
            except: pass
    return s
B=load(bw); extra=load(f"{out}/Dfire0.idx")-B
fresh={g:0 for g in extra}
for N in seeds:
    m={}
    for l in open(f"{out}/fr_{N}.txt"):
        l=l.strip()
        if not l: continue
        a=l.split("\t")
        try: m[int(a[0])]=int(a[2])
        except: pass
    for g in extra: fresh[g]+= m[g] if g in m else 1000
struct=[g for g in extra if fresh[g]==0]
U=sorted(B | set(struct))
open(outidx,"w").write("\n".join(str(g) for g in U)+"\n")
print(f"BitWonka={len(B)} structural_extra={len(struct)} winhunt={len(U)} -> {outidx}")
PY
echo "=== assemble package ==="
P="$H/pkg"; rm -rf "$P"; mkdir -p "$P"
cp "$H/gpu_filter.cu" "$P/gpu_filter.cu"
cp "$H/winhunt.idx" "$P/winhunt.idx"
cp "$W/src/bin/dump_gpu_state.rs" "$P/dump_gpu_state.rs"
cp "$W/src/bin/eval_circuit.rs" "$P/eval_circuit.rs"
cp /mnt/r/Coding/shor2/gpu_hunt/dump_sched.py "$P/dump_sched.py"
cp "$H/pod_driver.sh" "$P/pod_driver.sh"
tar czf "$H/q1156pkg.tgz" -C "$P" .
echo "package: $(ls -la "$H/q1156pkg.tgz" | awk '{print $5}') bytes ; contents:"; tar tzf "$H/q1156pkg.tgz"
echo DONE
