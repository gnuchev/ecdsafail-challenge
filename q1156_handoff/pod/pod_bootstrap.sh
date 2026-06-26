#!/bin/bash
exec >>/workspace/bootstrap.log 2>&1
export HOME=/root DEBIAN_FRONTEND=noninteractive
echo "=== q1156 bootstrap $(date -Is) SHARD_START=${SHARD_START:-?} ==="
apt-get update -y >/dev/null 2>&1
apt-get install -y git python3 python3-pip build-essential curl ca-certificates unzip >/dev/null 2>&1
# robust awscli: ubuntu24.04 (the cached pytorch image) has no apt awscli -> fall back to the distro-independent v2 bundle
command -v aws >/dev/null 2>&1 || apt-get install -y awscli >/dev/null 2>&1
command -v aws >/dev/null 2>&1 || { curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscliv2.zip 2>/dev/null && ( cd /tmp && unzip -q -o awscliv2.zip && ./aws/install >/dev/null 2>&1 ); }
command -v aws >/dev/null 2>&1 || pip3 install --break-system-packages awscli >/dev/null 2>&1
export PATH=/usr/local/bin:$PATH
export AWS_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY" AWS_DEFAULT_REGION=auto
EP="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com"
HID="$(hostname)_${SHARD_START}"
stage(){ echo "$(date -Is) STAGE: $1" >> /workspace/bootstrap.log; aws s3 cp /workspace/bootstrap.log "s3://${R2_BUCKET}/ecdsafail/q1156_status/BOOT_${HID}.log" --endpoint-url "$EP" >/dev/null 2>&1; }
stage "awscli=$(command -v aws || echo MISSING) nvcc=$(command -v nvcc || echo MISSING)"
command -v cargo >/dev/null || (curl -sSf https://sh.rustup.rs | sh -s -- -y -q)
. /root/.cargo/env
cd /workspace
git clone https://github.com/ecdsafail/ecdsafail-challenge ec 2>&1 | tail -1
cd ec && git checkout 985eaecccc37353331213725f2c277c707db5954 2>&1 | tail -1
stage "cloned+checkout $(git rev-parse --short HEAD 2>/dev/null)"
rm -rf /workspace/pkg /workspace/pkg.tgz; mkdir -p /workspace/pkg
curl -fsSL --retry 6 --retry-delay 5 --retry-all-errors "$PKG_URL" -o /workspace/pkg.tgz
tar --no-same-owner -xzf /workspace/pkg.tgz -C /workspace/pkg
cp /workspace/pkg/dump_gpu_state.rs "$PWD/src/bin/dump_gpu_state.rs"
cp /workspace/pkg/eval_circuit.rs "$PWD/src/bin/eval_circuit.rs"
grep -q 'name = "dump_gpu_state"' Cargo.toml || printf '\n[[bin]]\nname = "dump_gpu_state"\npath = "src/bin/dump_gpu_state.rs"\n' >> Cargo.toml
stage "pkg ok ($(ls /workspace/pkg | tr '\n' ' ')) pkgsize=$(wc -c </workspace/pkg.tgz 2>/dev/null) driver_pipe=$(grep -c pipe=1 /workspace/pkg/pod_driver.sh 2>/dev/null); building..."
cargo build --release --bin build_circuit --bin eval_circuit --bin dump_gpu_state > /workspace/rust_build.log 2>&1
stage "build rc=$? :: $(tail -1 /workspace/rust_build.log)"
chmod +x /workspace/pkg/pod_driver.sh
nohup bash /workspace/pkg/pod_driver.sh >/workspace/driver.out 2>&1 &
stage "driver launched pid $!"
sleep infinity
