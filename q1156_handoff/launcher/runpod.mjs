// RunPod launcher for the FUSION hunt fleet. Reuses .env.local creds + the REST v1 API.
// Usage: node runpod.mjs template <id>
//        node runpod.mjs list
//        node runpod.mjs terminate <podId>
//        node runpod.mjs launch <bootstrapUrl> <count> <shardBase> <shardSpan>
import fs from 'fs';
for (const line of fs.readFileSync(new URL('./.env.local', import.meta.url), 'utf8').split(/\r?\n/)) {
  const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*)$/);
  if (m) process.env[m[1]] = m[2].trim().replace(/^["']|["']$/g, '');
}
const KEY = process.env.RUNPOD_API_KEY, BASE = 'https://rest.runpod.io/v1';
async function rp(method, path, body) {
  const r = await fetch(`${BASE}${path}`, {
    method,
    headers: { Authorization: `Bearer ${KEY}`, ...(body ? { 'Content-Type': 'application/json' } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  const t = await r.text();
  let d; try { d = t ? JSON.parse(t) : {}; } catch { d = { raw: t }; }
  if (!r.ok) throw new Error(`${method} ${path} -> ${r.status}: ${d.message || d.error || t}`);
  return d;
}
const args = process.argv.slice(2), cmd = args[0];
function costAllowed(p) {
  if (!process.env.HUNT_MIN_COST && !process.env.HUNT_MAX_COST) return { ok: true };
  const cost = Number(p.costPerHr);
  const min = process.env.HUNT_MIN_COST ? Number(process.env.HUNT_MIN_COST) : -Infinity;
  const max = process.env.HUNT_MAX_COST ? Number(process.env.HUNT_MAX_COST) : Infinity;
  if (!Number.isFinite(cost)) return { ok: false, reason: 'unknown cost' };
  if (cost < min || cost > max) return { ok: false, reason: `$${cost}/hr outside ${min === -Infinity ? '-inf' : min}..${max === Infinity ? 'inf' : max}` };
  return { ok: true };
}
function addPodEnv(env) {
  for (const [key, value] of Object.entries(process.env)) {
    if (key.startsWith('HUNT_POD_') && value !== undefined) env[key.slice('HUNT_POD_'.length)] = value;
  }
}
if (cmd === 'template') {
  console.log(JSON.stringify(await rp('GET', '/templates/' + args[1]), null, 2));
} else if (cmd === 'list') {
  const d = await rp('GET', '/pods');
  const arr = Array.isArray(d) ? d : (d.pods || d.data || []);
  console.log(`pods: ${arr.length}`);
  for (const p of arr) console.log(`${p.id}\t${p.desiredStatus}\t$${p.costPerHr ?? '?'}/hr\t${(p.gpu && (p.gpu.id || p.gpu.displayName)) || ''}\t${p.name || ''}`);
} else if (cmd === 'terminate') {
  await rp('DELETE', '/pods/' + args[1]); console.log('terminated ' + args[1]);
} else if (cmd === 'launch') {
  const bootstrapUrl = args[1], count = Number(args[2]), shardBase = BigInt(args[3]), span = BigInt(args[4]);
  let pubkey = ''; try { pubkey = fs.readFileSync(process.env.HOME + '/.ssh/id_ed25519.pub', 'utf8').trim(); } catch {}
  const gpus = (process.env.HUNT_GPU_IDS || 'NVIDIA GeForce RTX 3090,NVIDIA RTX A5000,NVIDIA GeForce RTX 4090,NVIDIA GeForce RTX 4080,NVIDIA GeForce RTX 3080 Ti').split(',');
  const startCmd = `set -e; if ! command -v curl >/dev/null 2>&1; then export DEBIAN_FRONTEND=noninteractive; apt-get update; apt-get install -y --no-install-recommends ca-certificates curl; fi; mkdir -p /workspace; for i in 1 2 3 4 5 6; do curl -fsSL --retry 5 --retry-delay 5 --retry-all-errors '${bootstrapUrl}' -o /workspace/b.sh && [ -s /workspace/b.sh ] && break; sleep 8; done; bash /workspace/b.sh`;
  const ids = [];
  for (let i = 0; i < count; i++) {
    const ss = (shardBase + span * BigInt(i)).toString();
    const env = {
      R2_ACCOUNT_ID: process.env.R2_ACCOUNT_ID,
      R2_ACCESS_KEY_ID: process.env.R2_ACCESS_KEY_ID || process.env.R2_ACCESS_KEY,
      R2_SECRET_ACCESS_KEY: process.env.R2_SECRET_ACCESS_KEY || process.env.R2_SECRET_KEY,
      R2_BUCKET: process.env.R2_BUCKET,
      SHARD_START: ss, SHARD_SIZE: span.toString(), SUBSHARD: '500000', CHUNK: '500000',
      ROUTE_CFG: process.env.HUNT_ROUTE_CFG || 'DIALOG_FUSE_C_FORM=1 DIALOG_FUSE_X_RESTORE=1',
      BEST: process.env.HUNT_BEST || '1677861900',
      EVAL_FAST_REJECT: '1',
    };
    if (process.env.HUNT_THREADS) env.HUNT_THREADS = process.env.HUNT_THREADS;
    addPodEnv(env);
    if (pubkey) env.PUBLIC_KEY = pubkey;
    const base = {
      name: `${process.env.HUNT_NAME_PREFIX || 'fuse'}-${i}-${ss}`, computeType: 'GPU',
      cloudType: process.env.HUNT_CLOUD || 'COMMUNITY',
      gpuCount: 1, gpuTypePriority: 'availability',
      containerDiskInGb: Number(process.env.HUNT_DISK || 50), volumeInGb: Number(process.env.HUNT_VOLUME || 40),
      ports: ['22/tcp'], supportPublicIp: true,
      interruptible: (process.env.HUNT_SPOT || '1') === '1',
      dockerStartCmd: ['bash', '-lc', startCmd],
      env,
    };
    if (process.env.RUNPOD_TEMPLATE_ID && process.env.HUNT_USE_TEMPLATE === '1') base.templateId = process.env.RUNPOD_TEMPLATE_ID;
    else base.imageName = process.env.HUNT_IMAGE || 'runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404';
    let ok = false, lastErr = '';
    for (const g of gpus) {
      try {
        const p = await rp('POST', '/pods', { ...base, gpuTypeIds: [g] });
        const allowed = costAllowed(p);
        if (!allowed.ok) {
          await rp('DELETE', '/pods/' + p.id).catch(() => {});
          console.log(`REJECT pod ${p.id} gpu="${g}" shard=${ss} $${p.costPerHr ?? '?'}/hr: ${allowed.reason}`);
          lastErr = allowed.reason;
          continue;
        }
        ids.push({ id: p.id, gpu: g, shard: ss, cost: p.costPerHr });
        console.log(`OK pod ${p.id} gpu="${g}" shard=${ss} $${p.costPerHr ?? '?'}/hr`); ok = true; break;
      } catch (e) { lastErr = e.message; }
    }
    if (!ok) console.log(`FAIL pod ${i} shard=${ss}: ${lastErr}`);
  }
  if (ids.length) fs.appendFileSync('R:/Coding/shor2/tools/fuse_pods.txt', ids.map((x) => `${x.id} ${x.shard} ${x.gpu}`).join('\n') + '\n');
  console.log(`\nlaunched ${ids.length}/${count}; ~$${ids.reduce((s, x) => s + (Number(x.cost) || 0), 0).toFixed(2)}/hr; ids -> tools/fuse_pods.txt`);
} else if (cmd === 'stage2') {
  // Screen-accelerated tcut reclaim fleet: Codex bootstrap + cascade stage-2 screen (512,2048,9024).
  // Requires env TOOLKIT_URL, DRIVER_URL, SCREEN_SRC_URL (presigned). On-demand + known-good image by default.
  const bootstrapUrl = args[1], count = Number(args[2]), shardBase = BigInt(args[3]), span = BigInt(args[4]);
  for (const k of ['TOOLKIT_URL', 'DRIVER_URL', 'SCREEN_SRC_URL']) if (!process.env[k]) { console.error(`missing env ${k}`); process.exit(2); }
  let pubkey = ''; try { pubkey = fs.readFileSync(process.env.HOME + '/.ssh/id_ed25519.pub', 'utf8').trim(); } catch {}
  const gpus = (process.env.HUNT_GPU_IDS || 'NVIDIA GeForce RTX 3090,NVIDIA RTX A5000,NVIDIA GeForce RTX 4090,NVIDIA GeForce RTX 4080,NVIDIA GeForce RTX 3080 Ti').split(',');
  const startCmd = `set -e; if ! command -v curl >/dev/null 2>&1; then export DEBIAN_FRONTEND=noninteractive; apt-get update; apt-get install -y --no-install-recommends ca-certificates curl; fi; mkdir -p /workspace; for i in 1 2 3 4 5 6; do curl -fsSL --retry 5 --retry-delay 5 --retry-all-errors '${bootstrapUrl}' -o /workspace/b.sh && [ -s /workspace/b.sh ] && break; sleep 8; done; bash /workspace/b.sh`;
  const ids = [];
  for (let i = 0; i < count; i++) {
    const ss = (shardBase + span * BigInt(i)).toString();
    const env = {
      R2_ACCOUNT_ID: process.env.R2_ACCOUNT_ID,
      R2_ACCESS_KEY_ID: process.env.R2_ACCESS_KEY_ID || process.env.R2_ACCESS_KEY,
      R2_SECRET_ACCESS_KEY: process.env.R2_SECRET_ACCESS_KEY || process.env.R2_SECRET_KEY,
      R2_BUCKET: process.env.R2_BUCKET,
      TOOLKIT_URL: process.env.TOOLKIT_URL, DRIVER_URL: process.env.DRIVER_URL, SCREEN_SRC_URL: process.env.SCREEN_SRC_URL,
      FRONTIER_REF: process.env.HUNT_FRONTIER_REF || '84d5b0e9e7ba9040f29938a994c58f38b701d102',
      SHARD_START: ss, SHARD_SIZE: span.toString(),
      SUBSHARD: process.env.HUNT_SUBSHARD || '500000', CHUNK: process.env.HUNT_CHUNK || '500000',
      ROUTE_CFG: process.env.HUNT_ROUTE_CFG || 'DIALOG_GCD_APPLY_CLEAN_COMPARE_BITS=18 KAL_FOLD_CARRY_TRUNC_W=17 SQUARE_ROW_WINDOW_CLEAN_COMPARE_BITS=17',
      BEST: process.env.HUNT_BEST || '1676067120',
      SCREEN_STAGE_SHOTS: process.env.HUNT_SCREEN_STAGE_SHOTS || '512,2048,9024',
      EVAL_FAST_REJECT: '1',
    };
    addPodEnv(env);
    if (pubkey) env.PUBLIC_KEY = pubkey;
    const base = {
      name: `s2-${i}-${ss}`, computeType: 'GPU', cloudType: process.env.HUNT_CLOUD || 'COMMUNITY',
      gpuCount: 1, gpuTypePriority: 'availability',
      containerDiskInGb: Number(process.env.HUNT_DISK || 50), volumeInGb: Number(process.env.HUNT_VOLUME || 40),
      ports: ['22/tcp'], supportPublicIp: true,
      interruptible: (process.env.HUNT_SPOT || '0') === '1',
      imageName: process.env.HUNT_IMAGE || 'runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404',
      dockerStartCmd: ['bash', '-lc', startCmd], env,
    };
    let ok = false, lastErr = '';
    for (const g of gpus) {
      try {
        const p = await rp('POST', '/pods', { ...base, gpuTypeIds: [g] });
        const allowed = costAllowed(p);
        if (!allowed.ok) {
          await rp('DELETE', '/pods/' + p.id).catch(() => {});
          console.log(`REJECT pod ${p.id} gpu="${g}" shard=${ss} $${p.costPerHr ?? '?'}/hr: ${allowed.reason}`);
          lastErr = allowed.reason;
          continue;
        }
        ids.push({ id: p.id, gpu: g, shard: ss, cost: p.costPerHr });
        console.log(`OK pod ${p.id} gpu="${g}" shard=${ss} $${p.costPerHr ?? '?'}/hr`); ok = true; break;
      } catch (e) { lastErr = e.message; }
    }
    if (!ok) console.log(`FAIL pod ${i} shard=${ss}: ${lastErr}`);
  }
  if (ids.length) fs.appendFileSync('R:/Coding/shor2/tools/stage2_pods.txt', ids.map((x) => `${x.id} ${x.shard} ${x.gpu}`).join('\n') + '\n');
  console.log(`\nlaunched ${ids.length}/${count}; ~$${ids.reduce((s, x) => s + (Number(x.cost) || 0), 0).toFixed(2)}/hr; ids -> tools/stage2_pods.txt`);
}
