// R2 swiss-army knife for the ecdsafail hunt. Reuses this project's @aws-sdk + .env.local creds.
// Usage: node r2tool.mjs list [prefix]
//        node r2tool.mjs put <localfile> <key>
//        node r2tool.mjs presign <key> [expiresSeconds]
//        node r2tool.mjs presign-put <key> [expiresSeconds]
import { S3Client, ListObjectsV2Command, PutObjectCommand, GetObjectCommand } from '@aws-sdk/client-s3';
import { getSignedUrl } from '@aws-sdk/s3-request-presigner';
import fs from 'fs';

for (const line of fs.readFileSync(new URL('./.env.local', import.meta.url), 'utf8').split(/\r?\n/)) {
  const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*)$/);
  if (m) process.env[m[1]] = m[2].trim().replace(/^["']|["']$/g, '');
}
const ACCOUNT = process.env.R2_ACCOUNT_ID;
const BUCKET = process.env.R2_BUCKET;
const c = new S3Client({
  endpoint: `https://${ACCOUNT}.r2.cloudflarestorage.com`,
  region: 'auto',
  requestChecksumCalculation: 'WHEN_REQUIRED',
  credentials: {
    accessKeyId: process.env.R2_ACCESS_KEY_ID || process.env.R2_ACCESS_KEY,
    secretAccessKey: process.env.R2_SECRET_ACCESS_KEY || process.env.R2_SECRET_KEY,
  },
});

const [cmd, a, b] = process.argv.slice(2);
if (cmd === 'list') {
  const r = await c.send(new ListObjectsV2Command({ Bucket: BUCKET, Prefix: a || 'ecdsafail/' }));
  for (const o of r.Contents || []) console.log(`${o.Size}\t${o.Key}`);
} else if (cmd === 'put') {
  await c.send(new PutObjectCommand({ Bucket: BUCKET, Key: b, Body: fs.readFileSync(a) }));
  console.log(`PUT ok ${a} -> s3://${BUCKET}/${b} (${fs.statSync(a).size} bytes)`);
} else if (cmd === 'presign') {
  const url = await getSignedUrl(c, new GetObjectCommand({ Bucket: BUCKET, Key: a }), { expiresIn: Number(b) || 604800 });
  console.log(url);
} else if (cmd === 'presign-put') {
  const url = await getSignedUrl(c, new PutObjectCommand({ Bucket: BUCKET, Key: a }), { expiresIn: Number(b) || 604800 });
  console.log(url);
} else if (cmd === 'get') {
  const r = await c.send(new GetObjectCommand({ Bucket: BUCKET, Key: a }));
  const chunks = []; for await (const ch of r.Body) chunks.push(Buffer.from(ch));
  fs.writeFileSync(b, Buffer.concat(chunks));
  console.log(`GET ok ${a} -> ${b} (${Buffer.concat(chunks).length} bytes)`);
} else if (cmd === 'cat') {
  const r = await c.send(new GetObjectCommand({ Bucket: BUCKET, Key: a }));
  const chunks = []; for await (const ch of r.Body) chunks.push(Buffer.from(ch));
  process.stdout.write(Buffer.concat(chunks).toString('utf8'));
} else {
  console.error('unknown cmd'); process.exit(1);
}
