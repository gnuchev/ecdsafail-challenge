# q946 PZ Filter Handoff

Lightweight community handoff for the ECDSA.fail q946/q947 PZ GPU filter work.

Start with:

```text
HANDOFF_ecdsafail_q946_pz.md
```

This package includes code and evidence logs only. It intentionally excludes
generated `ops.bin`, route dump `.bin` files, RunPod archives, and build outputs.

## Layout

```text
src/       CUDA filter, Rust dumper, schedule accessor reference
scripts/   bootstrap/parity script
evidence/  small logs from q946 parity, probes, and trusted eval samples
```

## Result

The CUDA recurrence filter passed q946 factor parity, but q946 recurrence
survivors did not become certificate-clean or trusted-clean in our cloud sample.
The highest-value follow-up is porting the full affine certificate to CUDA.

See `HANDOFF_ecdsafail_q946_pz.md` for details.
