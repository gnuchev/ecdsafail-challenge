# q946/q947 PZ GPU filter handoff

We are sharing a lightweight handoff for our ECDSA.fail q946/q947 PZ GPU filter
work:

```text
community-handoff-q946-pz-light/
```

It includes:

- CUDA recurrence filter
- Rust route-state dumper
- schedule accessor reference
- parity/bootstrap script
- small q946 evidence logs
- a top-level `HANDOFF_ecdsafail_q946_pz.md`

What worked:

- q946 route dump matched: `n_ops=241517278`, `n_qubits=946`.
- CUDA recurrence parity passed: `100000/100000`, mismatch `0`.
- Local probe got about `426 nonce/s`.

What failed:

- The CUDA filter models the weaker PZ recurrence gate, not the richer affine
  certificate used by q946/q947 fresh-support routes.
- Cloud scan reached about `55.8M` nonces and about `41.5k` recurrence
  survivors, but `0` certificate-clean candidates.
- Trusted eval samples were not clean: `1/0/0`, `8/1/0`, `4/3/0`, `6/3/0`,
  `10/4/0`.

Conclusion:

This is useful code and evidence, but q946 spend is not justified as-is. The
best improvement target is porting the full affine certificate to CUDA or
finding a better cheap ranking signal for recurrence survivors.
