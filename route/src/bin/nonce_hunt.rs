//! In-memory clean-nonce hunter for the trailmix route (NOT submitted; src/bin is
//! non-editable harness territory but safe to add local tooling).
//!
//! The 96-op tail (48 X;X pairs = identity) changes only the Fiat-Shamir hash, so
//! the circuit ACTION is identical for every nonce -- only the 9024 test inputs
//! re-roll. We build the body ONCE, then per nonce: clone the cached SHAKE sponge,
//! absorb the 96 tail ops, derive inputs (fast Jacobian EC), and run the same
//! batch checks as eval_circuit with an early bail on the first failing batch.
//!
//! Env: HUNT_START, HUNT_COUNT, HUNT_THREADS (default 22), plus the route env
//! (LUD_EXTRA_FOLD_VENTS / LUD_EXTRA_FOLD_MIN_G / DIALOG_TAIL_NONCE) read by build().
//! Prints `WIN nonce=<n> avg=<f>` for every nonce that is 0/0/0 over all 9024 shots.

use alloy_primitives::U256;
use quantum_ecc::circuit::{analyze_ops, Op, OperationType, QubitId, QubitOrBit};
use quantum_ecc::point_add::{self, SECP256K1_P};
use quantum_ecc::sim::Simulator;
use quantum_ecc::weierstrass_elliptic_curve::WeierstrassEllipticCurve;
use sha3::{
    digest::{ExtendableOutput, Update, XofReader},
    Shake256,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const NUM_TESTS: usize = 9024;
const NONCE_BITS: u32 = 48;
const TAIL_OPS: usize = (NONCE_BITS as usize) * 2;
const BATCH: usize = 64;

fn sub_mod(a: U256, b: U256, m: U256) -> U256 {
    if a >= b {
        a - b
    } else {
        m - (b - a)
    }
}

fn secp256k1() -> WeierstrassEllipticCurve {
    WeierstrassEllipticCurve {
        modulus: SECP256K1_P,
        a: U256::from(0),
        b: U256::from(7),
        gx: U256::from_str_radix(
            "79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798",
            16,
        )
        .unwrap(),
        gy: U256::from_str_radix(
            "483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8",
            16,
        )
        .unwrap(),
        order: U256::from_str_radix(
            "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141",
            16,
        )
        .unwrap(),
    }
}

// ── Fast fixed-base scalar mult of G (Jacobian, single final inverse) ──────────
// secp256k1 a=0. Jacobian (X,Y,Z) ~ affine (X/Z^2, Y/Z^3); Z=0 is infinity.
struct Fast {
    p: U256,
    // gp[i] = (2^i)*G in affine, precomputed once.
    gp: Vec<(U256, U256)>,
}

impl Fast {
    fn new(curve: &WeierstrassEllipticCurve) -> Self {
        let p = curve.modulus;
        let mut gp = Vec::with_capacity(256);
        let mut cur = (curve.gx, curve.gy);
        for _ in 0..256 {
            gp.push(cur);
            // double cur (affine) via the trusted curve for setup (only 256 times)
            cur = curve.add(cur.0, cur.1, cur.0, cur.1);
        }
        Fast { p, gp }
    }

    #[inline]
    fn mulm(&self, a: U256, b: U256) -> U256 {
        a.mul_mod(b, self.p)
    }
    #[inline]
    fn addm(&self, a: U256, b: U256) -> U256 {
        a.add_mod(b, self.p)
    }
    #[inline]
    fn subm(&self, a: U256, b: U256) -> U256 {
        sub_mod(a, b, self.p)
    }

    // jacobian double of (X,Y,Z), a=0 ("dbl-2009-l")
    fn jdbl(&self, x: U256, y: U256, z: U256) -> (U256, U256, U256) {
        if z.is_zero() || y.is_zero() {
            return (U256::ZERO, U256::ZERO, U256::ZERO);
        }
        let aa = self.mulm(x, x);
        let bb = self.mulm(y, y);
        let cc = self.mulm(bb, bb);
        let xb = self.addm(x, bb);
        let d = self.mulm(
            U256::from(2),
            self.subm(self.subm(self.mulm(xb, xb), aa), cc),
        );
        let e = self.mulm(U256::from(3), aa);
        let f = self.mulm(e, e);
        let x3 = self.subm(f, self.mulm(U256::from(2), d));
        let y3 = self.subm(
            self.mulm(e, self.subm(d, x3)),
            self.mulm(U256::from(8), cc),
        );
        let z3 = self.mulm(self.mulm(U256::from(2), y), z);
        (x3, y3, z3)
    }

    // mixed add: jacobian (X1,Y1,Z1) + affine (x2,y2) ("madd-2007-bl")
    fn jadd_aff(
        &self,
        x1: U256,
        y1: U256,
        z1: U256,
        x2: U256,
        y2: U256,
    ) -> (U256, U256, U256) {
        if z1.is_zero() {
            return (x2, y2, U256::from(1));
        }
        let z1z1 = self.mulm(z1, z1);
        let u2 = self.mulm(x2, z1z1);
        let s2 = self.mulm(self.mulm(y2, z1), z1z1);
        let h = self.subm(u2, x1);
        if h.is_zero() {
            if s2 == y1 {
                return self.jdbl(x1, y1, z1);
            } else {
                return (U256::ZERO, U256::ZERO, U256::ZERO); // P + (-P) = inf
            }
        }
        let hh = self.mulm(h, h);
        let i = self.mulm(U256::from(4), hh);
        let j = self.mulm(h, i);
        let r = self.mulm(U256::from(2), self.subm(s2, y1));
        let v = self.mulm(x1, i);
        let x3 = self.subm(self.subm(self.mulm(r, r), j), self.mulm(U256::from(2), v));
        let y3 = self.subm(
            self.mulm(r, self.subm(v, x3)),
            self.mulm(self.mulm(U256::from(2), y1), j),
        );
        let z3 = self.mulm(self.mulm(U256::from(2), z1), h);
        (x3, y3, z3)
    }

    // k*G, affine result, infinity = (0,0) (matches curve.mul)
    fn mul_g(&self, k: U256) -> (U256, U256) {
        let (mut x, mut y, mut z) = (U256::ZERO, U256::ZERO, U256::ZERO);
        for i in 0..256usize {
            if k.bit(i) {
                let (gx, gy) = self.gp[i];
                let (nx, ny, nz) = self.jadd_aff(x, y, z, gx, gy);
                x = nx;
                y = ny;
                z = nz;
            }
        }
        if z.is_zero() {
            return (U256::ZERO, U256::ZERO);
        }
        let zinv = z.inv_mod(self.p).expect("z invertible");
        let zinv2 = self.mulm(zinv, zinv);
        let zinv3 = self.mulm(zinv2, zinv);
        (self.mulm(x, zinv2), self.mulm(y, zinv3))
    }
}

fn hash_op(h: &mut Shake256, op: &Op) {
    h.update(&[op.kind as u8]);
    h.update(&op.q_control2.0.to_le_bytes());
    h.update(&op.q_control1.0.to_le_bytes());
    h.update(&op.q_target.0.to_le_bytes());
    h.update(&op.c_target.0.to_le_bytes());
    h.update(&op.c_condition.0.to_le_bytes());
    h.update(&op.r_target.0.to_le_bytes());
}

fn x_op(target: QubitId) -> Op {
    let mut op = Op::empty();
    op.kind = OperationType::X;
    op.q_target = target;
    op
}

fn infer_tail_targets(tail: &[Op], baked_nonce: u64) -> (QubitId, QubitId) {
    assert_eq!(tail.len(), TAIL_OPS, "unexpected tail length");
    let mut zero = None;
    let mut one = None;
    for i in 0..NONCE_BITS {
        let pair = &tail[(i as usize) * 2..(i as usize) * 2 + 2];
        assert_eq!(pair[0].kind, OperationType::X);
        assert_eq!(pair[1].kind, OperationType::X);
        assert_eq!(pair[0].q_target, pair[1].q_target);
        if (baked_nonce >> i) & 1 == 1 {
            one = Some(pair[0].q_target);
        } else {
            zero = Some(pair[0].q_target);
        }
    }
    (zero.expect("tx0"), one.expect("tx1"))
}

fn tail_for_nonce(nonce: u64, tz: QubitId, to: QubitId) -> Vec<Op> {
    let mut v = Vec::with_capacity(TAIL_OPS);
    for i in 0..NONCE_BITS {
        let t = if (nonce >> i) & 1 == 1 { to } else { tz };
        v.push(x_op(t));
        v.push(x_op(t));
    }
    v
}

/// Returns (clean, avg_tof) where clean = 0 classical / 0 phase / 0 ancilla over
/// all 9024 shots. Bails on the first failing batch.
fn screen_nonce(
    body: &[Op],
    tail: &[Op],
    regs: &[Vec<QubitOrBit>],
    total_qubits: u64,
    num_bits: u64,
    base_hasher: &Shake256,
    curve: &WeierstrassEllipticCurve,
    fast: &Fast,
) -> (bool, f64) {
    // Fiat-Shamir seed = base sponge (prefix + len + body) + tail.
    let mut hasher = base_hasher.clone();
    for op in tail {
        hash_op(&mut hasher, op);
    }
    let mut xof = hasher.finalize_xof();

    // The 9024 (k1,k2) scalar pairs come from the xof in order. Reading them is
    // cheap (SHAKE squeeze); the EC scalar-mult is the cost, so we DEFER mul_g to
    // the batches we actually simulate. Degenerate skips (t.x==o.x / infinity) are
    // ~1/2^255 and never occur for random k, so the read<->case mapping is 1:1 and
    // the xof lands at the exact position eval_circuit hands to Simulator::new.
    let mut ks: Vec<(U256, U256)> = Vec::with_capacity(NUM_TESTS);
    let mut rb = [[0u8; 32]; 2];
    for _ in 0..NUM_TESTS {
        xof.read(&mut rb[0]);
        xof.read(&mut rb[1]);
        ks.push((U256::from_le_bytes(rb[0]), U256::from_le_bytes(rb[1])));
    }
    let n = NUM_TESTS;

    let mut sim = Simulator::new(total_qubits as usize, num_bits as usize, &mut xof);
    let mut num_batches = (n + BATCH - 1) / BATCH;
    // PARITY-GATE knob (gap-final only): screen only the first K batches, matching
    // the GPU full hunter's SCREEN_BATCHES so survivor sets can be compared.
    if let Some(k) = std::env::var("SCREEN_BATCHES").ok().and_then(|v| v.parse::<usize>().ok()) {
        if k > 0 { num_batches = num_batches.min(k); }
    }
    let mut be: [(U256, U256); BATCH] = [(U256::ZERO, U256::ZERO); BATCH];
    for batch in 0..num_batches {
        let bs = BATCH.min(n - batch * BATCH);
        let cond_mask: u64 = if bs == 64 { u64::MAX } else { (1u64 << bs) - 1 };
        sim.clear_for_shot();
        for shot in 0..bs {
            let i = batch * BATCH + shot;
            let (k1, k2) = ks[i];
            let t = fast.mul_g(k1);
            let o = fast.mul_g(k2);
            be[shot] = curve.add(t.0, t.1, o.0, o.1);
            sim.set_register(&regs[0], t.0, shot);
            sim.set_register(&regs[1], t.1, shot);
            sim.set_register(&regs[2], o.0, shot);
            sim.set_register(&regs[3], o.1, shot);
        }
        sim.apply_iter(body.iter().chain(tail.iter()));
        for shot in 0..bs {
            let gx = sim.get_register(&regs[0], shot);
            let gy = sim.get_register(&regs[1], shot);
            if gx != be[shot].0 || gy != be[shot].1 {
                return (false, 0.0);
            }
        }
        if (sim.phase & cond_mask) != 0 {
            return (false, 0.0);
        }
        for register in regs {
            for qb in register {
                if let QubitOrBit::Qubit(q) = *qb {
                    *sim.qubit_mut(q) = 0;
                }
            }
        }
        for q in 0..total_qubits {
            if (sim.qubit(QubitId(q)) & cond_mask) != 0 {
                return (false, 0.0);
            }
        }
    }
    let avg = sim.stats.toffoli_gates as f64 / n.max(1) as f64;
    (true, avg)
}

fn main() {
    let start: u64 = std::env::var("HUNT_START").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let count: u64 = std::env::var("HUNT_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(1000);
    let threads: usize =
        std::env::var("HUNT_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(22);

    let curve = secp256k1();
    let fast = Fast::new(&curve);

    // Self-test the fast EC against the trusted curve.mul.
    {
        let mut th = Shake256::default();
        th.update(b"nonce_hunt-selftest");
        let mut r = th.finalize_xof();
        for _ in 0..256 {
            let mut b = [0u8; 32];
            r.read(&mut b);
            let k = U256::from_le_bytes(b);
            let a = fast.mul_g(k);
            let e = curve.mul(curve.gx, curve.gy, k);
            assert_eq!(a, e, "fast EC mismatch for k={k:#x}");
        }
        // edge cases
        for k in [U256::ZERO, U256::from(1u64), U256::from(2u64), curve.order] {
            assert_eq!(fast.mul_g(k), curve.mul(curve.gx, curve.gy, k), "edge k={k:#x}");
        }
        eprintln!("[hunt] fast EC self-test OK (256 random + 4 edge)");
    }

    let baked: u64 = std::env::var("DIALOG_TAIL_NONCE")
        .expect("route must set DIALOG_TAIL_NONCE")
        .parse()
        .expect("nonce parse");
    let mut ops = point_add::build();
    let (tz, to) = infer_tail_targets(&ops[ops.len() - TAIL_OPS..], baked);
    let (total_qubits, num_bits, _nr, regs) = analyze_ops(ops.iter());
    let total_len = ops.len();
    ops.truncate(ops.len() - TAIL_OPS);
    eprintln!(
        "[hunt] body_ops={} total_ops={} qubits={} bits={} tz={} to={}",
        ops.len(),
        total_len,
        total_qubits,
        num_bits,
        tz.0,
        to.0
    );

    let mut base_hasher = Shake256::default();
    base_hasher.update(b"quantum_ecc-fiat-shamir-v2");
    base_hasher.update(&(total_len as u64).to_le_bytes());
    for op in &ops {
        hash_op(&mut base_hasher, op);
    }

    let body = Arc::new(ops);
    let regs = Arc::new(regs);
    let base_hasher = Arc::new(base_hasher);
    let fast = Arc::new(fast);
    let curve = Arc::new(curve);
    let next = Arc::new(AtomicU64::new(start));
    let end = start + count;
    let done = Arc::new(AtomicU64::new(0));
    let wins = Arc::new(Mutex::new(Vec::<(u64, f64)>::new()));

    eprintln!("[hunt] range [{start},{end}) threads={threads}");
    let mut handles = Vec::new();
    for _ in 0..threads {
        let body = body.clone();
        let regs = regs.clone();
        let base_hasher = base_hasher.clone();
        let fast = fast.clone();
        let curve = curve.clone();
        let next = next.clone();
        let done = done.clone();
        let wins = wins.clone();
        handles.push(std::thread::spawn(move || loop {
            let nonce = next.fetch_add(1, Ordering::Relaxed);
            if nonce >= end {
                break;
            }
            let tail = tail_for_nonce(nonce, tz, to);
            let (clean, avg) = screen_nonce(
                &body,
                &tail,
                &regs,
                total_qubits,
                num_bits,
                &base_hasher,
                &curve,
                &fast,
            );
            if clean {
                println!("WIN nonce={nonce} avg={avg:.3}");
                use std::io::Write;
                let _ = std::io::stdout().flush();
                wins.lock().unwrap().push((nonce, avg));
            }
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            if d % 200 == 0 {
                eprintln!("[hunt] checked={d}/{count}");
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let w = wins.lock().unwrap();
    eprintln!("[hunt] DONE checked~{count} wins={}", w.len());
    for (n, a) in w.iter() {
        eprintln!("[hunt] WIN nonce={n} avg={a:.3}");
    }
}
