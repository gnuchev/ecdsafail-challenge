//! D2 standalone: the native-u256 apply-hazard model run as a CPU pre-filter
//! (no gate simulation). Builds the PRODUCTION circuit once (constprop+fanout ON,
//! exactly what eval_circuit/nonce_hunt hash), then per nonce regenerates the 9024
//! (dx,dy) inputs and runs `apply_filter::apply_hazard_is_clean`. A nonce is
//! filter-CLEAN iff no inverse-apply borrow vent fires on any shot; survivors
//! still need full eval_circuit. This is the reference the CUDA port mirrors and a
//! CPU throughput baseline.
//!
//! Usage:
//!   apply_model <nonce>                 # per-step dump + verdict for one nonce
//!   MODEL_START=0 MODEL_COUNT=1000 apply_model   # scan range, report clean nonces

use alloy_primitives::U256;
use quantum_ecc::apply_filter::{self, Fast};
use quantum_ecc::circuit::{Op, OperationType, QubitId};
use quantum_ecc::point_add::{self, SECP256K1_P};
use quantum_ecc::weierstrass_elliptic_curve::WeierstrassEllipticCurve;
use sha3::{
    digest::{ExtendableOutput, Update, XofReader},
    Shake256,
};
use std::time::Instant;

const NUM_TESTS: usize = 9024;
const NONCE_BITS: u32 = 48;
const TAIL_OPS: usize = (NONCE_BITS as usize) * 2;

fn set_default_env(k: &str, v: &str) {
    if std::env::var_os(k).is_none() {
        std::env::set_var(k, v);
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

fn hash_op(h: &mut Shake256, op: &Op) {
    h.update(&[op.kind as u8]);
    h.update(&op.q_control2.0.to_le_bytes());
    h.update(&op.q_control1.0.to_le_bytes());
    h.update(&op.q_target.0.to_le_bytes());
    h.update(&op.c_target.0.to_le_bytes());
    h.update(&op.c_condition.0.to_le_bytes());
    h.update(&op.r_target.0.to_le_bytes());
}

fn infer_tail_targets(tail: &[Op], baked_nonce: u64) -> (QubitId, QubitId) {
    let mut zero = None;
    let mut one = None;
    for i in 0..NONCE_BITS {
        let pair = &tail[(i as usize) * 2..(i as usize) * 2 + 2];
        assert_eq!(pair[0].kind, OperationType::X);
        if (baked_nonce >> i) & 1 == 1 {
            one = Some(pair[0].q_target);
        } else {
            zero = Some(pair[0].q_target);
        }
    }
    (zero.expect("tx0"), one.expect("tx1"))
}

fn tail_op(t: QubitId) -> [Op; 2] {
    let mut op = Op::empty();
    op.kind = OperationType::X;
    op.q_target = t;
    [op, op]
}

/// Hash the per-nonce identity tail into a clone of the base hasher.
fn nonce_xof(base: &Shake256, nonce: u64, tz: QubitId, to: QubitId) -> impl XofReader {
    let mut h = base.clone();
    for i in 0..NONCE_BITS {
        let t = if (nonce >> i) & 1 == 1 { to } else { tz };
        for op in tail_op(t) {
            hash_op(&mut h, &op);
        }
    }
    h.finalize_xof()
}

fn main() {
    set_default_env("DIALOG_TAIL_NONCE", "200003194569");
    set_default_env("TLM_FOLD_FORCE_DIRTY", "0");
    set_default_env("TLM_DIRTY_VENTS", "0");
    set_default_env("SKIP_ALT_SEED_CHECKS", "1");

    let curve = secp256k1();
    let fast = Fast::new(&curve);
    let q_mod = SECP256K1_P;
    let baked: u64 = std::env::var("DIALOG_TAIL_NONCE").unwrap().parse().unwrap();

    // PRODUCTION build (constprop+fanout ON) -> Fiat-Shamir hasher matching eval.
    let ops = point_add::build();
    let (tz, to) = infer_tail_targets(&ops[ops.len() - TAIL_OPS..], baked);
    let total_len = ops.len();
    let mut base = Shake256::default();
    base.update(b"quantum_ecc-fiat-shamir-v2");
    base.update(&(total_len as u64).to_le_bytes());
    for op in &ops[..ops.len() - TAIL_OPS] {
        hash_op(&mut base, op);
    }
    drop(ops);
    eprintln!("[model] production build done, total_ops={total_len} tz={} to={}", tz.0, to.0);

    let derive = |nonce: u64| -> Vec<(U256, U256)> {
        let mut xof = nonce_xof(&base, nonce, tz, to);
        let mut out = Vec::with_capacity(NUM_TESTS);
        let mut rb = [[0u8; 32]; 2];
        for _ in 0..NUM_TESTS {
            xof.read(&mut rb[0]);
            xof.read(&mut rb[1]);
            let k1 = U256::from_le_bytes(rb[0]);
            let k2 = U256::from_le_bytes(rb[1]);
            let p = fast.mul_g(k1);
            let o = fast.mul_g(k2);
            let dx = sub_mod(p.0, o.0, q_mod);
            let dy = sub_mod(p.1, o.1, q_mod);
            out.push((dx, dy));
        }
        out
    };

    // ── scan mode ──
    if let Some(count) = std::env::var("MODEL_COUNT").ok().and_then(|v| v.parse::<u64>().ok()) {
        let start: u64 = std::env::var("MODEL_START").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let t0 = Instant::now();
        let mut clean = 0u64;
        for nn in start..start + count {
            let inputs = derive(nn);
            let is_clean = inputs.iter().all(|&(dx, dy)| apply_filter::apply_hazard_is_clean(dx, dy));
            if is_clean {
                clean += 1;
                println!("MODEL_CLEAN nonce={nn}");
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        eprintln!(
            "[model] scanned {count} nonces in {dt:.2}s = {:.1} nonce/s ; clean={clean} ({:.3}%)",
            count as f64 / dt,
            100.0 * clean as f64 / count as f64
        );
        return;
    }

    // ── single nonce: per-step dump for a chosen shot + verdict ──
    let nonce: u64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(100002962138);
    let dump_shot: Option<usize> = std::env::var("MODEL_DUMP_SHOT").ok().and_then(|v| v.parse().ok());
    let inputs = derive(nonce);
    let mut fires = 0u64;
    let mut first: Option<(usize, usize)> = None;
    for (shot, &(dx, dy)) in inputs.iter().enumerate() {
        let steps = apply_filter::apply_model(dx, dy);
        for (i, ms) in steps.iter().enumerate() {
            if ms.fire != 0 {
                fires += 1;
                if first.is_none() {
                    first = Some((i, shot));
                }
            }
        }
        if Some(shot) == dump_shot {
            println!("# shot {shot}: dx={dx:#x} dy={dy:#x}");
            for (i, ms) in steps.iter().enumerate() {
                if ms.fire != 0 || ms.subtracted != 0 {
                    println!(
                        "step={i} sub={} swp={} s2={} t1={} cout={} flag={} fire={} xr={:#x} yr={:#x}",
                        ms.subtracted, ms.swp, ms.s2, ms.t1, ms.cout, ms.flag, ms.fire, ms.xr, ms.yr
                    );
                }
            }
        }
    }
    let verdict = if fires == 0 { "CLEAN" } else { "DIRTY" };
    println!("MODEL_SUMMARY nonce={nonce} verdict={verdict} total_fires={fires}");
    match first {
        Some((step, shot)) => println!("MODEL_SUMMARY first_fire step={step} shot={shot}"),
        None => println!("MODEL_SUMMARY first_fire none"),
    }
}

fn sub_mod(a: U256, b: U256, m: U256) -> U256 {
    if a >= b {
        a - b
    } else {
        m - (b - a)
    }
}
