use alloy_primitives::U256;
use quantum_ecc::circuit::{Op, OperationType, QubitId};
use quantum_ecc::point_add::{
    self, SECP256K1_P,
    dialog_gcd_classical_filter::{
        check_gcd_factor_checked, check_point_add_apply_hazards_checked, debug_gcd_states,
        point_add_gcd_factors, square_row_window_cleanup_summary, DialogApplyFilterConfig,
        DialogGcdFilterConfig, HardReason, SquareCleanupSiteBits,
    },
};
use quantum_ecc::weierstrass_elliptic_curve::{sub_mod, WeierstrassEllipticCurve};
use sha3::{
    digest::{ExtendableOutput, Update, XofReader},
    Shake256,
};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader},
    path::PathBuf,
};

const NUM_TESTS: usize = 9024;
const NONCE_BITS: u32 = 48;
const TAIL_OPS: usize = (NONCE_BITS as usize) * 2;

#[derive(Clone)]
struct Case {
    target: (U256, U256),
    offset: (U256, U256),
    expected: (U256, U256),
    lambda: U256,
    dy: U256,
}

#[derive(Default)]
struct Counts {
    shots: usize,
    gcd: usize,
    square: usize,
    apply_hard: usize,
    apply_soft: usize,
    clean: usize,
    reasons: BTreeMap<String, usize>,
    shot_details: Vec<String>,
}

fn parse_env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default)
}

fn parse_env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(default)
}

fn read_nonces(path: PathBuf) -> Vec<u64> {
    let file = File::open(path).expect("open NONCES_IN file");
    BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter_map(|line| line.trim().parse::<u64>().ok())
        .collect()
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

fn hash_op(hasher: &mut Shake256, op: &Op) {
    hasher.update(&[op.kind as u8]);
    hasher.update(&op.q_control2.0.to_le_bytes());
    hasher.update(&op.q_control1.0.to_le_bytes());
    hasher.update(&op.q_target.0.to_le_bytes());
    hasher.update(&op.c_target.0.to_le_bytes());
    hasher.update(&op.c_condition.0.to_le_bytes());
    hasher.update(&op.r_target.0.to_le_bytes());
}

fn x_op(target: QubitId) -> Op {
    let mut op = Op::empty();
    op.kind = OperationType::X;
    op.q_target = target;
    op
}

fn seed_for_nonce(
    base_hasher: &Shake256,
    tail_zero: QubitId,
    tail_one: QubitId,
    nonce: u64,
) -> sha3::Shake256Reader {
    let mut hasher = base_hasher.clone();
    for i in 0..NONCE_BITS {
        let target = if (nonce >> i) & 1 == 1 {
            tail_one
        } else {
            tail_zero
        };
        let op = x_op(target);
        hash_op(&mut hasher, &op);
        hash_op(&mut hasher, &op);
    }
    hasher.finalize_xof()
}

fn infer_tail_targets(tail: &[Op], baked_nonce: u64) -> (QubitId, QubitId) {
    assert_eq!(tail.len(), TAIL_OPS, "unexpected fixed tail length");
    let mut zero = None;
    let mut one = None;
    for i in 0..NONCE_BITS {
        let pair = &tail[(i as usize) * 2..(i as usize) * 2 + 2];
        assert_eq!(pair[0].kind, OperationType::X, "tail op is not X");
        assert_eq!(pair[1].kind, OperationType::X, "tail op is not X");
        assert_eq!(pair[0].q_target, pair[1].q_target, "tail X;X target mismatch");
        if (baked_nonce >> i) & 1 == 1 {
            one = Some(pair[0].q_target);
        } else {
            zero = Some(pair[0].q_target);
        }
    }
    (
        zero.expect("baked tail did not expose tx[0] target"),
        one.expect("baked tail did not expose tx[1] target"),
    )
}

fn build_base_hasher() -> (Shake256, QubitId, QubitId) {
    let mut ops = point_add::build();
    assert!(ops.len() >= TAIL_OPS, "op stream too short for fixed tail");
    let baked_nonce = std::env::var("DIALOG_TAIL_NONCE")
        .expect("route should set DIALOG_TAIL_NONCE")
        .parse::<u64>()
        .expect("DIALOG_TAIL_NONCE should parse");
    let (tail_zero, tail_one) = infer_tail_targets(&ops[ops.len() - TAIL_OPS..], baked_nonce);
    ops.truncate(ops.len() - TAIL_OPS);
    let total_ops = ops.len() + TAIL_OPS;
    eprintln!("base_ops_without_tail={} total_ops_with_tail={}", ops.len(), total_ops);

    let mut hasher = Shake256::default();
    hasher.update(b"quantum_ecc-fiat-shamir-v2");
    hasher.update(&(total_ops as u64).to_le_bytes());
    for op in &ops {
        hash_op(&mut hasher, op);
    }
    (hasher, tail_zero, tail_one)
}

fn generate_cases(mut xof: sha3::Shake256Reader, target_shots: usize) -> Vec<Case> {
    let curve = secp256k1();
    let mut cases = Vec::with_capacity(target_shots);
    while cases.len() < target_shots {
        let mut rb = [[0u8; 32]; 2];
        xof.read(&mut rb[0]);
        xof.read(&mut rb[1]);
        let k1 = U256::from_le_bytes(rb[0]);
        let k2 = U256::from_le_bytes(rb[1]);
        let target = curve.mul(curve.gx, curve.gy, k1);
        let offset = curve.mul(curve.gx, curve.gy, k2);
        if target.0 == offset.0 {
            continue;
        }
        if target.0.is_zero() && target.1.is_zero() {
            continue;
        }
        if offset.0.is_zero() && offset.1.is_zero() {
            continue;
        }
        let expected = curve.add(target.0, target.1, offset.0, offset.1);
        let dy = sub_mod(target.1, offset.1, curve.modulus);
        let dx = sub_mod(target.0, offset.0, curve.modulus);
        let inv = dx.inv_mod(curve.modulus).expect("addition denominator invertible");
        let lambda = dy.mul_mod(inv, curve.modulus);
        cases.push(Case {
            target,
            offset,
            expected,
            lambda,
            dy,
        });
    }
    cases
}

fn parse_step_map(raw: &str) -> Vec<(usize, usize)> {
    raw.split(',')
        .filter_map(|item| {
            let (a, b) = item.trim().split_once(':')?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        })
        .collect()
}

fn parse_direction(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "f" | "forward" | "false" | "0" => Some(false),
        "r" | "reverse" | "true" | "1" => Some(true),
        _ => None,
    }
}

fn parse_site_bits(raw: &str) -> Vec<SquareCleanupSiteBits> {
    raw.split(',')
        .filter_map(|item| {
            let fields: Vec<_> = item.trim().split(':').map(str::trim).collect();
            if fields.len() != 4 {
                return None;
            }
            Some(SquareCleanupSiteBits {
                row: fields[0].parse().ok()?,
                window: fields[1].parse().ok()?,
                reverse: parse_direction(fields[2])?,
                bits: fields[3].parse().ok()?,
            })
        })
        .collect()
}

fn full_width_reference_cfg(cfg: &DialogGcdFilterConfig) -> DialogGcdFilterConfig {
    let mut reference_cfg = cfg.clone();
    reference_cfg.compare_bits = point_add::N;
    reference_cfg.pa9024_compare_schedule = false;
    reference_cfg.compare_width_overrides.clear();
    reference_cfg.compare_step_bits.clear();
    reference_cfg.variable_width = false;
    reference_cfg.active_width_overrides.clear();
    reference_cfg.body_width_overrides.clear();
    reference_cfg.body_carry_trims = None;
    reference_cfg.body_carry_trunc_w = 0;
    reference_cfg.width_step_bumps.clear();
    reference_cfg.body_step_givebacks.clear();
    reference_cfg
}

fn first_value_difference(
    factor: U256,
    cfg: &DialogGcdFilterConfig,
) -> Result<Option<usize>, HardReason> {
    let current = debug_gcd_states(factor, cfg)?;
    let reference_cfg = full_width_reference_cfg(cfg);
    let reference = debug_gcd_states(factor, &reference_cfg)?;
    Ok(current
        .iter()
        .zip(reference.iter())
        .position(|(current_state, reference_state)| current_state != reference_state))
}

fn apply_screen_overrides(cfg: &mut DialogApplyFilterConfig) {
    if std::env::var_os("SCREEN_FILTER_FUSED_FOLD_FULL").is_some() {
        cfg.fused_fold_window = None;
        cfg.fused_fold_step_windows.clear();
    }
    if std::env::var_os("SCREEN_FILTER_SPECIAL_FOLD_FULL").is_some() {
        cfg.special_fold_window = None;
        cfg.special_fold_step_windows.clear();
    }
    if let Ok(bits) = std::env::var("SCREEN_FILTER_APPLY_CLEAN_COMPARE_BITS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .ok_or(())
    {
        cfg.clean_compare_bits = bits.clamp(1, point_add::N);
        cfg.overflow_step_bits.clear();
        cfg.underflow_step_bits.clear();
    }
}

fn classify_nonce(
    base_hasher: &Shake256,
    tail_zero: QubitId,
    tail_one: QubitId,
    nonce: u64,
    shots: usize,
    gcd_cfg: &DialogGcdFilterConfig,
    apply_cfg: &DialogApplyFilterConfig,
    square_max_seg: usize,
    square_clean_bits: usize,
    square_row_bits: &[(usize, usize)],
    square_site_bits: &[SquareCleanupSiteBits],
    ignore_square: bool,
    allow_square_soft: bool,
    max_shot_details: usize,
) -> Counts {
    let cases = generate_cases(seed_for_nonce(base_hasher, tail_zero, tail_one, nonce), shots);
    let mut counts = Counts {
        shots: cases.len(),
        ..Default::default()
    };
    for (shot_idx, case) in cases.iter().enumerate() {
        let (dx_factor, c_factor) =
            point_add_gcd_factors(case.target.0, case.offset.0, case.expected.0);
        let dx = match check_gcd_factor_checked(dx_factor, gcd_cfg) {
            Ok(v) => v,
            Err(reason) => {
                counts.gcd += 1;
                let reason = format!("gcd_dx:{reason:?}");
                *counts.reasons.entry(reason.clone()).or_default() += 1;
                record_shot_detail(&mut counts, max_shot_details, shot_idx, &reason);
                continue;
            }
        };
        let c = match check_gcd_factor_checked(c_factor, gcd_cfg) {
            Ok(v) => v,
            Err(reason) => {
                counts.gcd += 1;
                let reason = format!("gcd_c:{reason:?}");
                *counts.reasons.entry(reason.clone()).or_default() += 1;
                record_shot_detail(&mut counts, max_shot_details, shot_idx, &reason);
                continue;
            }
        };

        if !ignore_square {
            let square = square_row_window_cleanup_summary(
                case.lambda,
                square_max_seg,
                square_clean_bits,
                square_row_bits,
                square_site_bits,
            );
            if square.mismatches > 0 {
                counts.square += 1;
                let reason = square
                    .details
                    .first()
                    .map(|detail| {
                        format!(
                            "square:r{}w{}{}:{}->{}",
                            detail.row,
                            detail.window,
                            if detail.reverse { "r" } else { "f" },
                            detail.bits,
                            detail.required_bits
                        )
                    })
                    .unwrap_or_else(|| "square:unknown".to_string());
                *counts.reasons.entry(reason.clone()).or_default() += 1;
                record_shot_detail(&mut counts, max_shot_details, shot_idx, &reason);
                if !allow_square_soft {
                    continue;
                }
            }
        }

        match check_point_add_apply_hazards_checked(
            dx_factor,
            &dx,
            case.dy,
            case.lambda,
            c_factor,
            &c,
            gcd_cfg,
            apply_cfg,
        ) {
            Ok(summary) if summary.cleanup_mismatches == 0 => counts.clean += 1,
            Ok(summary) => {
                counts.apply_soft += 1;
                let reason = summary
                    .cleanup_mismatch_details
                    .first()
                    .map(|detail| {
                        format!(
                            "apply_soft:s{}{}:{}->{}",
                            detail.step,
                            if detail.reverse { "r" } else { "f" },
                            detail.bits,
                            detail.required_bits
                        )
                    })
                    .unwrap_or_else(|| "apply_soft:unknown".to_string());
                *counts.reasons.entry(reason.clone()).or_default() += 1;
                record_shot_detail(&mut counts, max_shot_details, shot_idx, &reason);
                if std::env::var_os("SCREEN_ALLOW_APPLY_SOFT").is_some() {
                    counts.clean += 1;
                }
            }
            Err(reason) => {
                if std::env::var_os("TRACE_VALUE_DIVERGENCE").is_some() {
                    if let HardReason::ApplyValueMismatch {
                        reverse,
                        compare_step,
                        full_width_step,
                    } = reason
                    {
                        let factor = if reverse { dx_factor } else { c_factor };
                        eprintln!(
                            "VALUE_DIVERGENCE reverse={reverse} first_state_step={:?} compare_step={compare_step:?} full_width_step={full_width_step:?}",
                            first_value_difference(factor, gcd_cfg),
                        );
                    }
                }
                counts.apply_hard += 1;
                let reason = format!("apply:{reason:?}");
                *counts.reasons.entry(reason.clone()).or_default() += 1;
                record_shot_detail(&mut counts, max_shot_details, shot_idx, &reason);
            }
        }
    }
    counts
}

fn record_shot_detail(counts: &mut Counts, max_shot_details: usize, shot_idx: usize, reason: &str) {
    if counts.shot_details.len() < max_shot_details {
        counts
            .shot_details
            .push(format!("shot={shot_idx} {reason}"));
    }
}

fn main() {
    let start = parse_env_u64("SEARCH_START", 0);
    let count = parse_env_u64("SEARCH_COUNT", 1);
    let shots = parse_env_usize("SEARCH_SHOTS", NUM_TESTS);
    let max_reasons = parse_env_usize("SCREEN_MAX_REASONS", 6);
    let max_shot_details = parse_env_usize("SCREEN_MAX_SHOT_DETAILS", 0);
    let nonces = std::env::var_os("NONCES_IN")
        .map(PathBuf::from)
        .map(read_nonces)
        .unwrap_or_else(|| (start..start + count).collect());

    let (base_hasher, tail_zero, tail_one) = build_base_hasher();
    let gcd_cfg = DialogGcdFilterConfig::from_env();
    let mut apply_cfg = DialogApplyFilterConfig::from_env();
    apply_screen_overrides(&mut apply_cfg);
    let square_max_seg = parse_env_usize("SQUARE_ROW_MAX_SEG", 0);
    let square_clean_bits = parse_env_usize("SQUARE_ROW_WINDOW_CLEAN_COMPARE_BITS", 0);
    let square_row_bits = std::env::var("SQUARE_ROW_WINDOW_CLEAN_ROW_BITS")
        .ok()
        .map(|s| parse_step_map(&s))
        .unwrap_or_default();
    let square_site_bits = std::env::var("SQUARE_ROW_WINDOW_CLEAN_SITE_BITS")
        .ok()
        .map(|s| parse_site_bits(&s))
        .unwrap_or_default();
    let ignore_square = std::env::var_os("SCREEN_IGNORE_SQUARE").is_some();
    let allow_square_soft = std::env::var_os("SCREEN_ALLOW_SQUARE_SOFT").is_some();
    let allow_apply_soft = std::env::var_os("SCREEN_ALLOW_APPLY_SOFT").is_some();

    eprintln!(
        "screen route: nonces={} shots={} square_max_seg={} square_clean_bits={} row_overrides={} site_overrides={} ignore_square={} allow_square_soft={} allow_apply_soft={}",
        nonces.len(),
        shots,
        square_max_seg,
        square_clean_bits,
        square_row_bits.len(),
        square_site_bits.len(),
        ignore_square,
        allow_square_soft,
        allow_apply_soft,
    );

    let mut ok = 0usize;
    for nonce in nonces {
        let counts = classify_nonce(
            &base_hasher,
            tail_zero,
            tail_one,
            nonce,
            shots,
            &gcd_cfg,
            &apply_cfg,
            square_max_seg,
            square_clean_bits,
            &square_row_bits,
            &square_site_bits,
            ignore_square,
            allow_square_soft,
            max_shot_details,
        );
        let label = if counts.clean == counts.shots {
            ok += 1;
            "OK"
        } else {
            "FAIL"
        };
        println!(
            "{label} {nonce} shots={} clean={} gcd={} square={} apply_hard={} apply_soft={}",
            counts.shots, counts.clean, counts.gcd, counts.square, counts.apply_hard, counts.apply_soft,
        );
        for (idx, (reason, n)) in counts.reasons.iter().take(max_reasons).enumerate() {
            println!("  reason[{idx}] {n} {reason}");
        }
        for (idx, detail) in counts.shot_details.iter().enumerate() {
            println!("  shot_detail[{idx}] {detail}");
        }
    }
    eprintln!("ok={ok}");
}
