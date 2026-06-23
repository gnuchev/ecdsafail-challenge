//! Static op-stream peephole analyzer (LOCAL ANALYSIS ONLY — not part of any submission).
//!
//! v2: relaxed commutation rules.
//!
//! For two ops A (our CCX/CCZ anchor) and B (a potential passing op), B commutes
//! past A iff:
//!   writes(B) ∩ controls(A) = ∅  AND  controls(B) ∩ writes(A) = ∅
//!
//! and B does not modify the c_condition bit (if A's guard is non-trivial),
//! and B is not Push/Pop-Condition (treat as barrier — guard mask changes).
//!
//! Cancellation: pair (i, j) of same kind in {CCX, CCZ}, with sorted{q_c1,q_c2,q_t}
//! equal and c_condition equal, AND every op strictly between commutes by the
//! above rule. Each op can pair only once (first match wins to avoid double-counting).
//!
//! For CCX/CCZ, the write/control sets are:
//!   CCX:  writes = {q_t},  controls = {q_c1, q_c2}
//!   CCZ:  writes = {},     controls = {q_c1, q_c2, q_t}
//!
//! Concretely for our CCX(a,b,t) anchor (writes={t}, controls={a,b}):
//!   - X(d):    writes={d}, controls={}.        commute iff d ∉ {a,b}
//!   - Z(d):    writes={},  controls={d}.       commute iff d != t   (Z(t) anti-commutes with CCX target)
//!   - CX(c,d): writes={d}, controls={c}.       commute iff d ∉ {a,b} AND c != t
//!   - CZ(c,d): writes={},  controls={c,d}.     commute iff t ∉ {c,d}
//!   - Swap(c,d): writes={c,d}, controls={}.    commute iff {c,d} ∩ {a,b,t} = ∅  (Swap moves data; conservative)
//!   - R(q)/Hmr(q): writes={q}, controls={}.    commute iff q ∉ {a,b,t}  (destroys q's state — conservative)
//!   - CCX(c1,c2,t'): writes={t'}, controls={c1,c2}.   commute iff t' ∉ {a,b} AND t ∉ {c1,c2}
//!         (in particular t==t' is fine — both XOR into t, commute via XOR-commutativity)
//!   - CCZ(c1,c2,c3): writes={}, controls={c1,c2,c3}.  commute iff t ∉ {c1,c2,c3}
//!   - BitInvert/BitStore*: bit-only, commute on qubit dimension; checked separately for c_condition writes
//!   - Neg/Register/AppendToRegister/DebugPrint: no qubit semantics → commute

use std::collections::HashMap;
use std::fs;

const MAGIC: &[u8; 8] = b"QECCOPS1";
const OP_BYTES: usize = 56;
const NO_QUBIT: u64 = u64::MAX;
const NO_BIT: u64 = u64::MAX;

#[derive(Clone, Copy)]
struct Op {
    kind: u32,
    q_c2: u64,
    q_c1: u64,
    q_t: u64,
    c_t: u64,
    c_cond: u64,
    _r_t: u64,
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn load(p: &str) -> Vec<Op> {
    let bytes = fs::read(p).unwrap_or_else(|e| panic!("read {p}: {e}"));
    assert_eq!(&bytes[..8], MAGIC, "bad magic");
    let n = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let mut ops = Vec::with_capacity(n);
    let mut off = 16usize;
    for _ in 0..n {
        ops.push(Op {
            kind: read_u32(&bytes, off),
            q_c2: read_u64(&bytes, off + 8),
            q_c1: read_u64(&bytes, off + 16),
            q_t: read_u64(&bytes, off + 24),
            c_t: read_u64(&bytes, off + 32),
            c_cond: read_u64(&bytes, off + 40),
            _r_t: read_u64(&bytes, off + 48),
        });
        off += OP_BYTES;
    }
    ops
}

fn ccx_key(o: &Op) -> [u64; 3] {
    let mut a = [o.q_c2, o.q_c1, o.q_t];
    a.sort_unstable();
    a
}

/// Returns (writes_set, controls_set) for an op as small arrays (NO_QUBIT-padded).
fn rw_sets(o: &Op) -> ([u64; 3], [u64; 3]) {
    let mut writes = [NO_QUBIT; 3];
    let mut controls = [NO_QUBIT; 3];
    match o.kind {
        6 => writes[0] = o.q_t,                                  // X
        7 => controls[0] = o.q_t,                                // Z (phase, reads target)
        8 => {                                                    // CX
            controls[0] = o.q_c1;
            writes[0] = o.q_t;
        }
        9 => {                                                    // CZ — phase only, reads both
            controls[0] = o.q_c1;
            controls[1] = o.q_t;
        }
        10 => {                                                   // Swap — writes both
            writes[0] = o.q_c1;
            writes[1] = o.q_t;
        }
        11 | 12 => writes[0] = o.q_t,                            // R / Hmr — destroy/measure q_t
        13 => {                                                   // CCX
            controls[0] = o.q_c1;
            controls[1] = o.q_c2;
            writes[0] = o.q_t;
        }
        14 => {                                                   // CCZ — phase only
            controls[0] = o.q_c1;
            controls[1] = o.q_c2;
            controls[2] = o.q_t;
        }
        _ => {} // Neg/Register/AppendToRegister/Bit*/Push/Pop/Debug — no qubit semantics here
    }
    (writes, controls)
}

fn set_contains(s: &[u64; 3], q: u64) -> bool {
    q != NO_QUBIT && (s[0] == q || s[1] == q || s[2] == q)
}

fn sets_disjoint(a: &[u64; 3], b: &[u64; 3]) -> bool {
    for &x in a {
        if x == NO_QUBIT {
            continue;
        }
        if set_contains(b, x) {
            return false;
        }
    }
    true
}

/// Does B commute past anchor CCX/CCZ A?
/// True iff writes(B) ∩ controls(A) = ∅  AND  controls(B) ∩ writes(A) = ∅.
fn commutes_past(b_op: &Op, a_writes: &[u64; 3], a_controls: &[u64; 3]) -> bool {
    let (b_writes, b_controls) = rw_sets(b_op);
    sets_disjoint(&b_writes, a_controls) && sets_disjoint(&b_controls, a_writes)
}

fn writes_c_bit(o: &Op, b: u64) -> bool {
    if b == NO_BIT {
        return false;
    }
    // Bit-writing ops: BitInvert (3), BitStore0 (4), BitStore1 (5),
    // R (11) and Hmr (12) which write c_target.
    matches!(o.kind, 3 | 4 | 5 | 11 | 12) && o.c_t == b
}

fn is_barrier(o: &Op) -> bool {
    matches!(o.kind, 15 | 16) // PushCondition / PopCondition: guard-mask change
}

fn kind_name(k: u32) -> &'static str {
    match k {
        0 => "Neg",
        1 => "Register",
        2 => "AppendToRegister",
        3 => "BitInvert",
        4 => "BitStore0",
        5 => "BitStore1",
        6 => "X",
        7 => "Z",
        8 => "CX",
        9 => "CZ",
        10 => "Swap",
        11 => "R",
        12 => "Hmr",
        13 => "CCX",
        14 => "CCZ",
        15 => "PushCondition",
        16 => "PopCondition",
        17 => "DebugPrint",
        _ => "?",
    }
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "ops.bin".to_string());
    let max_scan: usize = std::env::var("PEEPHOLE_MAX_SCAN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(200_000);
    let ops = load(&path);
    println!("loaded {} ops from {}", ops.len(), path);
    println!("relaxed rule: writes/controls disjointness + bit/barrier guards");
    println!("max_scan window per anchor: {}", max_scan);

    let mut ccx = 0u64;
    let mut ccz = 0u64;
    let mut pairs: Vec<(usize, usize, u32)> = Vec::new();
    let mut by_gap: HashMap<usize, usize> = HashMap::new();
    let mut already_paired = vec![false; ops.len()];

    // First: tally totals for context
    for o in &ops {
        if o.kind == 13 {
            ccx += 1;
        }
        if o.kind == 14 {
            ccz += 1;
        }
    }

    // Pair scan with relaxed commutation
    for i in 0..ops.len() {
        if !matches!(ops[i].kind, 13 | 14) || already_paired[i] {
            continue;
        }
        let kind = ops[i].kind;
        let key = ccx_key(&ops[i]);
        let cc = ops[i].c_cond;
        let (a_writes, a_controls) = rw_sets(&ops[i]);
        let max_j = (i + 1 + max_scan).min(ops.len());

        for j in (i + 1)..max_j {
            let oj = &ops[j];
            if is_barrier(oj) {
                break;
            }
            if writes_c_bit(oj, cc) {
                break;
            }
            // Check if this is a matching duplicate (potential cancellation partner)
            if oj.kind == kind && ccx_key(oj) == key && oj.c_cond == cc && !already_paired[j] {
                let gap = j - i;
                pairs.push((i, j, kind));
                *by_gap.entry(gap).or_insert(0) += 1;
                already_paired[i] = true;
                already_paired[j] = true;
                break;
            }
            // Otherwise, op must commute past our anchor to keep scanning
            if !commutes_past(oj, &a_writes, &a_controls) {
                break;
            }
        }
    }

    println!("=== Toffoli peephole scan (v2, relaxed commutation) ===");
    println!("CCX emitted               : {}", ccx);
    println!("CCZ emitted               : {}", ccz);
    println!("Cancel pairs found        : {}", pairs.len());
    let ccx_pairs = pairs.iter().filter(|p| p.2 == 13).count();
    let ccz_pairs = pairs.iter().filter(|p| p.2 == 14).count();
    println!("  => CCX cancels          : {}", ccx_pairs);
    println!("  => CCZ cancels          : {}", ccz_pairs);
    println!(
        "Estimated Toffoli saving  : {} (= 2x CCX pairs + 2x CCZ pairs)",
        2 * ccx_pairs + 2 * ccz_pairs
    );
    if !pairs.is_empty() {
        let mut gaps: Vec<usize> = pairs.iter().map(|p| p.1 - p.0).collect();
        gaps.sort_unstable();
        println!(
            "Gap min/median/max        : {} / {} / {}",
            gaps[0],
            gaps[gaps.len() / 2],
            gaps[gaps.len() - 1]
        );
        let mut h: Vec<(usize, usize)> = by_gap.into_iter().collect();
        h.sort_by_key(|x| x.0);
        println!("\nGap histogram (top 30 buckets):");
        let total_buckets = h.len();
        for (g, c) in h.iter().take(30) {
            println!("  gap {:6}  {:8} pairs", g, c);
        }
        if total_buckets > 30 {
            println!("  ... ({} more gap buckets)", total_buckets - 30);
        }
        println!("\nFirst 12 example pairs (kind, i, j, gap):");
        for (i, j, k) in pairs.iter().take(12) {
            println!("  {}  i={:>9} j={:<9}  gap={}", kind_name(*k), i, j, j - i);
        }
    }
}
