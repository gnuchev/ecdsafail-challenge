//! Classical-guard analysis: how many CCXs are currently UNGUARDED (c_cond == NO_BIT)
//! vs guarded by a classical Bit? For guarded CCXs, what's the distribution of
//! distinct c_cond bit IDs (= how localized are guards)?
//!
//! Static analysis on emitted ops.bin. Cost = O(n).

use std::collections::HashMap;
use std::fs;

const MAGIC: &[u8; 8] = b"QECCOPS1";
const OP_BYTES: usize = 56;
const NO_BIT: u64 = u64::MAX;

#[derive(Clone, Copy)]
struct Op {
    kind: u32,
    _q_c2: u64,
    q_c1: u64,
    q_t: u64,
    c_t: u64,
    c_cond: u64,
    _r_t: u64,
}

fn read_u32(b: &[u8], off: usize) -> u32 { u32::from_le_bytes(b[off..off + 4].try_into().unwrap()) }
fn read_u64(b: &[u8], off: usize) -> u64 { u64::from_le_bytes(b[off..off + 8].try_into().unwrap()) }

fn load(p: &str) -> Vec<Op> {
    let bytes = fs::read(p).expect("read ops.bin");
    assert_eq!(&bytes[..8], MAGIC, "bad magic");
    let n = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let mut ops = Vec::with_capacity(n);
    let mut off = 16usize;
    for _ in 0..n {
        ops.push(Op {
            kind: read_u32(&bytes, off),
            _q_c2: read_u64(&bytes, off + 8),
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

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "ops.bin".to_string());
    let ops = load(&path);
    println!("loaded {} ops", ops.len());

    // 1. Unguarded vs guarded CCX/CCZ tally
    let mut ccx_unguarded = 0u64;
    let mut ccx_guarded = 0u64;
    let mut ccz_unguarded = 0u64;
    let mut ccz_guarded = 0u64;
    let mut guard_bit_count: HashMap<u64, u64> = HashMap::new();
    for o in &ops {
        if o.kind == 13 {
            if o.c_cond == NO_BIT { ccx_unguarded += 1; }
            else { ccx_guarded += 1; *guard_bit_count.entry(o.c_cond).or_insert(0) += 1; }
        } else if o.kind == 14 {
            if o.c_cond == NO_BIT { ccz_unguarded += 1; }
            else { ccz_guarded += 1; *guard_bit_count.entry(o.c_cond).or_insert(0) += 1; }
        }
    }
    let total_ccx = ccx_unguarded + ccx_guarded;
    let total_ccz = ccz_unguarded + ccz_guarded;
    println!("\n=== CCX/CCZ guard tally ===");
    println!("CCX total      : {}", total_ccx);
    println!("  unguarded    : {:>10}  ({:.2}%)", ccx_unguarded, 100.0 * ccx_unguarded as f64 / total_ccx.max(1) as f64);
    println!("  guarded      : {:>10}  ({:.2}%)", ccx_guarded, 100.0 * ccx_guarded as f64 / total_ccx.max(1) as f64);
    println!("CCZ total      : {}", total_ccz);
    println!("  unguarded    : {:>10}", ccz_unguarded);
    println!("  guarded      : {:>10}", ccz_guarded);
    println!("Distinct guard-bit IDs: {}", guard_bit_count.len());
    if !guard_bit_count.is_empty() {
        let mut g: Vec<(u64, u64)> = guard_bit_count.into_iter().collect();
        g.sort_by_key(|x| std::cmp::Reverse(x.1));
        println!("\nTop 15 guard-bit IDs by CCX/CCZ count:");
        for (bit, n) in g.iter().take(15) {
            println!("  bit {:>6}: {:>8} CCX/CCZ", bit, n);
        }
    }

    // 2. For UNGUARDED CCXs, count by qubit-control IDs to find hotspots
    //    (qubit IDs that appear most often as q_c1 or q_c2 of unguarded CCXs)
    let mut q_hot: HashMap<u64, u64> = HashMap::new();
    for o in &ops {
        if o.kind == 13 && o.c_cond == NO_BIT {
            *q_hot.entry(o.q_c1).or_insert(0) += 1;
            *q_hot.entry(o._q_c2).or_insert(0) += 1;
        }
    }
    let mut qh: Vec<(u64, u64)> = q_hot.into_iter().collect();
    qh.sort_by_key(|x| std::cmp::Reverse(x.1));
    println!("\n=== Top 20 control-qubit IDs in UNGUARDED CCXs ===");
    println!("(if a qubit's role is 'loaded from a classical bit' a-la load_bits, then");
    println!(" every UNGUARDED CCX with that qubit as control could be guarded by");
    println!(" that source bit — see Angle #3 of the synthesis)");
    for (q, n) in qh.iter().take(20) {
        println!("  qubit {:>6}: {:>8} unguarded-CCX appearances as control", q, n);
    }

    // 3. Trace: which qubits are written ONLY by `x_if(q, bit)` (load_bits pattern)?
    //    That is, CX with target = q and the CX is conditioned (c_cond != NO_BIT).
    //    Such qubits are linearly-derived from classical bits = candidates for
    //    'guard the CCX where this q is a control'.
    //
    //    load_bits emits: x_if(qs[i], bits[i]).  In ops form this is `X` (kind 6)
    //    with q_target=qs[i] and c_cond=bits[i].  (See src/point_add/arith/adder.rs:298.)
    let mut q_load_source: HashMap<u64, u64> = HashMap::new(); // qubit -> source bit
    let mut q_other_write: HashMap<u64, u64> = HashMap::new(); // qubit -> count of non-load writes
    for o in &ops {
        let writes = match o.kind {
            6 => Some(o.q_t),                       // X(q)
            8 => Some(o.q_t),                       // CX(c,t)
            10 => Some(o.q_t),                      // Swap target (also q_c1 but ignore)
            11 | 12 => Some(o.q_t),                 // R/Hmr
            13 => Some(o.q_t),                      // CCX
            _ => None,
        };
        if let Some(q) = writes {
            if o.kind == 6 && o.c_cond != NO_BIT {
                // load_bits-style x_if pattern
                q_load_source.entry(q).or_insert(o.c_cond);
            } else {
                *q_other_write.entry(q).or_insert(0) += 1;
            }
        }
    }
    // Qubits that are PURELY loaded (one or more x_if writes, NO other writes):
    let mut pure_loaded: Vec<(u64, u64)> = Vec::new();
    for (q, src) in &q_load_source {
        if q_other_write.get(q).copied().unwrap_or(0) == 0 {
            pure_loaded.push((*q, *src));
        }
    }
    println!("\n=== Qubits PURELY loaded from a classical bit (x_if only, no other writes) ===");
    println!("Count: {}", pure_loaded.len());

    // 4. Of UNGUARDED CCXs, how many have a control qubit that is PURELY-loaded?
    //    Each such CCX could be lowered to CX-guarded-by-source-bit.
    let pure_set: std::collections::HashSet<u64> = pure_loaded.iter().map(|x| x.0).collect();
    let mut lowerable_ccxs = 0u64;
    let mut lowerable_by_src: HashMap<u64, u64> = HashMap::new();
    for o in &ops {
        if o.kind == 13 && o.c_cond == NO_BIT {
            let c1_p = pure_set.contains(&o.q_c1);
            let c2_p = pure_set.contains(&o._q_c2);
            if c1_p || c2_p {
                lowerable_ccxs += 1;
                if c1_p {
                    if let Some(src) = q_load_source.get(&o.q_c1) {
                        *lowerable_by_src.entry(*src).or_insert(0) += 1;
                    }
                }
                if c2_p {
                    if let Some(src) = q_load_source.get(&o._q_c2) {
                        *lowerable_by_src.entry(*src).or_insert(0) += 1;
                    }
                }
            }
        }
    }
    println!("\n=== Lowerable UNGUARDED CCXs (≥1 control is a purely-loaded qubit) ===");
    println!("Count: {}  ({:.2}% of all unguarded CCXs)", lowerable_ccxs,
             100.0 * lowerable_ccxs as f64 / ccx_unguarded.max(1) as f64);
    let mut lb: Vec<(u64, u64)> = lowerable_by_src.into_iter().collect();
    lb.sort_by_key(|x| std::cmp::Reverse(x.1));
    println!("Top 15 source bits driving lowerable CCXs:");
    for (bit, n) in lb.iter().take(15) {
        println!("  bit {:>6}: {:>8} CCXs lowerable (=> save ~popcount(bit)/n_shots per CCX in avg_tof)", bit, n);
    }

    // 5. Estimate avg_tof savings: each lowered CCX, when its source bit b has
    //    popcount p over the 9024-shot stream, saves (1 - p/n_shots) avg-Toffoli.
    //    We don't have popcount from static analysis — that needs a sim run.
    //    But: if these bits are O-derived (random secp256k1 coordinates), each
    //    has ~50% expected popcount, so each lowered CCX saves ~0.5 avg-Toffoli.
    println!("\n=== Headroom estimate (rough) ===");
    println!("If lowerable CCXs' source bits are O-derived (≈50% expected popcount),");
    println!("each lowered CCX saves ≈0.5 avg-Toffoli.");
    println!("Maximum naive headroom ≈ {} × 0.5 = {:.0} avg-Toffoli", lowerable_ccxs, lowerable_ccxs as f64 * 0.5);
    println!("At q1168, that's ≈ {:.0} score reduction (cap; actual will be lower because", lowerable_ccxs as f64 * 0.5 * 1168.0);
    println!("not every lowerable CCX has the right semantic for the lowering to be value-exact).");
}
