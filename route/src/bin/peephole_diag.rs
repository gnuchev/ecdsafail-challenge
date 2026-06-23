//! Peephole diagnostics: count duplicate CCX/CCZ keys (sorted-triple + c_cond),
//! distribution of next-duplicate distance, and dominant commutation blockers.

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

fn rw_sets(o: &Op) -> ([u64; 3], [u64; 3]) {
    let mut w = [NO_QUBIT; 3];
    let mut c = [NO_QUBIT; 3];
    match o.kind {
        6 => w[0] = o.q_t,
        7 => c[0] = o.q_t,
        8 => { c[0] = o.q_c1; w[0] = o.q_t; }
        9 => { c[0] = o.q_c1; c[1] = o.q_t; }
        10 => { w[0] = o.q_c1; w[1] = o.q_t; }
        11 | 12 => w[0] = o.q_t,
        13 => { c[0] = o.q_c1; c[1] = o.q_c2; w[0] = o.q_t; }
        14 => { c[0] = o.q_c1; c[1] = o.q_c2; c[2] = o.q_t; }
        _ => {}
    }
    (w, c)
}

fn set_contains(s: &[u64; 3], q: u64) -> bool {
    q != NO_QUBIT && (s[0] == q || s[1] == q || s[2] == q)
}

fn sets_disjoint(a: &[u64; 3], b: &[u64; 3]) -> bool {
    for &x in a {
        if x == NO_QUBIT { continue; }
        if set_contains(b, x) { return false; }
    }
    true
}

fn commutes_past(b: &Op, a_w: &[u64; 3], a_c: &[u64; 3]) -> bool {
    let (bw, bc) = rw_sets(b);
    sets_disjoint(&bw, a_c) && sets_disjoint(&bc, a_w)
}

fn writes_c_bit(o: &Op, b: u64) -> bool {
    if b == NO_BIT { return false; }
    matches!(o.kind, 3 | 4 | 5 | 11 | 12) && o.c_t == b
}

fn is_barrier(o: &Op) -> bool {
    matches!(o.kind, 15 | 16)
}

fn ccx_key(o: &Op) -> (u32, u64, u64, u64, u64) {
    let mut a = [o.q_c2, o.q_c1, o.q_t];
    a.sort_unstable();
    (o.kind, a[0], a[1], a[2], o.c_cond)
}

fn kind_name(k: u32) -> &'static str {
    [
        "Neg","Reg","AppReg","BitInv","BitSt0","BitSt1","X","Z","CX","CZ",
        "Swap","R","Hmr","CCX","CCZ","Push","Pop","DbgPrint",
    ][k as usize % 18]
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "ops.bin".to_string());
    let ops = load(&path);
    println!("loaded {} ops from {}", ops.len(), path);

    // 1. Key duplication analysis
    let mut by_key: HashMap<(u32, u64, u64, u64, u64), Vec<usize>> = HashMap::new();
    for (i, o) in ops.iter().enumerate() {
        if matches!(o.kind, 13 | 14) {
            by_key.entry(ccx_key(o)).or_default().push(i);
        }
    }
    let total_ccx = ops.iter().filter(|o| o.kind == 13).count();
    let total_ccz = ops.iter().filter(|o| o.kind == 14).count();
    let mut by_mult: HashMap<usize, usize> = HashMap::new();
    for v in by_key.values() {
        *by_mult.entry(v.len()).or_insert(0) += 1;
    }
    let mut mults: Vec<(usize, usize)> = by_mult.into_iter().collect();
    mults.sort_by_key(|x| x.0);

    println!("\n=== Duplicate-key analysis ===");
    println!("CCX = {}, CCZ = {}", total_ccx, total_ccz);
    println!("Distinct (kind, sorted_qubits, c_cond) keys: {}", by_key.len());
    println!("Key multiplicity distribution (#ops with key seen k times):");
    for (k, n) in mults.iter() {
        println!("  multiplicity {:3}: {:>8} keys  ({} ops)", k, n, k * n);
    }

    // 2. Among duplicate-key pairs (consecutive in time), distribution of GAP
    let mut dup_gaps: Vec<usize> = Vec::new();
    let mut blocked_first_op_kind: HashMap<u32, usize> = HashMap::new();
    let mut blocked_total = 0usize;
    let mut would_pair = 0usize;
    for v in by_key.values() {
        if v.len() < 2 { continue; }
        for win in v.windows(2) {
            let (i, j) = (win[0], win[1]);
            dup_gaps.push(j - i);
            // Check why it doesn't pair via the relaxed rule
            let (aw, ac) = rw_sets(&ops[i]);
            let cc = ops[i].c_cond;
            let mut blocker: Option<(usize, u32, &'static str)> = None;
            for k in (i + 1)..j {
                let o = &ops[k];
                if is_barrier(o) {
                    blocker = Some((k, o.kind, "BARRIER"));
                    break;
                }
                if writes_c_bit(o, cc) {
                    blocker = Some((k, o.kind, "C_BIT_WRITE"));
                    break;
                }
                if !commutes_past(o, &aw, &ac) {
                    blocker = Some((k, o.kind, "WRITE_OR_CTRL_CONFLICT"));
                    break;
                }
            }
            match blocker {
                Some((_, kind, _)) => {
                    *blocked_first_op_kind.entry(kind).or_insert(0) += 1;
                    blocked_total += 1;
                }
                None => would_pair += 1,
            }
        }
    }
    println!("\n=== Same-key consecutive pairs (could in principle cancel) ===");
    println!("Total consecutive same-key duplicate pairs: {}", dup_gaps.len());
    if !dup_gaps.is_empty() {
        let mut g = dup_gaps.clone();
        g.sort_unstable();
        println!(
            "Gap min/p10/p25/median/p75/p90/p99/max : {} / {} / {} / {} / {} / {} / {} / {}",
            g[0],
            g[g.len() / 10],
            g[g.len() / 4],
            g[g.len() / 2],
            g[g.len() * 3 / 4],
            g[g.len() * 9 / 10],
            g[g.len() * 99 / 100],
            g[g.len() - 1]
        );
    }
    println!("Pairs UNBLOCKED (commutable to cancellation): {}", would_pair);
    println!("Pairs BLOCKED by something: {}", blocked_total);
    if !blocked_first_op_kind.is_empty() {
        let mut bk: Vec<(u32, usize)> = blocked_first_op_kind.into_iter().collect();
        bk.sort_by_key(|x| std::cmp::Reverse(x.1));
        println!("\nDominant first-blocker op kinds among blocked pairs:");
        for (kind, n) in bk.iter().take(10) {
            println!("  {:5} {} ({}) : {} pairs", kind_name(*kind), kind, kind_name(*kind), n);
        }
    }
}
