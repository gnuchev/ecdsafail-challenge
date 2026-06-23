//! Symbolic execution scanner (LOCAL ANALYSIS, not in submission).
//!
//! Tracks each qubit as a 4 x 256-bit linear signature over (Tx, Ty, Ox, Oy)
//! input bits, plus constant + is_polynomial flags. CCX flips target to
//! polynomial. Counts CCXs whose both controls are still purely classical
//! linear in Ox/Oy — these are LOWERABLE via PushCondition+BitInvert.

use std::collections::HashMap;
use std::fs;

const MAGIC: &[u8; 8] = b"QECCOPS1";
const OP_BYTES: usize = 56;
const NO_QUBIT: u64 = u64::MAX;
const NO_BIT: u64 = u64::MAX;
const N: usize = 256;

#[derive(Clone, Copy)]
struct Op {
    kind: u32,
    q_c2: u64,
    q_c1: u64,
    q_t: u64,
    c_t: u64,
    c_cond: u64,
    r_t: u64,
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn load_ops(p: &str) -> Vec<Op> {
    let bytes = fs::read(p).expect("read ops.bin");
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
            r_t: read_u64(&bytes, off + 48),
        });
        off += OP_BYTES;
    }
    ops
}

#[derive(Clone)]
struct Sig {
    tx: [u64; 4],
    ty: [u64; 4],
    ox: [u64; 4],
    oy: [u64; 4],
    constant: bool,
    is_polynomial: bool,
}

impl Sig {
    fn zero() -> Self {
        Sig { tx: [0; 4], ty: [0; 4], ox: [0; 4], oy: [0; 4], constant: false, is_polynomial: false }
    }
    fn xor_inplace(&mut self, o: &Sig) {
        self.tx[0] ^= o.tx[0]; self.tx[1] ^= o.tx[1]; self.tx[2] ^= o.tx[2]; self.tx[3] ^= o.tx[3];
        self.ty[0] ^= o.ty[0]; self.ty[1] ^= o.ty[1]; self.ty[2] ^= o.ty[2]; self.ty[3] ^= o.ty[3];
        self.ox[0] ^= o.ox[0]; self.ox[1] ^= o.ox[1]; self.ox[2] ^= o.ox[2]; self.ox[3] ^= o.ox[3];
        self.oy[0] ^= o.oy[0]; self.oy[1] ^= o.oy[1]; self.oy[2] ^= o.oy[2]; self.oy[3] ^= o.oy[3];
        self.constant ^= o.constant;
        self.is_polynomial |= o.is_polynomial;
    }
    fn is_classical(&self) -> bool {
        !self.is_polynomial
            && (self.tx[0] | self.tx[1] | self.tx[2] | self.tx[3]) == 0
            && (self.ty[0] | self.ty[1] | self.ty[2] | self.ty[3]) == 0
    }
    fn is_trivial(&self) -> bool {
        !self.is_polynomial && !self.constant
            && (self.tx[0] | self.tx[1] | self.tx[2] | self.tx[3]) == 0
            && (self.ty[0] | self.ty[1] | self.ty[2] | self.ty[3]) == 0
            && (self.ox[0] | self.ox[1] | self.ox[2] | self.ox[3]) == 0
            && (self.oy[0] | self.oy[1] | self.oy[2] | self.oy[3]) == 0
    }
    fn classical_ones(&self) -> u32 {
        self.ox[0].count_ones() + self.ox[1].count_ones() + self.ox[2].count_ones() + self.ox[3].count_ones()
            + self.oy[0].count_ones() + self.oy[1].count_ones() + self.oy[2].count_ones() + self.oy[3].count_ones()
    }
}

fn set_bit(v: &mut [u64; 4], i: usize) {
    v[i / 64] ^= 1u64 << (i % 64);
}

struct Layout {
    tx_qbs: Vec<u64>,
    ty_qbs: Vec<u64>,
    ox_bits: Vec<u64>,
    oy_bits: Vec<u64>,
    prelude_end: usize,
}

fn parse_layout(ops: &[Op]) -> Layout {
    let mut reg_bits: HashMap<u64, Vec<u64>> = HashMap::new();
    let mut reg_qubits: HashMap<u64, Vec<u64>> = HashMap::new();
    let mut prelude_end = 0usize;
    for (i, o) in ops.iter().enumerate() {
        if o.kind == 1 {
            reg_bits.entry(o.r_t).or_default();
            reg_qubits.entry(o.r_t).or_default();
        } else if o.kind == 2 {
            if o.q_t != NO_QUBIT {
                reg_qubits.entry(o.r_t).or_default().push(o.q_t);
            }
            if o.c_t != NO_BIT {
                reg_bits.entry(o.r_t).or_default().push(o.c_t);
            }
        } else {
            prelude_end = i;
            break;
        }
    }
    Layout {
        tx_qbs: reg_qubits.get(&0).cloned().unwrap_or_default(),
        ty_qbs: reg_qubits.get(&1).cloned().unwrap_or_default(),
        ox_bits: reg_bits.get(&2).cloned().unwrap_or_default(),
        oy_bits: reg_bits.get(&3).cloned().unwrap_or_default(),
        prelude_end,
    }
}

#[derive(Clone, Copy)]
enum BitSig {
    Ox(usize),
    Oy(usize),
    Unknown,
}

fn build_bit_map(layout: &Layout) -> HashMap<u64, BitSig> {
    let mut m: HashMap<u64, BitSig> = HashMap::new();
    for (i, b) in layout.ox_bits.iter().enumerate() {
        m.insert(*b, BitSig::Ox(i));
    }
    for (i, b) in layout.oy_bits.iter().enumerate() {
        m.insert(*b, BitSig::Oy(i));
    }
    m
}

fn build_initial_sigs(ops: &[Op], layout: &Layout) -> Vec<Sig> {
    let mut max_q: u64 = 0;
    for o in ops {
        if o.q_c2 != NO_QUBIT && o.q_c2 > max_q { max_q = o.q_c2; }
        if o.q_c1 != NO_QUBIT && o.q_c1 > max_q { max_q = o.q_c1; }
        if o.q_t != NO_QUBIT && o.q_t > max_q { max_q = o.q_t; }
    }
    let n_q = (max_q + 1) as usize;
    let mut sigs: Vec<Sig> = (0..n_q).map(|_| Sig::zero()).collect();
    for (i, q) in layout.tx_qbs.iter().enumerate() {
        set_bit(&mut sigs[*q as usize].tx, i);
    }
    for (i, q) in layout.ty_qbs.iter().enumerate() {
        set_bit(&mut sigs[*q as usize].ty, i);
    }
    sigs
}

struct Counts {
    ccx_total: u64,
    ccx_classical_a: u64,
    ccx_classical_b: u64,
    ccx_either_classical: u64,
    ccx_both_classical: u64,
    // Among either-classical, break down by complexity of the classical signature
    // (number of input bits XOR'd, plus whether constant-only).
    sig_ones_hist: HashMap<u32, u64>,
    // Sample sites for inspection: (op_idx, ones_a, ones_b, const_a, const_b, q_t, q_other_control)
    sample_sites: Vec<(usize, u32, u32, bool, bool, u64, u64)>,
}

fn apply_x_if(sigs: &mut [Sig], bit_map: &HashMap<u64, BitSig>, q: usize, c_cond: u64) {
    if c_cond == NO_BIT {
        sigs[q].constant ^= true;
        return;
    }
    match bit_map.get(&c_cond) {
        Some(BitSig::Ox(i)) => set_bit(&mut sigs[q].ox, *i),
        Some(BitSig::Oy(i)) => set_bit(&mut sigs[q].oy, *i),
        Some(BitSig::Unknown) | None => { sigs[q].is_polynomial = true; }
    }
}

fn run_symexec(ops: &[Op], layout: &Layout, sigs: &mut Vec<Sig>, bit_map: &mut HashMap<u64, BitSig>) -> Counts {
    let n_q = sigs.len();
    let mut counts = Counts {
        ccx_total: 0,
        ccx_classical_a: 0,
        ccx_classical_b: 0,
        ccx_either_classical: 0,
        ccx_both_classical: 0,
        sig_ones_hist: HashMap::new(),
        sample_sites: Vec::new(),
    };
    for (idx, o) in ops.iter().enumerate().skip(layout.prelude_end) {
        let k = o.kind;
        if k == 3 || k == 4 || k == 5 {
            if o.c_t != NO_BIT {
                bit_map.insert(o.c_t, BitSig::Unknown);
            }
            continue;
        }
        if k == 6 {
            if o.q_t != NO_QUBIT && (o.q_t as usize) < n_q {
                apply_x_if(sigs, bit_map, o.q_t as usize, o.c_cond);
            }
            continue;
        }
        if k == 8 {
            if o.q_c1 != NO_QUBIT && o.q_t != NO_QUBIT
                && (o.q_c1 as usize) < n_q && (o.q_t as usize) < n_q
            {
                let src = sigs[o.q_c1 as usize].clone();
                sigs[o.q_t as usize].xor_inplace(&src);
            }
            continue;
        }
        if k == 10 {
            if o.q_c1 != NO_QUBIT && o.q_t != NO_QUBIT
                && (o.q_c1 as usize) < n_q && (o.q_t as usize) < n_q
            {
                sigs.swap(o.q_c1 as usize, o.q_t as usize);
            }
            continue;
        }
        if k == 11 || k == 12 {
            if o.q_t != NO_QUBIT && (o.q_t as usize) < n_q {
                sigs[o.q_t as usize] = Sig::zero();
            }
            if k == 12 && o.c_t != NO_BIT {
                bit_map.insert(o.c_t, BitSig::Unknown);
            }
            continue;
        }
        if k == 13 {
            counts.ccx_total += 1;
            if o.q_c1 != NO_QUBIT && o.q_c2 != NO_QUBIT && o.q_t != NO_QUBIT
                && (o.q_c1 as usize) < n_q && (o.q_c2 as usize) < n_q && (o.q_t as usize) < n_q
            {
                let a_classical = sigs[o.q_c1 as usize].is_classical() && !sigs[o.q_c1 as usize].is_trivial();
                let b_classical = sigs[o.q_c2 as usize].is_classical() && !sigs[o.q_c2 as usize].is_trivial();
                if a_classical { counts.ccx_classical_a += 1; }
                if b_classical { counts.ccx_classical_b += 1; }
                if a_classical || b_classical {
                    counts.ccx_either_classical += 1;
                    let ca = sigs[o.q_c1 as usize].classical_ones();
                    let cb = sigs[o.q_c2 as usize].classical_ones();
                    let const_a = sigs[o.q_c1 as usize].constant;
                    let const_b = sigs[o.q_c2 as usize].constant;
                    // bucket by classical_ones of the classical side
                    let ones = if a_classical { ca } else { cb };
                    *counts.sig_ones_hist.entry(ones).or_insert(0) += 1;
                    if counts.sample_sites.len() < 30 {
                        let other = if a_classical { o.q_c2 } else { o.q_c1 };
                        counts.sample_sites.push((idx, ca, cb, const_a, const_b, o.q_t, other));
                    }
                }
                if a_classical && b_classical { counts.ccx_both_classical += 1; }
                sigs[o.q_t as usize].is_polynomial = true;
            }
            continue;
        }
        // Z, CZ, CCZ: phase only, no qubit-value change
        // Push/Pop/Debug: ignored for value tracking
    }
    counts
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| "ops.bin".to_string());
    let ops = load_ops(&path);
    println!("loaded {} ops from {}", ops.len(), path);

    let layout = parse_layout(&ops);
    println!("\n=== Register layout ===");
    println!("  reg 0 (Tx, quantum): {} qubits", layout.tx_qbs.len());
    println!("  reg 1 (Ty, quantum): {} qubits", layout.ty_qbs.len());
    println!("  reg 2 (Ox, classical bits): {}", layout.ox_bits.len());
    println!("  reg 3 (Oy, classical bits): {}", layout.oy_bits.len());
    println!("  prelude ends at op {}", layout.prelude_end);

    assert_eq!(layout.tx_qbs.len(), N);
    assert_eq!(layout.ty_qbs.len(), N);
    assert_eq!(layout.ox_bits.len(), N);
    assert_eq!(layout.oy_bits.len(), N);

    let mut sigs = build_initial_sigs(&ops, &layout);
    let mut bit_map = build_bit_map(&layout);
    println!("Initialized {} qubit signatures", sigs.len());

    let counts = run_symexec(&ops, &layout, &mut sigs, &mut bit_map);

    println!("\n=== Symbolic execution results ===");
    println!("Total CCX in main body            : {}", counts.ccx_total);
    println!("Control A is purely classical     : {}", counts.ccx_classical_a);
    println!("Control B is purely classical     : {}", counts.ccx_classical_b);
    println!("BOTH controls purely classical    : {}", counts.ccx_both_classical);
    println!("AT LEAST ONE control classical    : {}  <- LOWERABLE candidates", counts.ccx_either_classical);
    println!("Estimated avg-Toffoli saving (~0.5/CCX): {:.0}", counts.ccx_either_classical as f64 * 0.5);
    println!("Score reduction at q1168 (rough)       : {:.0}", counts.ccx_either_classical as f64 * 0.5 * 1168.0);
    println!("\n=== Classical-signature complexity distribution (number of input bits XOR'd) ===");
    let mut hist: Vec<(u32, u64)> = counts.sig_ones_hist.into_iter().collect();
    hist.sort_by_key(|x| x.0);
    let mut total_constant_only = 0u64;
    let mut total_linear_simple = 0u64;
    let mut total_linear_complex = 0u64;
    for (ones, n) in hist.iter() {
        let bucket = if *ones == 0 { "constant-only (free CX, no guard)" }
                     else if *ones == 1 { "linear-1 (guard = single bit, very cheap)" }
                     else if *ones <= 4 { "linear-low (guard = few-bit XOR, cheap)" }
                     else { "linear-high (guard = many-bit XOR)" };
        if *ones == 0 { total_constant_only += n; }
        else if *ones == 1 { total_linear_simple += n; }
        else { total_linear_complex += n; }
        println!("  ones={:>3}  count={:>6}  -- {}", ones, n, bucket);
    }
    println!("\nGrouped:");
    println!("  constant-only (no guard needed) : {}  <- FREE lowering, save 1 CCX/CCX",
             total_constant_only);
    println!("  linear-1 (single-bit guard)     : {}  <- nearly free, 0 extra ops",
             total_linear_simple);
    println!("  linear-multi (k-bit XOR guard)  : {}  <- k extra Push/BitInvert per CCX, still free",
             total_linear_complex);

    if !counts.sample_sites.is_empty() {
        println!("\nFirst {} sample LOWERABLE sites:", counts.sample_sites.len().min(20));
        for (idx, ca, cb, const_a, const_b, q_t, q_other) in counts.sample_sites.iter().take(20) {
            println!("  op_idx={:>9}  a:ones={:>3}/const={}, b:ones={:>3}/const={},  q_target={}, q_other_control={}",
                     idx, ca, const_a, cb, const_b, q_t, q_other);
        }
    }
}
