//! Post-processor: runs sym_exec_scan symbolic execution on ops.bin and rewrites
//! lowerable CCXs in place. Writes the result back to ops.bin.next (or path given).
//!
//! Lowering rules (value-exact):
//!   CCX(c1, c2, t):
//!     - if either control is provably |0⟩ (Zero signature: trivial)  → REMOVE op
//!     - if c1 is provably |1⟩ (constant=true, no other contributions) → replace with CX(c2, t)
//!     - if c2 is provably |1⟩                                          → replace with CX(c1, t)
//!     - otherwise → keep
//!
//! Only the constant-only signature class is rewritten in v1 (888 expected lowerings).
//! Linear-multi signatures (50 cases) need PushCondition+BitInvert materialization,
//! deferred to v2.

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

fn read_u32(b: &[u8], off: usize) -> u32 { u32::from_le_bytes(b[off..off + 4].try_into().unwrap()) }
fn read_u64(b: &[u8], off: usize) -> u64 { u64::from_le_bytes(b[off..off + 8].try_into().unwrap()) }

fn write_u32(out: &mut Vec<u8>, v: u32) { out.extend_from_slice(&v.to_le_bytes()); }
fn write_u64(out: &mut Vec<u8>, v: u64) { out.extend_from_slice(&v.to_le_bytes()); }

fn load_ops(p: &str) -> Vec<Op> {
    let bytes = fs::read(p).expect("read ops.bin");
    assert_eq!(&bytes[..8], MAGIC);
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

fn write_ops(path: &str, ops: &[Op]) {
    let mut out: Vec<u8> = Vec::with_capacity(16 + ops.len() * OP_BYTES);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(ops.len() as u64).to_le_bytes());
    for o in ops {
        write_u32(&mut out, o.kind);
        write_u32(&mut out, 0);
        write_u64(&mut out, o.q_c2);
        write_u64(&mut out, o.q_c1);
        write_u64(&mut out, o.q_t);
        write_u64(&mut out, o.c_t);
        write_u64(&mut out, o.c_cond);
        write_u64(&mut out, o.r_t);
    }
    fs::write(path, out).expect("write");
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
    fn zero() -> Self { Sig { tx: [0; 4], ty: [0; 4], ox: [0; 4], oy: [0; 4], constant: false, is_polynomial: false } }
    fn xor_inplace(&mut self, o: &Sig) {
        for i in 0..4 { self.tx[i] ^= o.tx[i]; self.ty[i] ^= o.ty[i]; self.ox[i] ^= o.ox[i]; self.oy[i] ^= o.oy[i]; }
        self.constant ^= o.constant;
        self.is_polynomial |= o.is_polynomial;
    }
    fn is_classical(&self) -> bool {
        !self.is_polynomial
            && (self.tx[0] | self.tx[1] | self.tx[2] | self.tx[3]) == 0
            && (self.ty[0] | self.ty[1] | self.ty[2] | self.ty[3]) == 0
    }
    fn is_trivial_zero(&self) -> bool {
        !self.is_polynomial && !self.constant
            && (self.tx[0] | self.tx[1] | self.tx[2] | self.tx[3]) == 0
            && (self.ty[0] | self.ty[1] | self.ty[2] | self.ty[3]) == 0
            && (self.ox[0] | self.ox[1] | self.ox[2] | self.ox[3]) == 0
            && (self.oy[0] | self.oy[1] | self.oy[2] | self.oy[3]) == 0
    }
    fn is_constant_one(&self) -> bool {
        !self.is_polynomial && self.constant
            && (self.tx[0] | self.tx[1] | self.tx[2] | self.tx[3]) == 0
            && (self.ty[0] | self.ty[1] | self.ty[2] | self.ty[3]) == 0
            && (self.ox[0] | self.ox[1] | self.ox[2] | self.ox[3]) == 0
            && (self.oy[0] | self.oy[1] | self.oy[2] | self.oy[3]) == 0
    }
}

fn set_bit(v: &mut [u64; 4], i: usize) { v[i / 64] ^= 1u64 << (i % 64); }

#[derive(Clone, Copy)]
enum BitSig { Ox(usize), Oy(usize), Unknown }

struct Layout {
    tx_qbs: Vec<u64>, ty_qbs: Vec<u64>,
    ox_bits: Vec<u64>, oy_bits: Vec<u64>,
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
            if o.q_t != NO_QUBIT { reg_qubits.entry(o.r_t).or_default().push(o.q_t); }
            if o.c_t != NO_BIT { reg_bits.entry(o.r_t).or_default().push(o.c_t); }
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

fn build_initial_sigs(ops: &[Op], layout: &Layout) -> Vec<Sig> {
    let mut max_q: u64 = 0;
    for o in ops {
        if o.q_c2 != NO_QUBIT && o.q_c2 > max_q { max_q = o.q_c2; }
        if o.q_c1 != NO_QUBIT && o.q_c1 > max_q { max_q = o.q_c1; }
        if o.q_t != NO_QUBIT && o.q_t > max_q { max_q = o.q_t; }
    }
    let n_q = (max_q + 1) as usize;
    let mut sigs: Vec<Sig> = (0..n_q).map(|_| Sig::zero()).collect();
    for (i, q) in layout.tx_qbs.iter().enumerate() { set_bit(&mut sigs[*q as usize].tx, i); }
    for (i, q) in layout.ty_qbs.iter().enumerate() { set_bit(&mut sigs[*q as usize].ty, i); }
    sigs
}

fn build_bit_map(layout: &Layout) -> HashMap<u64, BitSig> {
    let mut m: HashMap<u64, BitSig> = HashMap::new();
    for (i, b) in layout.ox_bits.iter().enumerate() { m.insert(*b, BitSig::Ox(i)); }
    for (i, b) in layout.oy_bits.iter().enumerate() { m.insert(*b, BitSig::Oy(i)); }
    m
}

fn apply_x_if(sigs: &mut [Sig], bit_map: &HashMap<u64, BitSig>, q: usize, c_cond: u64) {
    if c_cond == NO_BIT { sigs[q].constant ^= true; return; }
    match bit_map.get(&c_cond) {
        Some(BitSig::Ox(i)) => set_bit(&mut sigs[q].ox, *i),
        Some(BitSig::Oy(i)) => set_bit(&mut sigs[q].oy, *i),
        _ => sigs[q].is_polynomial = true,
    }
}

struct State {
    sigs: Vec<Sig>,
    bit_map: HashMap<u64, BitSig>,
    cond_depth: u32,
    skipped: u64,
    replaced: u64,
}

fn handle_bit_op(st: &mut State, o: &Op) { if o.c_t != NO_BIT { st.bit_map.insert(o.c_t, BitSig::Unknown); } }

fn handle_x(st: &mut State, o: &Op) {
    let n_q = st.sigs.len();
    if o.q_t == NO_QUBIT { return; }
    let t = o.q_t as usize;
    if t >= n_q { return; }
    if st.cond_depth > 0 { st.sigs[t].is_polynomial = true; return; }
    apply_x_if(&mut st.sigs, &st.bit_map, t, o.c_cond);
}

fn handle_cx(st: &mut State, o: &Op) {
    let n_q = st.sigs.len();
    if o.q_c1 == NO_QUBIT || o.q_t == NO_QUBIT { return; }
    let c = o.q_c1 as usize;
    let t = o.q_t as usize;
    if c >= n_q || t >= n_q { return; }
    if st.cond_depth > 0 { st.sigs[t].is_polynomial = true; return; }
    let src = st.sigs[c].clone();
    st.sigs[t].xor_inplace(&src);
}

fn handle_swap(st: &mut State, o: &Op) {
    let n_q = st.sigs.len();
    if o.q_c1 == NO_QUBIT || o.q_t == NO_QUBIT { return; }
    let a = o.q_c1 as usize;
    let b = o.q_t as usize;
    if a >= n_q || b >= n_q { return; }
    if st.cond_depth > 0 {
        st.sigs[a].is_polynomial = true;
        st.sigs[b].is_polynomial = true;
    } else {
        st.sigs.swap(a, b);
    }
}

fn handle_reset(st: &mut State, o: &Op) {
    let n_q = st.sigs.len();
    if o.q_t == NO_QUBIT { return; }
    let t = o.q_t as usize;
    if t >= n_q { return; }
    if st.cond_depth > 0 {
        st.sigs[t].is_polynomial = true;
    } else {
        st.sigs[t] = Sig::zero();
    }
    if o.kind == 12 && o.c_t != NO_BIT { st.bit_map.insert(o.c_t, BitSig::Unknown); }
}

enum CcxAction { Skip, ReplaceCx { ctrl: u64, tgt: u64 }, Keep }

fn classify_ccx(st: &State, o: &Op) -> CcxAction {
    let n_q = st.sigs.len();
    if o.q_c1 == NO_QUBIT || o.q_c2 == NO_QUBIT || o.q_t == NO_QUBIT { return CcxAction::Keep; }
    if (o.q_c1 as usize) >= n_q || (o.q_c2 as usize) >= n_q || (o.q_t as usize) >= n_q {
        return CcxAction::Keep;
    }
    let s1 = &st.sigs[o.q_c1 as usize];
    let s2 = &st.sigs[o.q_c2 as usize];
    if s1.is_trivial_zero() || s2.is_trivial_zero() { return CcxAction::Skip; }
    if s1.is_constant_one() { return CcxAction::ReplaceCx { ctrl: o.q_c2, tgt: o.q_t }; }
    if s2.is_constant_one() { return CcxAction::ReplaceCx { ctrl: o.q_c1, tgt: o.q_t }; }
    CcxAction::Keep
}

fn handle_ccx(st: &mut State, o: &Op, out: &mut Vec<Op>) {
    let action = classify_ccx(st, o);
    match action {
        CcxAction::Skip => { st.skipped += 1; }
        CcxAction::ReplaceCx { ctrl, tgt } => {
            let mut new_op = *o;
            new_op.kind = 8;
            new_op.q_c1 = ctrl;
            new_op.q_c2 = NO_QUBIT;
            new_op.q_t = tgt;
            // Update target signature via CX semantics (XOR ctrl sig into tgt sig).
            let n_q = st.sigs.len();
            if (ctrl as usize) < n_q && (tgt as usize) < n_q {
                let src = st.sigs[ctrl as usize].clone();
                st.sigs[tgt as usize].xor_inplace(&src);
            }
            out.push(new_op);
            st.replaced += 1;
        }
        CcxAction::Keep => {
            // Mark target polynomial (CCX always makes its target polynomial)
            let n_q = st.sigs.len();
            if (o.q_t as usize) < n_q {
                st.sigs[o.q_t as usize].is_polynomial = true;
            }
            out.push(*o);
        }
    }
}

fn rewrite(ops: &mut Vec<Op>) -> (u64, u64) {
    let layout = parse_layout(ops);
    let mut st = State {
        sigs: build_initial_sigs(ops, &layout),
        bit_map: build_bit_map(&layout),
        cond_depth: 0,
        skipped: 0,
        replaced: 0,
    };

    let mut out: Vec<Op> = Vec::with_capacity(ops.len());
    for (i, o) in ops.iter().enumerate() {
        if i <= layout.prelude_end { out.push(*o); continue; }
        match o.kind {
            15 => { st.cond_depth += 1; out.push(*o); }
            16 => { if st.cond_depth > 0 { st.cond_depth -= 1; } out.push(*o); }
            3 | 4 | 5 => { handle_bit_op(&mut st, o); out.push(*o); }
            6 => { handle_x(&mut st, o); out.push(*o); }
            8 => { handle_cx(&mut st, o); out.push(*o); }
            10 => { handle_swap(&mut st, o); out.push(*o); }
            11 | 12 => { handle_reset(&mut st, o); out.push(*o); }
            13 => { handle_ccx(&mut st, o, &mut out); }
            _ => { out.push(*o); }
        }
    }
    *ops = out;
    (st.skipped, st.replaced)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let in_path = args.get(1).cloned().unwrap_or_else(|| "ops.bin".to_string());
    let out_path = args.get(2).cloned().unwrap_or_else(|| "ops.bin".to_string());
    let mut ops = load_ops(&in_path);
    println!("loaded {} ops from {}", ops.len(), in_path);
    let (skipped, replaced) = rewrite(&mut ops);
    println!("ZERO-control CCXs skipped : {}", skipped);
    println!("ONE-control CCXs → CX     : {}", replaced);
    println!("Total CCXs lowered        : {}", skipped + replaced);
    println!("Writing {} ops to {}", ops.len(), out_path);
    write_ops(&out_path, &ops);
}
