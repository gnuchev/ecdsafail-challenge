//! Native-u256 model of the q1151 apply-hazard (trailmix_ludicrous inverse-apply
//! borrow vent). This is the CPU reference the `apply_trace` bin validates against
//! the circuit (D3) and the CUDA pre-filter ports verbatim.
//!
//! Mechanism (see gpu_hunt/APPLY_FILTER_BUILD.md and the gcd.rs pins):
//!   * Step-6 inversion seeds GCD `v = dx = P.x-Q.x`, apply pair `xr=0, yr=dy`.
//!   * Per divstep i (mirror gcd.rs:388-432): mask u,v to SCHED_J2[i] BEFORE
//!     parity; jump=2 shift-first; subtracted=v[0]; swap on (v_top<u_top) over the
//!     top GAP_J2[i] bits; v-=u.
//!   * Apply (mirror apply_step_reverse gcd.rs:1000-1035, same iter order): halve
//!     yr (i==0: ×s2 then ×t1; i>0: /(2*(1+s2))); swap(xr,yr) if swp; if
//!     subtracted: predicate then yr-=xr mod q.
//!   * Predicate (gated subtracted): anc/cout = [yr<xr] (true full-width borrow);
//!     flag = carryout over the top MSBS=19 bits (lo=237) of (y_after_top+xr_top+1)
//!     where y_after = (yr-xr) mod 2^256 (the -f fold only touches the low LSBS=52
//!     bits + PAD carry, never bit 237). FIRE = subtracted AND (cout != flag).
//!
//! The model is CLEAN-conservative: it predicts only the inverse-apply borrow
//! hazard. A model-CLEAN nonce can still fail full eval for other reasons, so
//! survivors must still run eval_circuit.

use crate::point_add::{SECP256K1_P, TLM_GAP_J2, TLM_SCHED_J2};
use crate::weierstrass_elliptic_curve::WeierstrassEllipticCurve;
use alloy_primitives::U256;
use sha3::digest::XofReader;

pub const ITERS: usize = 258;
pub const MSBS: usize = 19;
pub const LO: usize = 256 - MSBS; // 237

#[inline]
fn q() -> U256 {
    SECP256K1_P
}

#[inline]
fn inv2() -> U256 {
    // (q+1)/2 mod q. q is odd and q+1 < 2^256, so no overflow.
    (q() + U256::from(1u64)) >> 1
}

#[inline]
fn low_mask(bits: usize) -> U256 {
    if bits >= 256 {
        U256::MAX
    } else {
        (U256::from(1u64) << bits) - U256::from(1u64)
    }
}

#[inline]
fn submod(a: U256, b: U256, m: U256) -> U256 {
    if a >= b {
        a - b
    } else {
        m - (b - a)
    }
}

/// One inverse-apply step's modelled result. `xr`/`yr` are post-swap, pre-sub
/// (exactly what the circuit's `controlled_mod_sub_vented` reads).
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelStep {
    pub subtracted: u8,
    pub swp: u8,
    pub s2: u8,
    pub t1: u8,
    pub xr: U256,
    pub yr: U256,
    pub cout: u8,
    pub flag: u8,
    pub fire: u8,
}

/// Run the full 258-step inverse-apply model for one shot `(dx, dy)`.
/// Returns the per-step record (length ITERS).
pub fn apply_model(dx: U256, dy: U256) -> Vec<ModelStep> {
    let qq = q();
    let i2 = inv2();
    let mut u = qq; // GCD u starts at q
    let mut v = dx; // GCD v starts at dx
    let mut xr = U256::ZERO; // apply x_reg
    let mut yr = dy; // apply y_reg
    let mut out = Vec::with_capacity(ITERS);

    for i in 0..ITERS {
        let cur_n = (TLM_SCHED_J2[i] as usize).max(1);
        let mask = low_mask(cur_n);
        u &= mask;
        v &= mask;
        let cmp_eff = (TLM_GAP_J2[i] as usize).min(cur_n).max(1);

        // ── divstep symbols (gcd.rs:388-432) ──
        let t1: u8;
        if i == 0 {
            t1 = if v.bit(0) { 0 } else { 1 }; // v even => shift
            if t1 == 1 {
                v >>= 1;
            }
        } else {
            t1 = 0;
            v >>= 1; // unconditional (v even post-subtract)
        }
        let s2: u8 = if v.bit(0) { 0 } else { 1 };
        if s2 == 1 {
            v >>= 1;
        }
        let subtracted: u8 = if v.bit(0) { 1 } else { 0 };

        let swp: u8 = if i == 0 {
            subtracted // step 0: v=dx<u=q always, so swap == subtracted
        } else {
            // top cmp_eff bits of the cur_n window; strict v_top < u_top
            let sh = cur_n - cmp_eff;
            let m = low_mask(cmp_eff);
            let v_top = (v >> sh) & m;
            let u_top = (u >> sh) & m;
            if subtracted == 1 && v_top < u_top {
                1
            } else {
                0
            }
        };
        if swp == 1 {
            std::mem::swap(&mut u, &mut v);
        }
        if subtracted == 1 {
            v = v.wrapping_sub(u) & mask; // mod-2^cur_n, carry dropped
        }

        // ── apply (apply_step_reverse gcd.rs:1000-1035) ──
        // 1) halve yr
        if i == 0 {
            if s2 == 1 {
                yr = yr.mul_mod(i2, qq);
            }
            if t1 == 1 {
                yr = yr.mul_mod(i2, qq);
            }
        } else {
            yr = yr.mul_mod(i2, qq); // unconditional
            if s2 == 1 {
                yr = yr.mul_mod(i2, qq);
            }
        }
        // 2) swap(xr, yr)
        if swp == 1 {
            std::mem::swap(&mut xr, &mut yr);
        }
        // 3) predicate (post-swap, pre-sub) + sub
        let xr_ps = xr;
        let yr_ps = yr;
        let cout: u8 = if yr_ps < xr_ps { 1 } else { 0 };
        let y_after = yr_ps.wrapping_sub(xr_ps); // mod 2^256 (X-sandwich result)
        let m19 = low_mask(MSBS);
        let yt = (y_after >> LO) & m19;
        let xt = (xr_ps >> LO) & m19;
        let sum = yt + xt + U256::from(1u64);
        let flag: u8 = if (sum >> MSBS) != U256::ZERO { 1 } else { 0 };
        let fire: u8 = subtracted & (cout ^ flag);

        if subtracted == 1 {
            yr = submod(yr, xr, qq);
        }

        out.push(ModelStep {
            subtracted,
            swp,
            s2,
            t1,
            xr: xr_ps,
            yr: yr_ps,
            cout,
            flag,
            fire,
        });
    }
    out
}

/// True iff the modelled inverse-apply borrow vent never fires (necessary clean
/// screen). Survivors still need full eval_circuit.
pub fn apply_hazard_is_clean(dx: U256, dy: U256) -> bool {
    let qq = q();
    let i2 = inv2();
    let mut u = qq;
    let mut v = dx;
    let mut xr = U256::ZERO;
    let mut yr = dy;
    let m19 = low_mask(MSBS);

    for i in 0..ITERS {
        let cur_n = (TLM_SCHED_J2[i] as usize).max(1);
        let mask = low_mask(cur_n);
        u &= mask;
        v &= mask;
        let cmp_eff = (TLM_GAP_J2[i] as usize).min(cur_n).max(1);

        let t1: u8;
        if i == 0 {
            t1 = if v.bit(0) { 0 } else { 1 };
            if t1 == 1 {
                v >>= 1;
            }
        } else {
            t1 = 0;
            v >>= 1;
        }
        let s2: u8 = if v.bit(0) { 0 } else { 1 };
        if s2 == 1 {
            v >>= 1;
        }
        let subtracted: u8 = if v.bit(0) { 1 } else { 0 };
        let swp: u8 = if i == 0 {
            subtracted
        } else {
            let sh = cur_n - cmp_eff;
            let m = low_mask(cmp_eff);
            let v_top = (v >> sh) & m;
            let u_top = (u >> sh) & m;
            if subtracted == 1 && v_top < u_top {
                1
            } else {
                0
            }
        };
        if swp == 1 {
            std::mem::swap(&mut u, &mut v);
        }
        if subtracted == 1 {
            v = v.wrapping_sub(u) & mask;
        }

        if i == 0 {
            if s2 == 1 {
                yr = yr.mul_mod(i2, qq);
            }
            if t1 == 1 {
                yr = yr.mul_mod(i2, qq);
            }
        } else {
            yr = yr.mul_mod(i2, qq);
            if s2 == 1 {
                yr = yr.mul_mod(i2, qq);
            }
        }
        if swp == 1 {
            std::mem::swap(&mut xr, &mut yr);
        }
        if subtracted == 1 {
            let cout: u8 = if yr < xr { 1 } else { 0 };
            let y_after = yr.wrapping_sub(xr);
            let yt = (y_after >> LO) & m19;
            let xt = (xr >> LO) & m19;
            let sum = yt + xt + U256::from(1u64);
            let flag: u8 = if (sum >> MSBS) != U256::ZERO { 1 } else { 0 };
            if cout ^ flag != 0 {
                return false;
            }
            yr = submod(yr, xr, qq);
        }
    }
    true
}

// ─── Fast fixed-base scalar mult of G (Jacobian, single final inverse) ──────────
// Mirrors src/bin/nonce_hunt.rs::Fast so derived inputs are bit-identical.
pub struct Fast {
    p: U256,
    gp: Vec<(U256, U256)>,
}

impl Fast {
    pub fn new(curve: &WeierstrassEllipticCurve) -> Self {
        let p = curve.modulus;
        let mut gp = Vec::with_capacity(256);
        let mut cur = (curve.gx, curve.gy);
        for _ in 0..256 {
            gp.push(cur);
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
        submod(a, b, self.p)
    }
    fn jdbl(&self, x: U256, y: U256, z: U256) -> (U256, U256, U256) {
        if z.is_zero() || y.is_zero() {
            return (U256::ZERO, U256::ZERO, U256::ZERO);
        }
        let aa = self.mulm(x, x);
        let bb = self.mulm(y, y);
        let cc = self.mulm(bb, bb);
        let xb = self.addm(x, bb);
        let d = self.mulm(U256::from(2), self.subm(self.subm(self.mulm(xb, xb), aa), cc));
        let e = self.mulm(U256::from(3), aa);
        let f = self.mulm(e, e);
        let x3 = self.subm(f, self.mulm(U256::from(2), d));
        let y3 = self.subm(self.mulm(e, self.subm(d, x3)), self.mulm(U256::from(8), cc));
        let z3 = self.mulm(self.mulm(U256::from(2), y), z);
        (x3, y3, z3)
    }
    fn jadd_aff(&self, x1: U256, y1: U256, z1: U256, x2: U256, y2: U256) -> (U256, U256, U256) {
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
                return (U256::ZERO, U256::ZERO, U256::ZERO);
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
    pub fn mul_g(&self, k: U256) -> (U256, U256) {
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

/// Read `n` (k1,k2) pairs from the xof and return the apply-model inputs
/// `(dx, dy) = (P.x-Q.x, P.y-Q.y) mod q` where P=k1*G, Q=k2*G. Consumes exactly
/// the same xof prefix as `screen_nonce` so a Simulator built on the same xof
/// afterward sees the identical rng stream.
pub fn derive_dxdy<R: XofReader>(
    xof: &mut R,
    fast: &Fast,
    q_modulus: U256,
    n: usize,
) -> Vec<(U256, U256)> {
    let mut out = Vec::with_capacity(n);
    let mut rb = [[0u8; 32]; 2];
    for _ in 0..n {
        xof.read(&mut rb[0]);
        xof.read(&mut rb[1]);
        let k1 = U256::from_le_bytes(rb[0]);
        let k2 = U256::from_le_bytes(rb[1]);
        let p = fast.mul_g(k1);
        let o = fast.mul_g(k2);
        let dx = submod(p.0, o.0, q_modulus);
        let dy = submod(p.1, o.1, q_modulus);
        out.push((dx, dy));
    }
    out
}
