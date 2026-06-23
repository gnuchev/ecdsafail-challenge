//! ADDITIVE MEASUREMENT-ONLY feasibility-gate probe for the implicit-shift
//! Bernstein-Yang (delta-counter "safegcd") divstep vs the live physical-shift
//! divstep in the trailmix jump-GCD inversion.
//!
//! Run: `cargo run --release --bin by_divstep_probe`
//!
//! Emits a per-phase executed-Toffoli breakdown of the CURRENT forward_gcd_jump
//! (with and without the fused apply) and of the prototype forward_gcd_jump_by,
//! then the NET shift-Toffoli delta. Nothing here is reachable from
//! `point_add::build()`; the live submission is byte-identical.
use quantum_ecc::point_add;

fn main() {
    print!("{}", point_add::run_by_divstep_probe());
}
