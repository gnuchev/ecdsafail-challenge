#!/usr/bin/env python3
"""Dump the trailmix jump-GCD schedule (SCHED_J2, GAP_J2, ITERS) from an
arbitrary route's schedule.rs into a binary file consumed by gpu_filter.cu.

The GPU trailmix GCD replay (tlm_gcd_step / tlm_check_gcd_factor in
gpu_filter.cu, mirroring dialog_gcd_classical_filter::tlm_check_gcd_factor)
reads ONLY three per-route schedule quantities:
    ITERS      (loop count == SCHED_J2.len())
    SCHED_J2[ITERS]   per-step register width  (current_n)
    GAP_J2[ITERS]     per-step comparator window (cmp_eff)
No other table (GCD_SUB_K, FOLD_SCHED, ...) is touched by this GCD replay,
and strict_compare is a runtime env flag, not per-route. So this dumper only
needs to parse those three.

Binary layout (all little-endian u32):
    [u32 magic = 0x53434832 ("SCH2")]
    [u32 ITERS]
    [ITERS x u32 SCHED_J2]
    [ITERS x u32 GAP_J2]

Usage:
    python3 dump_sched.py <path/to/schedule.rs> <out.bin>
"""
import re
import struct
import sys

MAGIC = 0x53434832  # "SCH2"


def parse_const_usize(text, name):
    """Parse `pub const NAME: usize = <int>;`."""
    m = re.search(r'pub\s+const\s+' + re.escape(name) + r'\s*:\s*usize\s*=\s*(\d+)\s*;', text)
    if not m:
        return None
    return int(m.group(1))


def parse_u16_slice(text, name):
    """Parse `pub static NAME: &[u16] = &[ ... ];` -> list[int]."""
    # Find the start of the declaration.
    m = re.search(r'pub\s+static\s+' + re.escape(name) + r'\s*:\s*&\[u16\]\s*=\s*&\[', text)
    if not m:
        raise SystemExit(f"ERROR: could not find `pub static {name}: &[u16]` in schedule")
    start = m.end()
    # Find the matching closing `];` (the arrays here have no nested brackets).
    end = text.index(']', start)
    body = text[start:end]
    nums = re.findall(r'\d+', body)
    return [int(x) for x in nums]


def main():
    if len(sys.argv) != 3:
        sys.exit(f"usage: {sys.argv[0]} <schedule.rs> <out.bin>")
    src_path, out_path = sys.argv[1], sys.argv[2]
    with open(src_path, 'r', encoding='utf-8') as f:
        text = f.read()

    iters_const = parse_const_usize(text, 'ITERS')
    sched = parse_u16_slice(text, 'SCHED_J2')
    gap = parse_u16_slice(text, 'GAP_J2')

    if len(sched) != len(gap):
        sys.exit(f"ERROR: SCHED_J2 len {len(sched)} != GAP_J2 len {len(gap)}")
    iters = len(sched)
    if iters_const is not None and iters_const != iters:
        sys.exit(f"ERROR: ITERS const ({iters_const}) != SCHED_J2.len() ({iters})")

    # Sanity: values must fit in the schedule domain [0,256].
    for nm, arr in (('SCHED_J2', sched), ('GAP_J2', gap)):
        for i, x in enumerate(arr):
            if not (0 <= x <= 256):
                sys.exit(f"ERROR: {nm}[{i}] = {x} out of range [0,256]")

    with open(out_path, 'wb') as f:
        f.write(struct.pack('<I', MAGIC))
        f.write(struct.pack('<I', iters))
        f.write(struct.pack('<%dI' % iters, *sched))
        f.write(struct.pack('<%dI' % iters, *gap))

    print(f"wrote {out_path}: ITERS={iters} "
          f"SCHED_J2[0]={sched[0]} SCHED_J2[-1]={sched[-1]} "
          f"GAP_J2[0]={gap[0]} GAP_J2[-1]={gap[-1]} "
          f"(from {src_path})")


if __name__ == '__main__':
    main()
