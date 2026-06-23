// gpu_filter_pz.cu — GPU port of the trailmix SHRUNKEN-PZ classical support filter (ecdsa.fail).
//
// Derived from gpu_filter.cu (jump-GCD filter). The SHAKE256 + EC Montgomery
// input-gen, the state-file loader, batch inversion, and the per-nonce 9024-shot
// /2-factor (dx, c) loop are KEPT VERBATIM. The ONLY change is the per-factor
// check: the jump-GCD replay (tlm_check_gcd_factor / tlm_gcd_step,
// SCHED_J2/GAP_J2) is REPLACED by `pz_factor_is_clean`, a bit-exact port of the
// q975 support screen's per-factor recurrence
//   ecdsafail-trailmix-q975-public/src/point_add/trailmix_port/inversion/shrunken_pz_schedule.rs
//   :: repair_sample (lines 509-582), with repair_margin = 0
// driven by the EFFECTIVE per-step caps the support model uses
// (thin.widths AFTER the q-budget transform in thin_factor_repairs_u256), plus
// the RAW SHRUNKEN_PZ_* consts for the inner min() clamp. BOTH cap sets are
// loaded from q975_pz_sched.bin (magic "PZSC").
//
// A nonce is SUPPORT-CLEAN iff all 9024 shots pass pz_factor_is_clean for BOTH
// dx and c (early-bail on the first dirty factor). This matches
// support_report_for_xof (mod.rs:349-394, pass iff miss_factors==0).
//
// CORRECTNESS — read the blueprint top_risk before touching this:
//   * a/b/ca/cb are 512-bit (u32[16]). NOT 256-bit. The transient cb<<s2, b<<s,
//     and ca+=cbs overflow 256 bits before bitlen is taken (peak A+B+ca+cb+q=741
//     at step ~348); a 256-bit wrap corrupts later steps and silently diverges.
//   * q is u128 (split hi/lo). s2 = q.trailing_zeros() spans 128 bits.
//   * The verdict is necessary-not-sufficient: a CLEAN nonce is a CANDIDATE; the
//     ~1/19 eval-clean phase/value hazard is NOT modeled. Keep downstream confirm.
//
// State file (q975 route): produced by dump_pz_gpu_state (GPU1 layout, ai=0):
//   magic 0x47505531, n_ops u64, tx0 u64, tx1 u64, base_pt u32, 25x base_st u64,
//   odd_u u32, k2 u32, k2f0 u32, active_iters(=0) u32, compare_bits(=0) u32,
//   (no aw/cb/bw arrays since ai==0),
//   comb 32*256*16 u32, probe u64, k1 U256, k2 U256.
//
// Schedule file (q975 route): q975_pz_sched.bin (magic 0x505a5343 "PZSC"):
//   u32 magic, u32 NSTEPS(=530),
//   EFF_A[530] EFF_B EFF_CA EFF_CB EFF_Q   (5 contiguous u16[530] blocks),
//   RAW_A[530] RAW_B RAW_CA RAW_CB RAW_Q.
//
// Build (WSL):
//   export PATH=$PATH:/usr/local/cuda/bin
//   nvcc -O3 -arch=sm_89 -diag-suppress 1650 gpu_filter_pz.cu -o gpu_filter_pz
// Run:
//   GPU_STATE=/path/q975_state.bin GPU_PZ_SCHED=/path/q975_pz_sched.bin \
//     ./gpu_filter_pz <start> <count> [T]
// Factor-level parity gate (layer 1):
//   GPU_PZ_SCHED=/path/q975_pz_sched.bin ./gpu_filter_pz pzcheck /path/q975_pz_factors.bin
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

#define CK(x) do{ cudaError_t e=(x); if(e){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)

// ───────────────────────── field arithmetic + EC (VERBATIM from gpu_filter.cu) ─────────────────────────
__device__ __constant__ u32 P[8]  = {0xFFFFFC2F,0xFFFFFFFE,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF};
#define C_LOW  0x000003D1u

__device__ __forceinline__ bool geP(const u32 a[8]){
    for(int i=7;i>=0;i--){ if(a[i]!=P[i]) return a[i]>P[i]; }
    return true;
}
__device__ __forceinline__ void subP(u32 a[8]){
    u64 b=0;
    for(int i=0;i<8;i++){ u64 t=(u64)a[i]-P[i]-b; a[i]=(u32)t; b=(t>>63)&1; }
}
__device__ __forceinline__ void addmod(u32 a[8], const u32 b[8]){
    u64 c=0; for(int i=0;i<8;i++){ u64 t=(u64)a[i]+b[i]+c; a[i]=(u32)t; c=t>>32; }
    if(c || geP(a)) subP(a);
}
__device__ __forceinline__ void submod(u32 a[8], const u32 b[8]){
    u64 br=0; u32 t[8];
    for(int i=0;i<8;i++){ u64 d=(u64)a[i]-b[i]-br; t[i]=(u32)d; br=(d>>63)&1; }
    if(br){ u64 c=0; for(int i=0;i<8;i++){ u64 s=(u64)t[i]+P[i]+c; t[i]=(u32)s; c=s>>32; } }
    for(int i=0;i<8;i++) a[i]=t[i];
}
__device__ __forceinline__ void mul_raw(const u32 a[8], const u32 b[8], u32 prod[16]){
    u64 r[16]; for(int i=0;i<16;i++) r[i]=0;
    for(int i=0;i<8;i++){
        u64 carry=0;
        for(int j=0;j<8;j++){ u64 cur = r[i+j] + (u64)a[i]*b[j] + carry; r[i+j]=(u32)cur; carry=cur>>32; }
        r[i+8]+=carry;
    }
    for(int i=0;i<16;i++) prod[i]=(u32)r[i];
}
__device__ __forceinline__ void sk_one_fold(u32 w[16]){
    u64 acc[10];
    #pragma unroll
    for(int i=0;i<10;i++) acc[i]=0;
    #pragma unroll
    for(int i=0;i<8;i++) acc[i]=w[i];
    u64 carry=0;
    #pragma unroll
    for(int i=0;i<8;i++){ u64 cur = acc[i] + (u64)w[8+i]*C_LOW + carry; acc[i]=(u32)cur; carry=cur>>32; }
    acc[8]+=carry;
    carry=0;
    #pragma unroll
    for(int i=0;i<8;i++){ u64 cur = acc[i+1] + (u64)w[8+i] + carry; acc[i+1]=(u32)cur; carry=cur>>32; }
    acc[9]+=carry;
    #pragma unroll
    for(int i=0;i<16;i++) w[i] = (i<10)?(u32)acc[i]:0;
}
__device__ __forceinline__ void reduce512(u32 t[16], u32 out[8]){
    u32 w[16];
    #pragma unroll
    for(int i=0;i<16;i++) w[i]=t[i];
    sk_one_fold(w);
    sk_one_fold(w);
    #pragma unroll
    for(int i=0;i<8;i++) out[i]=w[i];
    if(geP(out)) subP(out);
    if(geP(out)) subP(out);
}
__device__ __forceinline__ void mulmod(const u32 a[8], const u32 b[8], u32 out[8]){ u32 prod[16]; mul_raw(a,b,prod); reduce512(prod,out); }
__device__ __forceinline__ void sqrmod(const u32 a[8], u32 out[8]){ mulmod(a,a,out); }
__device__ __forceinline__ void cpy(u32 d[8], const u32 s[8]){ for(int i=0;i<8;i++) d[i]=s[i]; }
__device__ __forceinline__ void setOne(u32 a[8]){ a[0]=1; for(int i=1;i<8;i++) a[i]=0; }
__device__ __forceinline__ void setZero(u32 a[8]){ for(int i=0;i<8;i++) a[i]=0; }
__device__ __forceinline__ bool isZero(const u32 a[8]){ for(int i=0;i<8;i++) if(a[i]) return false; return true; }
__device__ __forceinline__ bool eq(const u32 a[8], const u32 b[8]){ for(int i=0;i<8;i++) if(a[i]!=b[i]) return false; return true; }

__device__ __constant__ u32 PM2[8]={0xFFFFFC2D,0xFFFFFFFE,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF};
__device__ void invmod(const u32 a[8], u32 out[8]){
    u32 r[8]={1,0,0,0,0,0,0,0}; u32 base[8]; cpy(base,a);
    for(int i=0;i<256;i++){
        if((PM2[i>>5]>>(i&31))&1){ u32 t[8]; mulmod(r,base,t); cpy(r,t); }
        u32 t[8]; sqrmod(base,t); cpy(base,t);
    }
    cpy(out,r);
}

struct Jac { u32 X[8],Y[8],Z[8]; };
__device__ __forceinline__ bool jacInf(const Jac&p){ return isZero(p.Z); }
__device__ void jacDouble(const Jac&p, Jac&r){
    if(jacInf(p) || isZero(p.Y)){ for(int i=0;i<8;i++){r.X[i]=0;r.Y[i]=0;r.Z[i]=0;} return; }
    u32 YY[8],S[8],M[8],t[8],t2[8];
    sqrmod(p.Y,YY);
    mulmod(p.X,YY,S); u32 four[8]={4,0,0,0,0,0,0,0}; mulmod(S,four,S);
    sqrmod(p.X,M); u32 three[8]={3,0,0,0,0,0,0,0}; mulmod(M,three,M);
    sqrmod(M,r.X); submod(r.X,S); submod(r.X,S);
    sqrmod(YY,t2); u32 eight[8]={8,0,0,0,0,0,0,0}; mulmod(t2,eight,t2);
    submod(S,r.X); mulmod(M,S,t); submod(t,t2); cpy(r.Y,t);
    u32 yz[8]; cpy(yz,p.Y); addmod(yz,p.Y); mulmod(yz,p.Z,r.Z);
}
__device__ void jacAddAff(const Jac&p, const u32 qx[8], const u32 qy[8], Jac&r){
    if(jacInf(p)){ cpy(r.X,qx); cpy(r.Y,qy); for(int i=0;i<8;i++) r.Z[i]=(i==0); return; }
    u32 Z1Z1[8],U2[8],S2[8],H[8],R[8],H2[8],H3[8],U1H2[8],t[8];
    sqrmod(p.Z,Z1Z1);
    mulmod(qx,Z1Z1,U2);
    mulmod(Z1Z1,p.Z,t); mulmod(qy,t,S2);
    if(eq(p.X,U2)){
        if(eq(p.Y,S2)){ jacDouble(p,r); return; }
        for(int i=0;i<8;i++){r.X[i]=0;r.Y[i]=0;r.Z[i]=0;} return;
    }
    cpy(H,U2); submod(H,p.X);
    cpy(R,S2); submod(R,p.Y);
    sqrmod(H,H2); mulmod(H2,H,H3); mulmod(p.X,H2,U1H2);
    sqrmod(R,r.X); submod(r.X,H3); submod(r.X,U1H2); submod(r.X,U1H2);
    cpy(t,U1H2); submod(t,r.X); mulmod(R,t,r.Y); u32 s1h3[8]; mulmod(p.Y,H3,s1h3); submod(r.Y,s1h3);
    mulmod(p.Z,H,r.Z);
}

// ───────────────────────── Keccak / SHAKE256 (VERBATIM from gpu_filter.cu) ─────────────────────────
#define ROTL64(x,n) (((x)<<(n))|((x)>>(64-(n))))
__device__ __constant__ int kf_rotc[24] = {1,3,6,10,15,21,28,36,45,55,2,14,27,41,56,8,25,43,62,18,39,61,20,44};
__device__ __constant__ int kf_piln[24] = {10,7,11,17,18,3,5,16,8,21,24,4,15,23,19,13,12,2,20,14,22,9,6,1};
__device__ __constant__ u64 kf_rndc[24] = {
 0x0000000000000001ULL,0x0000000000008082ULL,0x800000000000808aULL,0x8000000080008000ULL,
 0x000000000000808bULL,0x0000000080000001ULL,0x8000000080008081ULL,0x8000000000008009ULL,
 0x000000000000008aULL,0x0000000000000088ULL,0x0000000080008009ULL,0x000000008000000aULL,
 0x000000008000808bULL,0x800000000000008bULL,0x8000000000008089ULL,0x8000000000008003ULL,
 0x8000000000008002ULL,0x8000000000000080ULL,0x000000000000800aULL,0x800000008000000aULL,
 0x8000000080008081ULL,0x8000000000008080ULL,0x0000000080000001ULL,0x8000000080008008ULL};
__device__ void keccakf(u64 st[25]){
    u64 t, bc[5];
    for(int round=0; round<24; round++){
        for(int i=0;i<5;i++) bc[i]=st[i]^st[i+5]^st[i+10]^st[i+15]^st[i+20];
        for(int i=0;i<5;i++){ t = bc[(i+4)%5] ^ ROTL64(bc[(i+1)%5],1); for(int j=0;j<25;j+=5) st[j+i]^=t; }
        t=st[1];
        for(int i=0;i<24;i++){ int j=kf_piln[i]; bc[0]=st[j]; st[j]=ROTL64(t, kf_rotc[i]); t=bc[0]; }
        for(int j=0;j<25;j+=5){ for(int i=0;i<5;i++) bc[i]=st[j+i]; for(int i=0;i<5;i++) st[j+i]^=(~bc[(i+1)%5]) & bc[(i+2)%5]; }
        st[0]^=kf_rndc[round];
    }
}

// ───────────────────────── comb + seed globals (VERBATIM from gpu_filter.cu) ─────────────────────────
__device__ u32* d_comb;  // [32*256*16]
__device__ __forceinline__ const u32* comb_x(int j,int d){ return &d_comb[((j*256+d)*16)]; }
__device__ __forceinline__ const u32* comb_y(int j,int d){ return &d_comb[((j*256+d)*16)+8]; }
__device__ void comb_mul_jac(const u32 k[8], Jac& acc){
    for(int i=0;i<8;i++){ acc.X[i]=0; acc.Y[i]=0; acc.Z[i]=0; }
    for(int j=0;j<32;j++){
        u32 byte=(k[j>>2]>>((j&3)*8))&0xffu;
        if(byte){ Jac r; jacAddAff(acc, comb_x(j,byte), comb_y(j,byte), r); acc=r; }
    }
}

__device__ __constant__ u64 d_base_st[25];
__device__ __constant__ int d_base_pt;
__device__ __constant__ u64 d_tx0, d_tx1;

__device__ void feed_x_op_dev(u64 st[25], int& pt, u64 q){
    uint8_t* sb=(uint8_t*)st; const int rate=136;
    const uint8_t kind=6; sb[pt]^=kind; if(++pt==rate){keccakf(st);pt=0;}
    u64 NO=~0ull;
    for(int b=0;b<8;b++){ sb[pt]^=(uint8_t)(NO>>(b*8)); if(++pt==rate){keccakf(st);pt=0;} }
    for(int b=0;b<8;b++){ sb[pt]^=(uint8_t)(NO>>(b*8)); if(++pt==rate){keccakf(st);pt=0;} }
    for(int b=0;b<8;b++){ sb[pt]^=(uint8_t)(q>>(b*8)); if(++pt==rate){keccakf(st);pt=0;} }
    for(int r=0;r<3;r++) for(int b=0;b<8;b++){ sb[pt]^=(uint8_t)(NO>>(b*8)); if(++pt==rate){keccakf(st);pt=0;} }
}
__device__ __forceinline__ void nonce_absorb(u64 st[25], int& pt, u64 nonce){
    for(int i=0;i<25;i++) st[i]=d_base_st[i];
    pt = d_base_pt;
    for(int i=0;i<48;i++){ u64 q=((nonce>>i)&1)?d_tx1:d_tx0; feed_x_op_dev(st,pt,q); feed_x_op_dev(st,pt,q); }
}

struct Squeezer { u64 st[25]; int pt; };
__device__ void squeeze_init(Squeezer& s, u64 nonce){
    int pt; nonce_absorb(s.st, pt, nonce);
    uint8_t* sb=(uint8_t*)s.st; sb[pt]^=0x1F; sb[135]^=0x80; keccakf(s.st);
    s.pt=0;
}
__device__ __forceinline__ void squeeze_bytes(Squeezer& s, uint8_t* out, int n){
    uint8_t* sb=(uint8_t*)s.st;
    for(int i=0;i<n;i++){ if(s.pt==136){ keccakf(s.st); s.pt=0; } out[i]=sb[s.pt++]; }
}

// ═════════════════════════ SHRUNKEN-PZ schedule + per-factor support check ═════════════════════════
#define MAX_PZ_ITERS 530
#define PZ_NSTEPS 530
__device__ __constant__ int d_pz_iters = PZ_NSTEPS;   // active NSTEPS (overwritten by GPU_PZ_SCHED).

// EFFECTIVE per-step caps (thin.widths after the q-budget transform). These are
// what the support screen compares `need` against (miss iff need > EFF).
__device__ __constant__ u16 PZ_A[MAX_PZ_ITERS];
__device__ __constant__ u16 PZ_B[MAX_PZ_ITERS];
__device__ __constant__ u16 PZ_CA[MAX_PZ_ITERS];
__device__ __constant__ u16 PZ_CB[MAX_PZ_ITERS];
__device__ __constant__ u16 PZ_Q[MAX_PZ_ITERS];
// RAW SHRUNKEN_PZ_* consts. The inner clamp need = min(max(val,1), RAW). Both
// EFF and RAW are load-bearing (e.g. where RAW=0 the cell is never a miss).
__device__ __constant__ u16 RAW_A[MAX_PZ_ITERS];
__device__ __constant__ u16 RAW_B[MAX_PZ_ITERS];
__device__ __constant__ u16 RAW_CA[MAX_PZ_ITERS];
__device__ __constant__ u16 RAW_CB[MAX_PZ_ITERS];
__device__ __constant__ u16 RAW_Q[MAX_PZ_ITERS];

// ── 512-bit (u32[16] LE) helpers. 16-limb is MANDATORY (transient peak ~741b). ──
typedef u32 W16[16];
__device__ __forceinline__ void w_cpy(u32 d[16], const u32 s[16]){ for(int i=0;i<16;i++) d[i]=s[i]; }
__device__ __forceinline__ void w_setZero(u32 a[16]){ for(int i=0;i<16;i++) a[i]=0; }
__device__ __forceinline__ void w_setU32(u32 a[16], u32 v){ a[0]=v; for(int i=1;i<16;i++) a[i]=0; }
__device__ __forceinline__ bool w_isZero(const u32 a[16]){ for(int i=0;i<16;i++) if(a[i]) return false; return true; }
__device__ __forceinline__ bool w_isOne(const u32 a[16]){ if(a[0]!=1u) return false; for(int i=1;i<16;i++) if(a[i]) return false; return true; }
// secp256k1 p = 2^256 - 2^32 - 977 as 16-limb.
__device__ __forceinline__ void w_setP(u32 a[16]){
    a[0]=0xFFFFFC2Fu; a[1]=0xFFFFFFFEu;
    for(int i=2;i<8;i++) a[i]=0xFFFFFFFFu;
    for(int i=8;i<16;i++) a[i]=0u;
}
__device__ __forceinline__ int w_bitlen(const u32 a[16]){
    for(int i=15;i>=0;i--){ if(a[i]){ return i*32 + (32 - __clz(a[i])); } }
    return 0;
}
__device__ __forceinline__ bool w_lt(const u32 a[16], const u32 b[16]){
    for(int i=15;i>=0;i--){ if(a[i]!=b[i]) return a[i]<b[i]; }
    return false;
}
__device__ __forceinline__ bool w_ge(const u32 a[16], const u32 b[16]){ return !w_lt(a,b); }
__device__ __forceinline__ bool w_gt(const u32 a[16], const u32 b[16]){ return w_lt(b,a); }
// a += b (512-bit; result fits 512b — guaranteed by the schedule).
__device__ __forceinline__ void w_add(u32 a[16], const u32 b[16]){
    u64 carry=0;
    for(int i=0;i<16;i++){ u64 s=(u64)a[i]+b[i]+carry; a[i]=(u32)s; carry=s>>32; }
}
// a -= b (a >= b guaranteed).
__device__ __forceinline__ void w_sub(u32 a[16], const u32 b[16]){
    u64 borrow=0;
    for(int i=0;i<16;i++){ u64 d=(u64)a[i]-b[i]-borrow; a[i]=(u32)d; borrow=(d>>63)&1; }
}
// dst = src << n  (variable shift, n up to ~511; here n <= ~300).
__device__ __forceinline__ void w_shl(const u32 src[16], u32 n, u32 dst[16]){
    for(int i=0;i<16;i++) dst[i]=0;
    u32 word = n>>5, bit = n&31;
    if(bit==0){
        for(int i=0;i<16;i++){ if(i+(int)word<16) dst[i+word]=src[i]; }
    } else {
        for(int i=0;i<16;i++){
            u32 lo=src[i];
            int dlo=i+word;     if(dlo<16)  dst[dlo] |= lo<<bit;
            int dhi=i+word+1;   if(dhi<16)  dst[dhi] |= lo>>(32-bit);
        }
    }
}
// a >>= 1
__device__ __forceinline__ void w_shr1(u32 a[16]){
    for(int i=0;i<16;i++){ u32 nxt=(i<15)?a[i+1]:0u; a[i]=(a[i]>>1)|(nxt<<31); }
}
__device__ __forceinline__ void w_widen8(const u32 f8[8], u32 dst[16]){
    for(int i=0;i<8;i++) dst[i]=f8[i];
    for(int i=8;i<16;i++) dst[i]=0u;
}

// 128-bit quotient register, split hi/lo.
struct U128 { u64 lo, hi; };
__device__ __forceinline__ bool q_isZero(const U128& q){ return q.lo==0 && q.hi==0; }
// blq(q) == 128 - clz(q|1)  (matches Rust blq: 128 - (q|1).leading_zeros()).
__device__ __forceinline__ int blq(const U128& q){
    if(q.hi) return 64 + (64 - __clzll(q.hi));
    return 64 - __clzll(q.lo | 1ULL);
}
// trailing_zeros over 128 bits (index of lowest SET bit). q != 0 guaranteed by caller.
__device__ __forceinline__ int q_ctz(const U128& q){
    if(q.lo) return __ffsll((long long)q.lo) - 1;
    return 64 + (__ffsll((long long)q.hi) - 1);
}
// q ^= (1 << s). BIT-EXACT NOTE: the Rust reference does `q ^= 1u128 << s`.
// In a RELEASE build (the only build the frontier tooling / dumper run in) Rust
// masks an out-of-range u128 shift to `s & 127` (verified: 1u128 << 255 sets bit
// 127). The division substep's s can reach ~255 for a tiny factor (s = bl(a) -
// bl(b)), so we MUST mask identically. (The multiply substep's s2 =
// trailing_zeros(q) is always < 128, so the mask is a no-op there.) A debug-build
// Rust reference would instead PANIC on s>=128, so this filter reproduces the
// release semantics, which is what pz_factor_repairs / the dumper verdict use.
__device__ __forceinline__ void q_xor_bit(U128& q, int s){
    s &= 127;
    if(s < 64) q.lo ^= (1ULL << s);
    else       q.hi ^= (1ULL << (s-64));
}

// Bit-exact port of repair_sample (shrunken_pz_schedule.rs:509-582), margin=0.
// true => support-clean (zero repairs across all steps); false => dirty.
__device__ bool pz_factor_is_clean(const u32 f8[8]){
    if(isZero(f8)) return false;                         // value.is_zero() -> dirty

    u32 p[16]; w_setP(p);
    u32 half[16]; w_cpy(half,p); w_shr1(half);
    u32 x[16]; w_widen8(f8,x);
    u32 a[16], b[16], ca[16], cb[16];
    if(w_gt(x,half)){ w_cpy(b,p); w_sub(b,x); }          // b = (x>half)? p-x : x
    else            { w_cpy(b,x); }
    w_cpy(a,p);
    w_setZero(ca);
    w_setU32(cb,1);
    U128 q = {0,0};

    for(int step=0; step<d_pz_iters; step++){
        int wa,wb,wca,wcb,wq;
        if(w_isZero(a) && w_isOne(b) && q_isZero(q)){
            // held = [0, 1, bl(ca), bl(cb), 1]
            wa=0; wb=1; wca=w_bitlen(ca); wcb=w_bitlen(cb); wq=1;
        } else {
            wa=w_bitlen(a); wb=w_bitlen(b); wca=w_bitlen(ca); wcb=w_bitlen(cb); wq=blq(q);
            // MULTIPLY (a<b && q!=0): cb<<s2 transient, ca grows, q clears bit s2.
            if(w_lt(a,b) && !q_isZero(q)){
                int s2 = q_ctz(q);                       // lowest SET bit of q
                u32 cbs[16]; w_shl(cb,(u32)s2,cbs);
                int t=w_bitlen(cbs); if(t>wcb) wcb=t;
                q_xor_bit(q, s2);
                w_add(ca, cbs);
                t=w_bitlen(ca); if(t>wca) wca=t;
                t=blq(q);       if(t>wq)  wq=t;
            }
            // DIVISION (ca<cb): b<<s transient, a shrinks, q receives one bit.
            if(w_lt(ca,cb)){
                int s = w_bitlen(a) - w_bitlen(b);
                bool offset=false;
                if(s>=0){ u32 bs[16]; w_shl(b,(u32)s,bs); offset = w_lt(a,bs); }
                if(offset) s--;
                if(s>=0){
                    u32 bsh[16]; w_shl(b,(u32)s,bsh);
                    int t=w_bitlen(bsh); if(t>wb) wb=t;
                    if(w_ge(a,bsh)){
                        w_sub(a,bsh);
                        q_xor_bit(q, s);
                        t=blq(q); if(t>wq) wq=t;
                    }
                    t=w_bitlen(a); if(t>wa) wa=t;
                }
            }
            // SWAP (after capturing live vals): q==0 && a!=0 -> swap(a,b),swap(ca,cb).
            if(q_isZero(q) && !w_isZero(a)){
                u32 tmp[16];
                w_cpy(tmp,a); w_cpy(a,b); w_cpy(b,tmp);
                w_cpy(tmp,ca); w_cpy(ca,cb); w_cpy(cb,tmp);
            }
        }
        // SCHEDULE CHECK (margin=0): need = min(max(val,1), RAW[step]); miss iff need > EFF[step].
        int v, need;
        v=wa;  if(v<1)v=1; need = (v < (int)RAW_A[step])  ? v : (int)RAW_A[step];  if(need > (int)PZ_A[step])  return false;
        v=wb;  if(v<1)v=1; need = (v < (int)RAW_B[step])  ? v : (int)RAW_B[step];  if(need > (int)PZ_B[step])  return false;
        v=wca; if(v<1)v=1; need = (v < (int)RAW_CA[step]) ? v : (int)RAW_CA[step]; if(need > (int)PZ_CA[step]) return false;
        v=wcb; if(v<1)v=1; need = (v < (int)RAW_CB[step]) ? v : (int)RAW_CB[step]; if(need > (int)PZ_CB[step]) return false;
        v=wq;  if(v<1)v=1; need = (v < (int)RAW_Q[step])  ? v : (int)RAW_Q[step];  if(need > (int)PZ_Q[step])  return false;
    }
    return true;
}

// ───────────────────────── per-nonce filter (mirrors nonce_is_clean; only factor checks swapped) ─────────────────────────
#define CHUNK 256
#define NUM_TESTS 9024

__device__ int   d_T;
// ── trace / debug controls (set from host via GPU_PZ_TRACE / dbgshot mode) ──
//   d_pz_trace != 0  -> filter_kernel records, for each nonce it REJECTS, the
//   GLOBAL shot index (0-based draw, matching the CPU `draw` loop) of the first
//   dirty factor and which factor (0=dx, 1=c) into d_trace_shot/d_trace_factor,
//   keyed by nonce in d_trace_nonce (last writer wins; for a targeted band of a
//   few nonces this pinpoints the failing shot). Host prints them to stderr.
__device__ __constant__ int d_pz_trace = 0;
__device__ u64*  d_trace_nonce;   // [T]  (per-thread last-rejected nonce, or ~0)
__device__ int*  d_trace_shot;    // [T]  (global shot index of first dirty factor)
__device__ int*  d_trace_factor;  // [T]  (0=dx, 1=c)
__device__ u32*  d_tx;   // [T*CHUNK*8]
__device__ u32*  d_ty;   // [T*CHUNK*8]
__device__ u32*  d_ox;   // [T*CHUNK*8]
__device__ u32*  d_oy;   // [T*CHUNK*8]
__device__ u32*  d_zs;   // [T*2*CHUNK*8]
__device__ u32*  d_scr;  // [T*2*CHUNK*8]
__device__ u32*  d_dens; // [T*CHUNK*8]
__device__ int*  d_keep; // [T*CHUNK]

__device__ void batch_invert(u32* vals, u32* scratch, int n, int stride){
    if(n == 0) return;
    u32 acc[8]; setOne(acc);
    for(int i=0;i<n;i++){
        cpy(&scratch[i*stride], acc);
        u32 t[8]; mulmod(acc, &vals[i*stride], t); cpy(acc, t);
    }
    u32 inv[8]; invmod(acc, inv);
    for(int i=n-1;i>=0;i--){
        u32 vi[8]; cpy(vi, &vals[i*stride]);
        u32 t[8]; mulmod(inv, &scratch[i*stride], t); cpy(&vals[i*stride], t);
        u32 t2[8]; mulmod(inv, vi, t2); cpy(inv, t2);
    }
}

__device__ bool nonce_is_clean(u64 nonce, int tid){
    const int T = d_T;
    u32* TX  = &d_tx [(long)tid*CHUNK*8];
    u32* TY  = &d_ty [(long)tid*CHUNK*8];
    u32* OX  = &d_ox [(long)tid*CHUNK*8];
    u32* OY  = &d_oy [(long)tid*CHUNK*8];
    u32* ZS  = &d_zs [(long)tid*2*CHUNK*8];
    u32* SCR = &d_scr[(long)tid*2*CHUNK*8];
    u32* DENS= &d_dens[(long)tid*CHUNK*8];
    int* KEEP= &d_keep[(long)tid*CHUNK];

    Squeezer sq; squeeze_init(sq, nonce);

    // Global shot (draw) index base for the current chunk. Shot s in this chunk
    // is global draw `shot_base + s`, matching the CPU `for draw in 0..9024`.
    int shot_base = 0;
    int remaining = NUM_TESTS;
    while(remaining > 0){
        int m = remaining < CHUNK ? remaining : CHUNK;
        remaining -= m;

        for(int s=0;s<m;s++){
            uint8_t rb[64]; squeeze_bytes(sq, rb, 64);
            u32 k1[8],k2[8];
            for(int i=0;i<8;i++) k1[i]=rb[4*i]|(rb[4*i+1]<<8)|(rb[4*i+2]<<16)|((u32)rb[4*i+3]<<24);
            for(int i=0;i<8;i++) k2[i]=rb[32+4*i]|(rb[32+4*i+1]<<8)|(rb[32+4*i+2]<<16)|((u32)rb[32+4*i+3]<<24);
            Jac tj,oj; comb_mul_jac(k1,tj); comb_mul_jac(k2,oj);
            cpy(&TX[s*8], tj.X); cpy(&TY[s*8], tj.Y); cpy(&ZS[(2*s)*8],   tj.Z);
            cpy(&OX[s*8], oj.X); cpy(&OY[s*8], oj.Y); cpy(&ZS[(2*s+1)*8], oj.Z);
        }
        for(int s=0;s<2*m;s++){ if(isZero(&ZS[s*8])) setOne(&ZS[s*8]); }
        batch_invert(ZS, SCR, 2*m, 8);

        for(int s=0;s<m;s++){
            {
                u32* X=&TX[s*8]; u32* Y=&TY[s*8]; u32* zi=&ZS[(2*s)*8];
                u32 zi2[8], zi3[8], ax[8], ay[8];
                sqrmod(zi, zi2); mulmod(zi2, zi, zi3);
                mulmod(X, zi2, ax); mulmod(Y, zi3, ay);
                cpy(X, ax); cpy(Y, ay);
            }
            {
                u32* X=&OX[s*8]; u32* Y=&OY[s*8]; u32* zi=&ZS[(2*s+1)*8];
                u32 zi2[8], zi3[8], ax[8], ay[8];
                sqrmod(zi, zi2); mulmod(zi2, zi, zi3);
                mulmod(X, zi2, ax); mulmod(Y, zi3, ay);
                cpy(X, ax); cpy(Y, ay);
            }
        }

        // ── first factor dx = tx - ox; build denominators for kept shots ──
        int nkeep = 0;
        for(int s=0;s<m;s++){
            u32* tx=&TX[s*8]; u32* ty=&TY[s*8];
            u32* ox=&OX[s*8]; u32* oy=&OY[s*8];
            if(eq(tx,ox)) continue;                       // tx==ox
            if(isZero(tx)&&isZero(ty)) continue;          // t == inf
            if(isZero(ox)&&isZero(oy)) continue;          // o == inf
            u32 dx[8]; cpy(dx,tx); submod(dx,ox);          // dx = tx - ox (mod P)
            if(!pz_factor_is_clean(dx)){                   // PZ support check on dx
                if(d_pz_trace){ d_trace_nonce[tid]=nonce; d_trace_shot[tid]=shot_base+s; d_trace_factor[tid]=0; }
                return false;
            }
            u32* den=&DENS[nkeep*8]; cpy(den,ox); submod(den,tx);   // lambda denom = ox - tx
            KEEP[nkeep] = s;
            nkeep++;
        }
        batch_invert(DENS, SCR, nkeep, 8);
        // ── second factor c for each kept (dx-clean) shot ──
        for(int di=0; di<nkeep; di++){
            int s = KEEP[di];
            u32* tx=&TX[s*8]; u32* ty=&TY[s*8];
            u32* ox=&OX[s*8]; u32* oy=&OY[s*8];
            u32* den_inv=&DENS[di*8];
            u32 num[8]; cpy(num,oy); submod(num,ty);       // oy - ty
            u32 lambda[8]; mulmod(num, den_inv, lambda);
            u32 ex[8]; sqrmod(lambda, ex); submod(ex,tx); submod(ex,ox); // ex = lambda^2 - tx - ox
            u32 c[8]; cpy(c,ox); submod(c,ex);             // c = ox - ex
            if(!pz_factor_is_clean(c)){                    // PZ support check on c
                if(d_pz_trace){ d_trace_nonce[tid]=nonce; d_trace_shot[tid]=shot_base+s; d_trace_factor[tid]=1; }
                return false;
            }
        }
        shot_base += m;
    }
    return true;
}

#ifdef LB_TPB
__global__ void __launch_bounds__(LB_TPB, LB_MINB)
#else
__global__ void
#endif
filter_kernel(u64 start, u64 count, u32* out_cnt, u64* out_list, int max_out){
    int tid = blockIdx.x*blockDim.x + threadIdx.x;
    if(tid >= d_T) return;
    for(u64 i=tid; i<count; i += d_T){
        u64 nonce = start + i;
        if(nonce_is_clean(nonce, tid)){
            u32 pos=atomicAdd(out_cnt,1u);
            if(pos<(u32)max_out) out_list[pos]=nonce;
        }
    }
}

// probe kernel: verify the first (k1,k2) for the probe nonce matches the CPU dump.
__global__ void probe_kernel(u64 nonce, u32* out){
    Squeezer sq; squeeze_init(sq, nonce);
    uint8_t rb[64]; squeeze_bytes(sq, rb, 64);
    for(int i=0;i<8;i++) out[i]=rb[4*i]|(rb[4*i+1]<<8)|(rb[4*i+2]<<16)|((u32)rb[4*i+3]<<24);
    for(int i=0;i<8;i++) out[8+i]=rb[32+4*i]|(rb[32+4*i+1]<<8)|(rb[32+4*i+2]<<16)|((u32)rb[32+4*i+3]<<24);
}

// dbgshot kernel: recompute ONE shot for ONE nonce and dump every intermediate
// the per-nonce loop uses, so it can be diffed against a CPU print on the pod.
// Recomputes EXACTLY as nonce_is_clean does (same affine conversion, same skip
// tests, same r=t+o generic-add c formula) but for a single shot index, using a
// direct invmod instead of the batch inversion (numerically identical: batch
// inversion is just a Montgomery-trick fan-out of the same per-element inverse).
//
// out layout (u32, all LE 8-limb unless noted):
//   [0]   status: 0=ok-checked, 1=skip:tx==ox, 2=skip:t-inf, 3=skip:o-inf
//   [1]   dx_clean (0/1, only meaningful if status==0)
//   [2]   c_clean  (0/1, only meaningful if status==0)
//   [3]   reserved
//   [4..12)   k1     [12..20)  k2
//   [20..28)  t.x    [28..36)  t.y
//   [36..44)  o.x    [44..52)  o.y
//   [52..60)  r.x    [60..68)  r.y
//   [68..76)  dx     [76..84)  c
__global__ void dbgshot_kernel(u64 nonce, int target_shot, u32* out){
    for(int i=0;i<84;i++) out[i]=0;
    Squeezer sq; squeeze_init(sq, nonce);
    uint8_t rb[64];
    u32 k1[8],k2[8];
    // advance the XOF to the target shot (64 bytes per shot), exactly as the
    // CHUNK loop consumes them in order.
    for(int s=0;s<=target_shot;s++){
        squeeze_bytes(sq, rb, 64);
        for(int i=0;i<8;i++) k1[i]=rb[4*i]|(rb[4*i+1]<<8)|(rb[4*i+2]<<16)|((u32)rb[4*i+3]<<24);
        for(int i=0;i<8;i++) k2[i]=rb[32+4*i]|(rb[32+4*i+1]<<8)|(rb[32+4*i+2]<<16)|((u32)rb[32+4*i+3]<<24);
    }
    Jac tj,oj; comb_mul_jac(k1,tj); comb_mul_jac(k2,oj);
    // affine conversion (mirror lines 461-479: patch Z==0 -> 1, then standard).
    u32 tx[8],ty[8],ox[8],oy[8];
    {
        u32 zi[8]; cpy(zi,tj.Z); if(isZero(zi)) setOne(zi);
        u32 zinv[8]; invmod(zi,zinv);
        u32 zi2[8],zi3[8]; sqrmod(zinv,zi2); mulmod(zi2,zinv,zi3);
        mulmod(tj.X,zi2,tx); mulmod(tj.Y,zi3,ty);
    }
    {
        u32 zi[8]; cpy(zi,oj.Z); if(isZero(zi)) setOne(zi);
        u32 zinv[8]; invmod(zi,zinv);
        u32 zi2[8],zi3[8]; sqrmod(zinv,zi2); mulmod(zi2,zinv,zi3);
        mulmod(oj.X,zi2,ox); mulmod(oj.Y,zi3,oy);
    }
    for(int i=0;i<8;i++){ out[4+i]=k1[i]; out[12+i]=k2[i]; out[20+i]=tx[i]; out[28+i]=ty[i]; out[36+i]=ox[i]; out[44+i]=oy[i]; }
    // skip tests (mirror lines 486-488).
    if(eq(tx,ox)){ out[0]=1; return; }
    if(isZero(tx)&&isZero(ty)){ out[0]=2; return; }
    if(isZero(ox)&&isZero(oy)){ out[0]=3; return; }
    out[0]=0;
    // dx = tx - ox
    u32 dx[8]; cpy(dx,tx); submod(dx,ox);
    // r = t + o (generic add; den = ox - tx, num = oy - ty).
    u32 den[8]; cpy(den,ox); submod(den,tx);
    u32 den_inv[8]; invmod(den,den_inv);
    u32 num[8]; cpy(num,oy); submod(num,ty);
    u32 lambda[8]; mulmod(num,den_inv,lambda);
    u32 rx[8]; sqrmod(lambda,rx); submod(rx,tx); submod(rx,ox);    // r.x = lambda^2 - tx - ox
    u32 ry[8]; cpy(ry,tx); submod(ry,rx); mulmod(lambda,ry,ry); submod(ry,ty); // r.y = lambda*(tx-rx) - ty
    u32 c[8]; cpy(c,ox); submod(c,rx);                            // c = ox - r.x
    for(int i=0;i<8;i++){ out[52+i]=rx[i]; out[60+i]=ry[i]; out[68+i]=dx[i]; out[76+i]=c[i]; }
    out[1] = pz_factor_is_clean(dx) ? 1u : 0u;
    out[2] = pz_factor_is_clean(c)  ? 1u : 0u;
}

// pzcheck kernel: run pz_factor_is_clean on a batch of host-supplied factors.
// d_pzf = N*8 u32 (factors LE limbs); writes d_pzv[i] = pz_factor_is_clean(factor[i]).
__global__ void pzcheck_kernel(const u32* facs, uint8_t* verd, int n){
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if(idx >= n) return;
    u32 f[8]; for(int i=0;i<8;i++) f[i]=facs[idx*8+i];
    verd[idx] = pz_factor_is_clean(f) ? 1u : 0u;
}

// ───────────────────────── host ─────────────────────────
static u64 rd64(FILE*f){ u64 v; if(fread(&v,8,1,f)!=1){fprintf(stderr,"rd64 fail\n");exit(1);} return v; }
static u32 rd32(FILE*f){ u32 v; if(fread(&v,4,1,f)!=1){fprintf(stderr,"rd32 fail\n");exit(1);} return v; }

// Load the PZ schedule from GPU_PZ_SCHED into the __constant__ EFF/RAW arrays + d_pz_iters.
// File: [magic 0x505a5343][NSTEPS][EFF_A..EFF_Q (5xu16[NSTEPS])][RAW_A..RAW_Q (5xu16[NSTEPS])].
static void load_pz_schedule(){
    const char* sp = getenv("GPU_PZ_SCHED");
    if(!sp || !*sp){ fprintf(stderr,"GPU_PZ_SCHED unset (required for PZ filter)\n"); exit(1); }
    FILE* sf=fopen(sp,"rb"); if(!sf){ fprintf(stderr,"cannot open GPU_PZ_SCHED %s\n",sp); exit(1); }
    u32 smagic=rd32(sf);
    if(smagic!=0x505a5343u){ fprintf(stderr,"bad GPU_PZ_SCHED magic %08x (want 505a5343 PZSC)\n",smagic); exit(1); }
    u32 iters=rd32(sf);
    if(iters<1 || iters>(u32)MAX_PZ_ITERS){ fprintf(stderr,"GPU_PZ_SCHED NSTEPS=%u out of range [1,%d]\n",iters,MAX_PZ_ITERS); exit(1); }
    static u16 eff[5][MAX_PZ_ITERS], raw[5][MAX_PZ_ITERS];
    for(int r=0;r<5;r++){ if(fread(eff[r],2,iters,sf)!=iters){ fprintf(stderr,"GPU_PZ_SCHED EFF[%d] read fail\n",r); exit(1);} }
    for(int r=0;r<5;r++){ if(fread(raw[r],2,iters,sf)!=iters){ fprintf(stderr,"GPU_PZ_SCHED RAW[%d] read fail\n",r); exit(1);} }
    fclose(sf);
    // zero the unused tail (iters..MAX) for tidiness.
    for(int r=0;r<5;r++) for(u32 i=iters;i<(u32)MAX_PZ_ITERS;i++){ eff[r][i]=0; raw[r][i]=0; }
    cudaMemcpyToSymbol(PZ_A,  eff[0], sizeof(u16)*MAX_PZ_ITERS);
    cudaMemcpyToSymbol(PZ_B,  eff[1], sizeof(u16)*MAX_PZ_ITERS);
    cudaMemcpyToSymbol(PZ_CA, eff[2], sizeof(u16)*MAX_PZ_ITERS);
    cudaMemcpyToSymbol(PZ_CB, eff[3], sizeof(u16)*MAX_PZ_ITERS);
    cudaMemcpyToSymbol(PZ_Q,  eff[4], sizeof(u16)*MAX_PZ_ITERS);
    cudaMemcpyToSymbol(RAW_A,  raw[0], sizeof(u16)*MAX_PZ_ITERS);
    cudaMemcpyToSymbol(RAW_B,  raw[1], sizeof(u16)*MAX_PZ_ITERS);
    cudaMemcpyToSymbol(RAW_CA, raw[2], sizeof(u16)*MAX_PZ_ITERS);
    cudaMemcpyToSymbol(RAW_CB, raw[3], sizeof(u16)*MAX_PZ_ITERS);
    cudaMemcpyToSymbol(RAW_Q,  raw[4], sizeof(u16)*MAX_PZ_ITERS);
    int it=(int)iters; cudaMemcpyToSymbol(d_pz_iters,&it,sizeof(int));
    fprintf(stderr,"pz_sched: loaded %s NSTEPS=%u EFF_A[0]=%u EFF_Q[348]=%u RAW_A[0]=%u\n",
        sp, iters, eff[0][0], (iters>348?eff[4][348]:0), raw[0][0]);
}

// pzcheck mode: run the device pz_factor_is_clean on every factor in the dumped
// factor file and report agreement vs the CPU verdict byte (parity gate layer 1).
// Factor file: [magic 0x505a4654 "PZFT"][u32 N][N x {32-byte U256 LE factor, u8 verdict}].
static int run_pzcheck(const char* path){
    FILE* f=fopen(path,"rb"); if(!f){ fprintf(stderr,"cannot open factor file %s\n",path); return 2; }
    u32 magic=rd32(f); if(magic!=0x505a4654u){ fprintf(stderr,"bad factor magic %08x (want 505a4654 PZFT)\n",magic); return 2; }
    u32 n=rd32(f);
    std::vector<u32> facs((size_t)n*8);
    std::vector<uint8_t> cpu_verd(n);
    for(u32 i=0;i<n;i++){
        uint8_t b[32];
        if(fread(b,1,32,f)!=32){ fprintf(stderr,"factor[%u] read fail\n",i); return 2; }
        for(int j=0;j<8;j++)
            facs[(size_t)i*8+j] = b[4*j] | (b[4*j+1]<<8) | (b[4*j+2]<<16) | ((u32)b[4*j+3]<<24);
        if(fread(&cpu_verd[i],1,1,f)!=1){ fprintf(stderr,"verdict[%u] read fail\n",i); return 2; }
    }
    fclose(f);

    u32* d_facs; uint8_t* d_verd;
    CK(cudaMalloc(&d_facs, facs.size()*4));
    CK(cudaMalloc(&d_verd, n));
    CK(cudaMemcpy(d_facs, facs.data(), facs.size()*4, cudaMemcpyHostToDevice));
    int tpb=128, blocks=(n+tpb-1)/tpb;
    pzcheck_kernel<<<blocks,tpb>>>(d_facs, d_verd, (int)n);
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> gpu_verd(n);
    CK(cudaMemcpy(gpu_verd.data(), d_verd, n, cudaMemcpyDeviceToHost));

    u32 agree=0, mismatch=0, cpu_clean=0, gpu_clean=0;
    u32 first_mismatch=0xffffffffu;
    for(u32 i=0;i<n;i++){
        if(cpu_verd[i]) cpu_clean++;
        if(gpu_verd[i]) gpu_clean++;
        if((cpu_verd[i]!=0)==(gpu_verd[i]!=0)) agree++;
        else { mismatch++; if(first_mismatch==0xffffffffu) first_mismatch=i; }
    }
    fprintf(stderr,"pzcheck: N=%u agree=%u mismatch=%u (%.4f%%) cpu_clean=%u gpu_clean=%u%s",
        n, agree, mismatch, 100.0*agree/n, cpu_clean, gpu_clean,
        mismatch? "" : "  -> PARITY GATE LAYER 1 PASS (100%)\n");
    if(mismatch){
        fprintf(stderr,"  FIRST MISMATCH idx=%u cpu=%u gpu=%u\n", first_mismatch, cpu_verd[first_mismatch], gpu_verd[first_mismatch]);
        return 1;
    }
    return 0;
}

int main(int argc, char** argv){
    // pzcheck mode: ./gpu_filter_pz pzcheck <factorfile>
    if(argc>=3 && strcmp(argv[1],"pzcheck")==0){
        load_pz_schedule();
        return run_pzcheck(argv[2]);
    }

    // dbgshot mode: ./gpu_filter_pz dbgshot <nonce> <shot>
    //   recompute one shot, dump k1/k2/t/o/r/dx/c for CPU diffing. Needs state+sched.
    bool do_dbgshot = (argc>=4 && strcmp(argv[1],"dbgshot")==0);
    u64 dbg_nonce = do_dbgshot ? strtoull(argv[2],0,10) : 0;
    int dbg_shot  = do_dbgshot ? atoi(argv[3]) : 0;

    if(argc < 3){
        fprintf(stderr,"usage: %s <start> <count> [T] [probe]\n   or: %s pzcheck <factorfile>\n   or: %s dbgshot <nonce> <shot>\n", argv[0], argv[0], argv[0]);
        return 2;
    }
    u64 start = do_dbgshot ? 0 : strtoull(argv[1],0,10);
    u64 count = do_dbgshot ? 0 : strtoull(argv[2],0,10);
    int T = (!do_dbgshot && argc>3)? atoi(argv[3]) : (getenv("GPU_T")?atoi(getenv("GPU_T")):4096);
    bool do_probe = (!do_dbgshot && argc>4 && strcmp(argv[4],"probe")==0);
    // GPU_PZ_TRACE=1 -> filter_kernel records first-dirty (shot,factor) per rejected nonce.
    int pz_trace = getenv("GPU_PZ_TRACE")? atoi(getenv("GPU_PZ_TRACE")) : 0;

    const char* state_path = getenv("GPU_STATE"); if(!state_path){ fprintf(stderr,"GPU_STATE unset\n"); return 1; }

    // ── load state (seed + comb; ai=0 for the trailmix route) ──
    FILE* f=fopen(state_path,"rb"); if(!f){ fprintf(stderr,"cannot open %s\n",state_path); return 1; }
    u32 magic=rd32(f); if(magic!=0x47505531){ fprintf(stderr,"bad state magic %08x\n",magic); return 1; }
    u64 n_ops_state=rd64(f); u64 tx0=rd64(f), tx1=rd64(f);
    u32 base_pt=rd32(f);
    u64 base_st[25]; for(int i=0;i<25;i++) base_st[i]=rd64(f);
    /*odd_u*/rd32(f); /*k2*/rd32(f); /*k2f0*/rd32(f); u32 ai=rd32(f); /*cbits*/rd32(f);
    for(u32 i=0;i<ai;i++) rd32(f); // aw  (dialog model — absent for trailmix, ai=0)
    for(u32 i=0;i<ai;i++) rd32(f); // cb
    for(u32 i=0;i<ai;i++) rd32(f); // bw
    static u32 comb[32*256*16];
    if(fread(comb, 4, 32*256*16, f)!=(size_t)(32*256*16)){ fprintf(stderr,"comb read fail\n"); return 1; }
    u64 probe=rd64(f); u32 pk1[8],pk2[8];
    if(fread(pk1,4,8,f)!=8 || fread(pk2,4,8,f)!=8){ fprintf(stderr,"probe read fail\n"); return 1; }
    fclose(f);
    fprintf(stderr,"state: n_ops=%llu tx0=%llu tx1=%llu base_pt=%u ai=%u\n",
        (unsigned long long)n_ops_state,(unsigned long long)tx0,(unsigned long long)tx1,base_pt,ai);

    // ── upload constants ──
    u32 Phost[8]={0xFFFFFC2F,0xFFFFFFFE,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF,0xFFFFFFFF};
    cudaMemcpyToSymbol(P,Phost,32);
    cudaMemcpyToSymbol(d_base_st,base_st,200); cudaMemcpyToSymbol(d_base_pt,&base_pt,4);
    u64 utx0=tx0,utx1=tx1; cudaMemcpyToSymbol(d_tx0,&utx0,8); cudaMemcpyToSymbol(d_tx1,&utx1,8);
    u32* dcomb; CK(cudaMalloc(&dcomb, sizeof(comb))); CK(cudaMemcpy(dcomb,comb,sizeof(comb),cudaMemcpyHostToDevice));
    cudaMemcpyToSymbol(d_comb,&dcomb,sizeof(dcomb));

    // ── PZ schedule load (required) ──
    load_pz_schedule();

    if(do_dbgshot){
        u32* dout; CK(cudaMalloc(&dout,84*4));
        dbgshot_kernel<<<1,1>>>(dbg_nonce, dbg_shot, dout);
        cudaError_t e=cudaDeviceSynchronize(); if(e){fprintf(stderr,"dbgshot kernel err %s\n",cudaGetErrorString(e));return 1;}
        u32 h[84]; CK(cudaMemcpy(h,dout,84*4,cudaMemcpyDeviceToHost));
        const char* status = h[0]==0?"checked": h[0]==1?"skip:tx==ox": h[0]==2?"skip:t-inf": h[0]==3?"skip:o-inf":"?";
        auto ph=[&](const char* lbl,int off){
            fprintf(stderr,"  %s=0x",lbl);
            for(int i=7;i>=0;i--) fprintf(stderr,"%08x",h[off+i]);
            fprintf(stderr,"\n");
        };
        fprintf(stderr,"dbgshot nonce=%llu shot=%d status=%s\n",(unsigned long long)dbg_nonce, dbg_shot, status);
        ph("k1",4); ph("k2",12);
        ph("t.x",20); ph("t.y",28); ph("o.x",36); ph("o.y",44);
        if(h[0]==0){
            ph("r.x",52); ph("r.y",60); ph("dx",68); ph("c",76);
            fprintf(stderr,"  dx_clean=%u c_clean=%u\n", h[1], h[2]);
        } else {
            fprintf(stderr,"  (shot SKIPPED by CPU/GPU; dx/c/r not computed)\n");
        }
        return 0;
    }

    if(do_probe){
        u32* dout; CK(cudaMalloc(&dout,16*4));
        probe_kernel<<<1,1>>>(probe,dout);
        CK(cudaDeviceSynchronize());
        u32 h[16]; CK(cudaMemcpy(h,dout,16*4,cudaMemcpyDeviceToHost));
        bool ok1=true,ok2=true; for(int i=0;i<8;i++){ if(h[i]!=pk1[i])ok1=false; if(h[8+i]!=pk2[i])ok2=false; }
        fprintf(stderr,"probe nonce=%llu k1:%s k2:%s\n",(unsigned long long)probe, ok1?"OK":"MISMATCH", ok2?"OK":"MISMATCH");
        return (ok1&&ok2)?0:1;
    }

    // ── per-thread scratch alloc ──
    double sc = (double)T*CHUNK*8.0*4.0;
    double tot = sc*4.0 + sc*2.0*2.0 + sc + (double)T*CHUNK*4.0;
    fprintf(stderr,"scratch ~ %.2f GB for T=%d\n", tot/1e9, T);
    size_t freeb=0,totb=0; cudaMemGetInfo(&freeb,&totb);
    fprintf(stderr,"device free %.2f GB / total %.2f GB\n", freeb/1e9, totb/1e9);

    u32 *p_tx,*p_ty,*p_ox,*p_oy,*p_zs,*p_scr,*p_dens; int* p_keep;
    CK(cudaMalloc(&p_tx,(long)T*CHUNK*8*4));
    CK(cudaMalloc(&p_ty,(long)T*CHUNK*8*4));
    CK(cudaMalloc(&p_ox,(long)T*CHUNK*8*4));
    CK(cudaMalloc(&p_oy,(long)T*CHUNK*8*4));
    CK(cudaMalloc(&p_zs,(long)T*2*CHUNK*8*4));
    CK(cudaMalloc(&p_scr,(long)T*2*CHUNK*8*4));
    CK(cudaMalloc(&p_dens,(long)T*CHUNK*8*4));
    CK(cudaMalloc(&p_keep,(long)T*CHUNK*4));
    cudaMemcpyToSymbol(d_tx,&p_tx,sizeof(void*));
    cudaMemcpyToSymbol(d_ty,&p_ty,sizeof(void*));
    cudaMemcpyToSymbol(d_ox,&p_ox,sizeof(void*));
    cudaMemcpyToSymbol(d_oy,&p_oy,sizeof(void*));
    cudaMemcpyToSymbol(d_zs,&p_zs,sizeof(void*));
    cudaMemcpyToSymbol(d_scr,&p_scr,sizeof(void*));
    cudaMemcpyToSymbol(d_dens,&p_dens,sizeof(void*));
    cudaMemcpyToSymbol(d_keep,&p_keep,sizeof(void*));
    cudaMemcpyToSymbol(d_T,&T,4);

    // ── trace buffers (GPU_PZ_TRACE): per-thread last-rejected nonce + first-dirty (shot,factor) ──
    u64* p_tn=nullptr; int* p_ts=nullptr; int* p_tf=nullptr;
    cudaMemcpyToSymbol(d_pz_trace,&pz_trace,sizeof(int));
    if(pz_trace){
        CK(cudaMalloc(&p_tn,(long)T*8)); CK(cudaMalloc(&p_ts,(long)T*4)); CK(cudaMalloc(&p_tf,(long)T*4));
        cudaMemcpyToSymbol(d_trace_nonce,&p_tn,sizeof(void*));
        cudaMemcpyToSymbol(d_trace_shot,&p_ts,sizeof(void*));
        cudaMemcpyToSymbol(d_trace_factor,&p_tf,sizeof(void*));
        fprintf(stderr,"GPU_PZ_TRACE on: will report nonce=N dirty shot=S factor=dx|c for rejected nonces (last-writer-per-thread; use a small band/T to pinpoint).\n");
    }

    // ── search (WAVE LOOP: process `count` in waves of T, print+fflush per wave so a
    //   CPU validator can consume CLEAN survivors LIVE; the filter is fast so waves are short) ──
    u32* dcnt; CK(cudaMalloc(&dcnt,4));
    const int MAXOUT=1<<20; u64* dlist; CK(cudaMalloc(&dlist,(long)MAXOUT*8));
    int threads = getenv("GPU_TPB")?atoi(getenv("GPU_TPB")):64;
    if(threads<1) threads=64;
    int blocks=(T+threads-1)/threads;
    unsigned long long done=0, tot_clean=0;
    for(u64 ws=start; ws<start+count; ws+=(u64)T){
        u64 wc = (start+count-ws) < (u64)T ? (start+count-ws) : (u64)T;
        CK(cudaMemset(dcnt,0,4));
        if(pz_trace){ CK(cudaMemset(p_tn,0xff,(long)T*8)); CK(cudaMemset(p_ts,0xff,(long)T*4)); CK(cudaMemset(p_tf,0xff,(long)T*4)); }
        cudaEvent_t t0,t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
        cudaEventRecord(t0);
        filter_kernel<<<blocks,threads>>>(ws,wc,dcnt,dlist,MAXOUT);
        cudaError_t e=cudaDeviceSynchronize(); if(e){fprintf(stderr,"kernel err %s\n",cudaGetErrorString(e));return 1;}
        cudaEventRecord(t1); cudaEventSynchronize(t1); float ms=0; cudaEventElapsedTime(&ms,t0,t1);
        u32 cnt; CK(cudaMemcpy(&cnt,dcnt,4,cudaMemcpyDeviceToHost));
        std::vector<u64> list(cnt<MAXOUT?cnt:MAXOUT);
        if(!list.empty()) CK(cudaMemcpy(list.data(),dlist,list.size()*8,cudaMemcpyDeviceToHost));
        std::sort(list.begin(),list.end());
        for(size_t i=0;i<list.size();i++) printf("CLEAN nonce=%llu\n",(unsigned long long)list[i]);
        fflush(stdout);
        if(pz_trace){
            std::vector<u64> tn(T); std::vector<int> ts(T), tf(T);
            CK(cudaMemcpy(tn.data(),p_tn,(long)T*8,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ts.data(),p_ts,(long)T*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(tf.data(),p_tf,(long)T*4,cudaMemcpyDeviceToHost));
            for(int t=0;t<T;t++){
                if(tn[t]==~0ull) continue;
                fprintf(stderr,"nonce=%llu dirty shot=%d factor=%s\n",
                    (unsigned long long)tn[t], ts[t], tf[t]==0?"dx":(tf[t]==1?"c":"?"));
            }
        }
        done+=wc; tot_clean+=cnt;
        fprintf(stderr,"scanned %llu in %.3fs (%.1f nonce/s); clean=%u; done=%llu total_clean=%llu T=%d\n",
            (unsigned long long)wc, ms/1000.0, wc/(ms/1000.0), cnt, done, tot_clean, T);
        cudaEventDestroy(t0); cudaEventDestroy(t1);
    }
    return 0;
}
