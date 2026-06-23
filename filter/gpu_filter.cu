// gpu_filter.cu — GPU port of the trailmix classical GCD pre-filter (ecdsa.fail).
//
// Bit-exact parity to the CPU reference `ecdsafail/src/bin/island_search.rs`
// (nonce_is_clean) + `dialog_gcd_classical_filter::tlm_check_gcd_factor`
// (trailmix-exact jump=2, ITERS=258, SCHED_J2/GAP_J2 schedule).
//
// Per nonce (ONE thread, scalar EC + GCD; NOT the 64-shot bit-packed sim):
//   - derive each of 9024 shots' (k1,k2) from the SHAKE256 XOF (seed prefix in the
//     state file + 96-op tail per nonce; reuses the KECCAK-verified seed derivation
//     from gpu_full_hunt.cu),
//   - t = k1*G, o = k2*G via the width-8 comb; affine via batch inversion across a
//     CHUNK of 256 (1 field inversion / chunk for the Z's, matching the CPU),
//   - degenerate skip: tx==ox, t==inf, o==inf (bytes still consumed),
//   - for dx-clean shots, c = ox - rx where rx = lambda^2 - tx - ox,
//     lambda = (oy-ty)*inv(ox-tx)  (second inversion batched per chunk),
//   - run tlm GCD replay on dx, then on c; early-bail on the first hard shot.
// A nonce is CLEAN iff all 9024 shots pass.
//
// State file (q1159 route): /mnt/r/Coding/shor2/tools/q1159_state.bin
//   magic 0x47505531, n_ops u64, tx0 u64, tx1 u64, base_pt u32, 25x base_st u64,
//   odd_u u32, k2 u32, k2f0 u32, active_iters(ai) u32, compare_bits u32,
//   ai x aw u32, ai x cb u32, ai x bw u32  (dialog arrays — UNUSED by trailmix),
//   comb 32*256*16 u32 (each point = U256 x LE + U256 y LE),
//   probe u64, k1 U256, k2 U256.
//
// Build (WSL):
//   export PATH=$PATH:/usr/local/cuda/bin
//   nvcc -O3 -arch=sm_89 -diag-suppress 1650 gpu_filter.cu -o gpu_filter
// Run:
//   GPU_STATE=/mnt/r/Coding/shor2/tools/q1159_state.bin ./gpu_filter <start> <count> [T]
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

// ───────────────────────── field arithmetic + EC (from gpu_full_hunt.cu) ─────────────────────────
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
// One secp256k1 fold pass: w(512b) -> w (low 256 = w[0..7] + high*0x1000003D1, high cleared).
// high*0x1000003D1 = high*977 (into limbs 0..8) + high<<32 (into limbs 1..9).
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
// Fixed TWO folds: provably the max needed for any product of two reduced operands
// (verified bit-identical to the original variable-iteration reduce over ~65M random+edge
// mulmods). Two unconditional folds drop the per-iteration high-half zero scan / branch, so
// the dependency chain is shorter. A second fold on an already-reduced value (high half 0) is
// the identity, so doing it unconditionally is safe and bit-exact.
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
// invmod operates on NORMAL-form integers (a^(p-2) mod p via square-and-multiply with
// the schoolbook normal-form mulmod). Used only off the hot path (1 inversion / chunk).
__device__ void invmod(const u32 a[8], u32 out[8]){
    u32 r[8]={1,0,0,0,0,0,0,0}; u32 base[8]; cpy(base,a);
    for(int i=0;i<256;i++){
        if((PM2[i>>5]>>(i&31))&1){ u32 t[8]; mulmod(r,base,t); cpy(r,t); }
        u32 t[8]; sqrmod(base,t); cpy(base,t);
    }
    cpy(out,r);
}

// NOTE on Montgomery: converting the EC field arithmetic to CIOS Montgomery REDC was
// implemented and verified BIT-EXACT (parity gate passes), but measured ~17-20% SLOWER on
// sm_89 for this prime. secp256k1's pseudo-Mersenne form (p = 2^256 - 2^32 - 977) makes the
// special reduction in reduce512() cheap (fold by the tiny 0x3D1, ~80 mul32 ops/modmul),
// whereas generic CIOS needs ~128 mul32 ops/modmul (2N^2+N). The kernel is also register-
// bound (244 regs), so Montgomery's extra live state hurts occupancy. The faster path is the
// special-form schoolbook below; the genuine throughput wins come from occupancy levers
// (__launch_bounds__, comb table in __constant__) which keep arithmetic byte-identical.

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

// ───────────────────────── Keccak / SHAKE256 (from gpu_full_hunt.cu) ─────────────────────────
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

// ───────────────────────── comb + seed globals (from gpu_full_hunt.cu) ─────────────────────────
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

// Squeezer: continues squeezing input bytes (k1,k2) on demand.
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

// ───────────────────────── trailmix GCD schedule (SCHED_J2 / GAP_J2, ITERS) ─────────────────────────
// ROUTE-AGNOSTIC: the active schedule (ITERS, SCHED_J2[0..ITERS], GAP_J2[0..ITERS]) is the
// ONLY per-route data this filter consumes (verified against CPU tlm_check_gcd_factor /
// tlm_gcd_step in dialog_gcd_classical_filter.rs: only SCHED_J2[step], GAP_J2[step], and the
// ITERS loop count are read; strict_compare is a runtime env flag, not per-route).
//
//   - If env GPU_SCHED is set, the schedule is LOADED from that binary file at startup
//     (cudaMemcpyToSymbol into the __constant__ arrays + d_tlm_iters), so the filter runs the
//     schedule of the route it is actually hunting. File format (little-endian u32):
//       [magic 0x53434832 "SCH2"][u32 ITERS][ITERS x u32 SCHED_J2][ITERS x u32 GAP_J2]
//     produced by dump_sched.py for an arbitrary route's schedule.rs.
//   - If GPU_SCHED is UNSET, the hardcoded f6ce76d tables below are used as fallback, so
//     existing behavior is byte-for-byte unchanged.
//
// The hardcoded tables (and array storage) are sized at MAX_ITERS=258, the f6ce76d length.
// A loaded route must have ITERS <= MAX_ITERS (asserted by the host loader).
// Embedded VERBATIM from ecdsafail/src/point_add/trailmix_ludicrous/schedule.rs (f6ce76d route).
#define MAX_ITERS 258
#define TLM_ITERS 258   // f6ce76d fallback length (used only when GPU_SCHED is unset)
__device__ __constant__ int d_tlm_iters = TLM_ITERS;   // active ITERS (overwritten if GPU_SCHED set)
__device__ __constant__ int d_sub_skip_step = -1;      // optional: reject when the divstep sub bit is live at this step
__device__ __constant__ u16 SCHED_J2[MAX_ITERS] = {
    256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 255, 254, 253, 252, 251, 250, 249, 248,
    247, 246, 245, 244, 243, 242, 241, 240, 239, 238, 237, 236, 235, 234, 233, 232, 231, 230, 229,
    228, 227, 226, 225, 224, 223, 222, 221, 220, 219, 218, 217, 216, 215, 214, 213, 212, 211, 210,
    209, 208, 207, 206, 205, 204, 203, 202, 201, 200, 199, 198, 197, 196, 195, 194, 193, 192, 191,
    190, 189, 188, 187, 186, 185, 184, 183, 182, 181, 180, 179, 178, 177, 176, 175, 174, 173, 173,
    172, 170, 169, 168, 167, 166, 166, 164, 164, 163, 162, 160, 160, 159, 157, 157, 156, 155, 154,
    153, 152, 151, 149, 148, 147, 146, 145, 145, 144, 143, 141, 141, 140, 139, 138, 137, 136, 135,
    134, 133, 131, 130, 129, 128, 127, 126, 126, 125, 124, 122, 122, 120, 119, 118, 117, 116, 115,
    114, 113, 112, 111, 110, 109, 108, 107, 106, 105, 104, 103, 102, 101, 100, 99, 98, 97, 96, 95,
    94, 93, 92, 91, 90, 89, 88, 87, 86, 85, 84, 83, 82, 81, 80, 79, 78, 77, 76, 75, 74, 73, 72, 71,
    70, 69, 68, 67, 66, 65, 64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47,
    46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23,
    23, 22, 22, 21, 20, 19, 19, 18, 18, 18, 16, 16, 14, 13,
};
__device__ __constant__ u16 GAP_J2[MAX_ITERS] = {
    23, 25, 25, 26, 27, 29, 29, 30, 32, 32, 34, 34, 34, 34, 34, 34, 35, 35, 34, 35, 35, 35, 34, 36,
    36, 35, 35, 36, 35, 35, 37, 35, 36, 36, 36, 36, 37, 36, 37, 37, 37, 36, 37, 37, 37, 37, 38, 37,
    38, 37, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 39, 40, 40, 40, 40,
    40, 40, 41, 41, 42, 41, 40, 41, 41, 42, 42, 43, 41, 41, 42, 42, 42, 42, 42, 42, 43, 42, 44, 43,
    42, 42, 44, 43, 43, 44, 44, 45, 44, 45, 44, 45, 45, 44, 46, 45, 45, 46, 46, 46, 46, 45, 45, 46,
    45, 46, 46, 45, 45, 45, 45, 45, 45, 45, 46, 46, 46, 46, 45, 46, 46, 45, 45, 46, 45, 47, 46, 47,
    46, 47, 46, 46, 47, 46, 47, 47, 46, 47, 47, 47, 47, 47, 48, 48, 47, 49, 48, 48, 48, 48, 48, 49,
    48, 48, 49, 49, 49, 50, 49, 49, 50, 49, 49, 50, 50, 50, 50, 50, 50, 50, 51, 52, 51, 51, 51, 51,
    51, 51, 52, 51, 51, 51, 53, 52, 52, 52, 51, 53, 52, 53, 53, 53, 53, 53, 53, 52, 51, 50, 49, 48,
    47, 46, 45, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26,
    25, 24, 23, 22, 22, 21, 21, 20, 19, 18, 18, 17, 17, 17, 15, 15, 13, 12,
};

// ───────────────────────── trailmix GCD replay (mirrors dialog_gcd_classical_filter.rs) ─────────────────────────
// 256-bit windowed bigint helpers on u32[8] (limb 0 = least significant).

__device__ __forceinline__ int tlm_bitlen(const u32 a[8]){
    for(int i=7;i>=0;i--){ if(a[i]){ return i*32 + (32 - __clz(a[i])); } }
    return 0;
}
__device__ __forceinline__ bool tlm_bit_at(const u32 a[8], int i){
    return (a[i>>5] >> (i&31)) & 1u;
}
// window_mask(width) into m[8]; width in [0,256].
__device__ __forceinline__ void tlm_window_mask(u32 m[8], int width){
    if(width >= 256){ for(int i=0;i<8;i++) m[i]=0xffffffffu; return; }
    for(int i=0;i<8;i++) m[i]=0;
    int full = width >> 5, rem = width & 31;
    for(int i=0;i<full;i++) m[i]=0xffffffffu;
    if(rem) m[full] = (1u<<rem) - 1u;
}
// v = (v's low `width` window >> 1) | (v's bits >= width). Returns dropped LSB.
__device__ __forceinline__ bool tlm_shift_right_window(u32 v[8], int width){
    bool dropped = (v[0] & 1u) != 0;
    u32 mask[8]; tlm_window_mask(mask, width);
    u32 low[8], high[8];
    for(int i=0;i<8;i++){ low[i] = v[i] & mask[i]; high[i] = v[i] & ~mask[i]; }
    // low >>= 1 (256-bit logical shift right by 1)
    for(int i=0;i<8;i++){
        u32 nxt = (i<7) ? low[i+1] : 0u;
        low[i] = (low[i] >> 1) | (nxt << 31);
    }
    for(int i=0;i<8;i++) v[i] = low[i] | high[i];
    return dropped;
}
// truncated v < u over the top `cmp_eff` MSBs of the `width`-bit window.
//   lo = width - cmp_eff; compare ((v>>lo)&mask(cmp_eff)) < ((u>>lo)&mask(cmp_eff)).
__device__ __forceinline__ bool tlm_trunc_lt(const u32 v[8], const u32 u[8], int width, int cmp_eff){
    int lo = width - cmp_eff; if(lo < 0) lo = 0;
    u32 vs[8], us[8];
    // >> lo
    int wsh = lo >> 5, bsh = lo & 31;
    for(int i=0;i<8;i++){
        u32 a = ((i+wsh) < 8) ? v[i+wsh] : 0u;
        u32 b = ((i+wsh) < 8) ? u[i+wsh] : 0u;
        if(bsh){
            u32 a2 = ((i+wsh+1) < 8) ? v[i+wsh+1] : 0u;
            u32 b2 = ((i+wsh+1) < 8) ? u[i+wsh+1] : 0u;
            a = (a >> bsh) | (a2 << (32-bsh));
            b = (b >> bsh) | (b2 << (32-bsh));
        }
        vs[i]=a; us[i]=b;
    }
    u32 mask[8]; tlm_window_mask(mask, cmp_eff);
    for(int i=0;i<8;i++){ vs[i]&=mask[i]; us[i]&=mask[i]; }
    // vs < us ?
    for(int i=7;i>=0;i--){ if(vs[i]!=us[i]) return vs[i] < us[i]; }
    return false;
}
__device__ __forceinline__ bool tlm_full_lt(const u32 v[8], const u32 u[8], int width){
    u32 mask[8]; tlm_window_mask(mask, width);
    u32 vs[8], us[8];
    for(int i=0;i<8;i++){ vs[i]=v[i]&mask[i]; us[i]=u[i]&mask[i]; }
    for(int i=7;i>=0;i--){ if(vs[i]!=us[i]) return vs[i] < us[i]; }
    return false;
}
// swap bits 1..width of u and v, preserving bit0 of each.
__device__ __forceinline__ void tlm_swap_high(u32 u[8], u32 v[8], int width){
    u32 mask[8]; tlm_window_mask(mask, width);
    u32 mhi[8]; mhi[0]=mask[0]&~1u; for(int i=1;i<8;i++) mhi[i]=mask[i];
    for(int i=0;i<8;i++){
        u32 uhi = u[i]&mhi[i], vhi = v[i]&mhi[i];
        u[i] = (u[i]&~mhi[i]) | vhi;
        v[i] = (v[i]&~mhi[i]) | uhi;
    }
}
// v[low window] = (v - u) mod 2^width, high bits preserved.
__device__ __forceinline__ void tlm_sub_window(u32 v[8], const u32 u[8], int width){
    u32 mask[8]; tlm_window_mask(mask, width);
    u32 vw[8], uw[8];
    for(int i=0;i<8;i++){ vw[i]=v[i]&mask[i]; uw[i]=u[i]&mask[i]; }
    u64 borrow=0; u32 diff[8];
    for(int i=0;i<8;i++){ u64 d=(u64)vw[i]-uw[i]-borrow; diff[i]=(u32)d; borrow=(d>>63)&1; }
    for(int i=0;i<8;i++) diff[i]&=mask[i];
    for(int i=0;i<8;i++) v[i] = (v[i]&~mask[i]) | diff[i];
}

// Result codes for the GCD replay.
#define TLM_OK     0
#define TLM_HARD   1   // WidthOverflow / ComparatorMismatch (any hard reason)

// One trailmix-exact GCD step. Returns TLM_OK or TLM_HARD.
__device__ int tlm_gcd_step(u32 u[8], u32 v[8], int step, bool strict_compare){
    int current_n = (int)SCHED_J2[step]; if(current_n < 1) current_n = 1;
    int cmp_eff = (int)GAP_J2[step]; if(cmp_eff > current_n) cmp_eff = current_n; if(cmp_eff < 1) cmp_eff = 1;

    // WidthOverflow: either value still has a set bit at/above current_n.
    if(tlm_bitlen(u) > current_n || tlm_bitlen(v) > current_n) return TLM_HARD;

    // 1) shift1.
    bool v_even = !tlm_bit_at(v, 0);
    if(step == 0){
        if(v_even) tlm_shift_right_window(v, current_n);
    } else {
        bool dropped = tlm_shift_right_window(v, current_n);
        if(dropped) return TLM_HARD; // unconditional shift dropped a set LSB
    }
    // 2) s2.
    bool s2 = !tlm_bit_at(v, 0);
    if(s2) tlm_shift_right_window(v, current_n);

    // 3) subtracted = post-shift parity.
    bool b0 = tlm_bit_at(v, 0);
    if(step == d_sub_skip_step && b0) return TLM_HARD;

    // 4) swap decision.
    bool swap;
    if(step == 0){
        swap = b0;
    } else {
        bool trunc = tlm_trunc_lt(v, u, current_n, cmp_eff);
        if(strict_compare){
            bool full = tlm_full_lt(v, u, current_n);
            if(trunc != full) return TLM_HARD;
        }
        swap = b0 && trunc;
    }
    if(swap) tlm_swap_high(u, v, current_n);

    // 5) subtract.
    if(b0) tlm_sub_window(v, u, current_n);

    return TLM_OK;
}

// Trailmix-exact replay of one GCD factor. true => clean (converges); false => hard.
__device__ bool tlm_check_gcd_factor(const u32 factor[8], bool strict_compare){
    if(isZero(factor)) return false; // NonConvergence(0)
    u32 u[8], v[8];
    cpy(u, P);          // u = SECP256K1_P
    cpy(v, factor);     // v = factor
    for(int step=0; step<d_tlm_iters; step++){
        if(tlm_gcd_step(u, v, step, strict_compare) != TLM_OK) return false;
    }
    // converged iff u == 1 and v == 0.
    if(!(u[0]==1u && u[1]==0&&u[2]==0&&u[3]==0&&u[4]==0&&u[5]==0&&u[6]==0&&u[7]==0)) return false;
    if(!isZero(v)) return false;
    return true;
}

// ───────────────────────── per-nonce filter (mirrors nonce_is_clean) ─────────────────────────
#define CHUNK 256
#define NUM_TESTS 9024

// per-thread scratch (device global, indexed by tid).
__device__ int   d_T;
__device__ u32*  d_tx;   // [T*CHUNK*8]
__device__ u32*  d_ty;   // [T*CHUNK*8]
__device__ u32*  d_ox;   // [T*CHUNK*8]
__device__ u32*  d_oy;   // [T*CHUNK*8]
__device__ u32*  d_zs;   // [T*2*CHUNK*8]   (Z's to batch-invert)
__device__ u32*  d_scr;  // [T*2*CHUNK*8]   (prefix-product scratch)
__device__ u32*  d_dens; // [T*CHUNK*8]     (lambda denominators to batch-invert)
__device__ int*  d_keep; // [T*CHUNK]       (kept shot indices for second factor)
__device__ bool  d_strict_compare;

// Batch inversion of `n` field elements at vals[i*stride] (in place).
// Matches CPU batch_invert: scratch[i] = prefix product, single invmod, back-pass.
__device__ void batch_invert(u32* vals, u32* scratch, int n, int stride){
    if(n == 0) return;
    u32 acc[8]; setOne(acc);
    for(int i=0;i<n;i++){
        cpy(&scratch[i*stride], acc);          // scratch[i] = running product before vals[i]
        u32 t[8]; mulmod(acc, &vals[i*stride], t); cpy(acc, t);
    }
    u32 inv[8]; invmod(acc, inv);
    for(int i=n-1;i>=0;i--){
        u32 vi[8]; cpy(vi, &vals[i*stride]);
        u32 t[8]; mulmod(inv, &scratch[i*stride], t); cpy(&vals[i*stride], t);   // vals[i] = inv * prefix[i]
        u32 t2[8]; mulmod(inv, vi, t2); cpy(inv, t2);                            // inv *= old vals[i]
    }
}

__device__ bool nonce_is_clean(u64 nonce, int tid){
    const int T = d_T;
    const bool strict = d_strict_compare;
    u32* TX  = &d_tx [(long)tid*CHUNK*8];
    u32* TY  = &d_ty [(long)tid*CHUNK*8];
    u32* OX  = &d_ox [(long)tid*CHUNK*8];
    u32* OY  = &d_oy [(long)tid*CHUNK*8];
    u32* ZS  = &d_zs [(long)tid*2*CHUNK*8];
    u32* SCR = &d_scr[(long)tid*2*CHUNK*8];
    u32* DENS= &d_dens[(long)tid*CHUNK*8];
    int* KEEP= &d_keep[(long)tid*CHUNK];

    Squeezer sq; squeeze_init(sq, nonce);

    int remaining = NUM_TESTS;
    while(remaining > 0){
        int m = remaining < CHUNK ? remaining : CHUNK;
        remaining -= m;

        // ── derive (k1,k2) -> Jacobian t,o ──
        // Store affine-to-be X,Y in TX/TY (for t) and OX/OY (for o); stash each point's Jacobian
        // Z interleaved in ZS: t.Z at ZS[2s], o.Z at ZS[2s+1]. Then batch-invert all 2*m Z's at
        // once (1 field inversion / chunk, mirroring the CPU) and map back to affine. An infinity
        // point has X=Y=Z=0; we set its stashed Z to 1 so the batch product stays nonzero, and the
        // affine map of X=Y=0 yields (0,0) regardless — matching the CPU's (0,0)-for-inf.
        for(int s=0;s<m;s++){
            uint8_t rb[64]; squeeze_bytes(sq, rb, 64);
            u32 k1[8],k2[8];
            for(int i=0;i<8;i++) k1[i]=rb[4*i]|(rb[4*i+1]<<8)|(rb[4*i+2]<<16)|((u32)rb[4*i+3]<<24);
            for(int i=0;i<8;i++) k2[i]=rb[32+4*i]|(rb[32+4*i+1]<<8)|(rb[32+4*i+2]<<16)|((u32)rb[32+4*i+3]<<24);
            Jac tj,oj; comb_mul_jac(k1,tj); comb_mul_jac(k2,oj);
            cpy(&TX[s*8], tj.X); cpy(&TY[s*8], tj.Y); cpy(&ZS[(2*s)*8],   tj.Z);
            cpy(&OX[s*8], oj.X); cpy(&OY[s*8], oj.Y); cpy(&ZS[(2*s+1)*8], oj.Z);
        }
        // Guard the (astronomically rare) infinity case so a 0 Z never zeroes the batch product.
        for(int s=0;s<2*m;s++){ if(isZero(&ZS[s*8])) setOne(&ZS[s*8]); }
        batch_invert(ZS, SCR, 2*m, 8);   // ZS[s] now = inv(Z_s) for the 2*m points

        // ── map back to affine (TX,TY) and (OX,OY) ──
        for(int s=0;s<m;s++){
            // t  (inf -> X=Y=0 maps to affine (0,0) automatically)
            {
                u32* X=&TX[s*8]; u32* Y=&TY[s*8]; u32* zi=&ZS[(2*s)*8];
                u32 zi2[8], zi3[8], ax[8], ay[8];
                sqrmod(zi, zi2); mulmod(zi2, zi, zi3);
                mulmod(X, zi2, ax); mulmod(Y, zi3, ay);
                cpy(X, ax); cpy(Y, ay);
            }
            // o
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
            if(!tlm_check_gcd_factor(dx, strict)) return false;
            // denominator for lambda = ox - tx
            u32* den=&DENS[nkeep*8]; cpy(den,ox); submod(den,tx);
            KEEP[nkeep] = s;
            nkeep++;
        }
        // batch-invert the lambda denominators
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
            // c = ox - ex   (point_add_gcd_factors(tx, ox, ex) -> (tx-ox, ox-ex); we check c)
            u32 c[8]; cpy(c,ox); submod(c,ex);
            if(!tlm_check_gcd_factor(c, strict)) return false;
        }
    }
    return true;
}

// __launch_bounds__ was benchmarked (caps at 128/168 regs vs 228) but did NOT improve
// throughput on sm_89: this kernel is per-thread serial-latency bound (each shot is a long
// dependent chain of ~700 modmuls), not occupancy bound, and forcing fewer registers only
// adds local-memory spills that cancel the occupancy gain. Left unconstrained.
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

// ───────────────────────── host ─────────────────────────
static u64 rd64(FILE*f){ u64 v; if(fread(&v,8,1,f)!=1){fprintf(stderr,"rd64 fail\n");exit(1);} return v; }
static u32 rd32(FILE*f){ u32 v; if(fread(&v,4,1,f)!=1){fprintf(stderr,"rd32 fail\n");exit(1);} return v; }

// Load the route schedule from GPU_SCHED (if set) into the __constant__ SCHED_J2/GAP_J2/d_tlm_iters.
// File format (little-endian u32): [magic 0x53434832][ITERS][ITERS x SCHED_J2][ITERS x GAP_J2].
// No-op (keeps hardcoded f6ce76d fallback) when GPU_SCHED is unset.
static void load_schedule_if_env(){
    const char* sp = getenv("GPU_SCHED");
    if(!sp || !*sp){
        fprintf(stderr,"sched: GPU_SCHED unset -> hardcoded f6ce76d tables (ITERS=%d)\n", TLM_ITERS);
        return;
    }
    FILE* sf=fopen(sp,"rb"); if(!sf){ fprintf(stderr,"cannot open GPU_SCHED %s\n",sp); exit(1); }
    u32 smagic=rd32(sf); if(smagic!=0x53434832u){ fprintf(stderr,"bad GPU_SCHED magic %08x (want 53434832)\n",smagic); exit(1); }
    u32 iters=rd32(sf);
    if(iters<1 || iters>(u32)MAX_ITERS){ fprintf(stderr,"GPU_SCHED ITERS=%u out of range [1,%d]\n",iters,MAX_ITERS); exit(1); }
    static u32 sched32[MAX_ITERS], gap32[MAX_ITERS];
    if(fread(sched32,4,iters,sf)!=iters){ fprintf(stderr,"GPU_SCHED SCHED_J2 read fail\n"); exit(1); }
    if(fread(gap32,4,iters,sf)!=iters){ fprintf(stderr,"GPU_SCHED GAP_J2 read fail\n"); exit(1); }
    fclose(sf);
    // pack to u16 (schedule domain is [0,256]); leave unused tail entries zeroed.
    static u16 sched16[MAX_ITERS], gap16[MAX_ITERS];
    for(u32 i=0;i<(u32)MAX_ITERS;i++){ sched16[i]= (i<iters)?(u16)sched32[i]:0; gap16[i]= (i<iters)?(u16)gap32[i]:0; }
    cudaMemcpyToSymbol(SCHED_J2, sched16, sizeof(u16)*MAX_ITERS);
    cudaMemcpyToSymbol(GAP_J2,   gap16,   sizeof(u16)*MAX_ITERS);
    int it=(int)iters; cudaMemcpyToSymbol(d_tlm_iters,&it,sizeof(int));
    fprintf(stderr,"sched: loaded GPU_SCHED %s -> ITERS=%u SCHED_J2[0]=%u SCHED_J2[%u]=%u GAP_J2[0]=%u GAP_J2[%u]=%u\n",
        sp, iters, sched32[0], iters-1, sched32[iters-1], gap32[0], iters-1, gap32[iters-1]);
}

static void load_sub_skip_if_env(){
    const char* sp = getenv("GPU_SUB_SKIP_STEP");
    int step = -1;
    if(sp && *sp) step = atoi(sp);
    cudaMemcpyToSymbol(d_sub_skip_step, &step, sizeof(int));
    if(step >= 0) fprintf(stderr, "subskip: rejecting divstep sub bit at step=%d\n", step);
}

int main(int argc, char** argv){
    if(argc < 3){
        fprintf(stderr,"usage: %s <start> <count> [T] [probe]\n", argv[0]);
        return 2;
    }
    u64 start = strtoull(argv[1],0,10);
    u64 count = strtoull(argv[2],0,10);
    int T = argc>3? atoi(argv[3]) : (getenv("GPU_T")?atoi(getenv("GPU_T")):4096);
    bool do_probe = (argc>4 && strcmp(argv[4],"probe")==0);

    const char* state_path = getenv("GPU_STATE"); if(!state_path) state_path="/mnt/r/Coding/shor2/tools/q1159_state.bin";

    // ── load state (seed + comb) ──
    FILE* f=fopen(state_path,"rb"); if(!f){ fprintf(stderr,"cannot open %s\n",state_path); return 1; }
    u32 magic=rd32(f); if(magic!=0x47505531){ fprintf(stderr,"bad state magic %08x\n",magic); return 1; }
    u64 n_ops_state=rd64(f); u64 tx0=rd64(f), tx1=rd64(f);
    u32 base_pt=rd32(f);
    u64 base_st[25]; for(int i=0;i<25;i++) base_st[i]=rd64(f);
    /*odd_u*/rd32(f); /*k2*/rd32(f); /*k2f0*/rd32(f); u32 ai=rd32(f); /*cbits*/rd32(f);
    for(u32 i=0;i<ai;i++) rd32(f); // aw  (dialog model — unused by trailmix)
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

    bool strict = getenv("STRICT_COMPARE")?atoi(getenv("STRICT_COMPARE"))!=0:false;
    cudaMemcpyToSymbol(d_strict_compare,&strict,sizeof(bool));

    // route-agnostic schedule load (GPU_SCHED); falls back to hardcoded f6ce76d tables if unset.
    load_schedule_if_env();
    load_sub_skip_if_env();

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
    // sizes (bytes): tx/ty/ox/oy = T*CHUNK*8*4 each; zs/scr = T*2*CHUNK*8*4 each;
    //                dens = T*CHUNK*8*4; keep = T*CHUNK*4.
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

    // ── search ──
    u32* dcnt; CK(cudaMalloc(&dcnt,4)); CK(cudaMemset(dcnt,0,4));
    const int MAXOUT=1<<20; u64* dlist; CK(cudaMalloc(&dlist,(long)MAXOUT*8));
    int threads = getenv("GPU_TPB")?atoi(getenv("GPU_TPB")):64;
    if(threads<1) threads=64;
    int blocks=(T+threads-1)/threads;
    cudaEvent_t t0,t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    filter_kernel<<<blocks,threads>>>(start,count,dcnt,dlist,MAXOUT);
    cudaError_t e=cudaDeviceSynchronize(); if(e){fprintf(stderr,"kernel err %s\n",cudaGetErrorString(e));return 1;}
    cudaEventRecord(t1); cudaEventSynchronize(t1); float ms=0; cudaEventElapsedTime(&ms,t0,t1);
    u32 cnt; CK(cudaMemcpy(&cnt,dcnt,4,cudaMemcpyDeviceToHost));
    std::vector<u64> list(cnt<MAXOUT?cnt:MAXOUT);
    if(!list.empty()) CK(cudaMemcpy(list.data(),dlist,list.size()*8,cudaMemcpyDeviceToHost));
    std::sort(list.begin(),list.end());
    for(size_t i=0;i<list.size();i++) printf("CLEAN nonce=%llu\n",(unsigned long long)list[i]);
    fprintf(stderr,"scanned %llu in %.3fs (%.1f nonce/s); clean=%u  T=%d\n",
        (unsigned long long)count, ms/1000.0, count/(ms/1000.0), cnt, T);
    return 0;
}
