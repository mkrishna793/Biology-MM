/**
 * @file trium_gpu_biomol_metal.mm
 * @brief Native Apple Metal + Accelerate GPU Backend for Biomolecular MD & Alchemistry
 *
 * Implements zero-copy MTLResourceStorageModeShared compute pipelines compiled
 * at runtime with MTLLanguageVersion3_0:
 *   1. Batched Bonded + 1-4 Scaled Pairs (harm. bonds, angles, periodic torsions, 1-4 LJ+Coulomb)
 *   2. Analytical Miyamoto-Kollman SETTLE (positions & velocities) + Matrix-Free Hess 1997 LINCS
 *   3. Particle-Mesh Ewald (PME) with GPU B-spline spread/gather, zero-copy Accelerate vDSP 3D FFT,
 *      O(N) linked-cell CSR direct-space erfc(alpha*r)/r + LJ 12-6, self & exclusion corrections
 *   4. Beutler Soft-Core Alchemical LJ + Exact Quadratic Two-PME Decoupling (PMEIdentity.lean)
 *   5. Unified-Memory Verlet Kick-Drift Integrator Helper
 *
 * Units: kJ/mol, nm, ps, Da, e.
 * Column-major 3x3 box matrix H[9] (column 0 = H[0..2], column 1 = H[3..5], column 2 = H[6..8]).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

#define XBT_GPU_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

constexpr double K_COUL_VAL = 138.93545764438198;
constexpr double PI_VAL = 3.14159265358979323846264338327950288;
constexpr double SQRT_PI_VAL = 1.77245385090551602729816748334114518;
constexpr uint32_t TG_SIZE = 256;

struct BoxUniforms {
    uint32_t has_box;
    uint32_t is_triclinic;
    float L0;
    float L1;
    float L2;
    float inv_L0;
    float inv_L1;
    float inv_L2;
    float H[9];
    float Hinv[9];
};

struct BondedUniforms {
    uint32_t n_terms;
    float k_coul;
    uint32_t _pad0;
    uint32_t _pad1;
    BoxUniforms box;
};

struct SettlePosUniforms {
    uint32_t n_waters;
    float d_oh;
    float d_hh;
    float m_o;
    float m_h;
    float ra;
    float rb;
    float rc;
};

struct SettleVelUniforms {
    uint32_t n_waters;
    float inv_mo;
    float inv_mh;
    uint32_t _pad0;
};

struct LincsUniforms {
    uint32_t n_atoms;
    uint32_t n_constraints;
    uint32_t mode; // 0 = initial pos/dir, 1 = rot corr, 2 = vel
    uint32_t _pad0;
    BoxUniforms box;
};

struct PmeGridUniforms {
    uint32_t n_atoms;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    float k_coul;
    float four_pi_over_v;
    float inv_4a2;
    float inv_ngrid;
    float Hinv[9];
    uint32_t _pad[3];
};

struct PmeDirectUniforms {
    uint32_t n_atoms;
    uint32_t n_excl;
    uint32_t do_lj;
    uint32_t do_coul;
    float rcut;
    float rc2;
    float alpha;
    float k_coul;
    float two_a_over_sqrtpi;
    float _pad[3];
    BoxUniforms box;
};

struct AlchemUniforms {
    uint32_t n_atoms;
    uint32_t n_excl;
    float rcut;
    float rc2;
    float lam_lj;
    float one_minus_lam;
    float alpha_sc;
    float _pad0;
    BoxUniforms box;
};

struct VerletKdUniforms {
    uint32_t n_atoms;
    float kick_dt;
    float drift_dt;
    uint32_t _pad0;
};

struct VerletKdResUniforms {
    uint32_t n_atoms;
    float kick_dt;
    float drift_dt;
    uint32_t save_cons;
};

struct SettleResUniforms {
    uint32_t n_waters;
    float d_oh;
    float d_hh;
    float m_o;
    float m_h;
    float ra;
    float rb;
    float rc;
    float inv_mo;
    float inv_mh;
    uint32_t _pad0;
    uint32_t _pad1;
    BoxUniforms box;
};

struct NlUniforms {
    uint32_t n_atoms;
    uint32_t ncell;
    uint32_t nc0;
    uint32_t nc1;
    uint32_t nc2;
    float half_skin2;
    float rlist_guard2;
    uint32_t force_rebuild;
    BoxUniforms box;
};

struct ScanUniforms {
    uint32_t n;
    uint32_t n_blocks;
    uint32_t has_copy;
    uint32_t check_overflow;
};

struct Fft1dUniforms {
    uint32_t L;
    uint32_t log2_L;
    uint32_t inner_stride;
    uint32_t _pad0;
    float dir;
    float _pad1;
};

struct Float4 {
    float x, y, z, w;
};

struct Float2 {
    float x, y;
};

struct SettleWaterIn {
    Float4 b0;   // xyz = mic(ref_h1 - ref_o)
    Float4 c0;   // xyz = mic(ref_h2 - ref_o)
    Float4 xp0;  // xyz = mic(pos_o - ref_o)
    Float4 xp1;  // xyz = mic(pos_h1 - ref_h1)
    Float4 xp2;  // xyz = mic(pos_h2 - ref_h2)
};

struct SettleWaterOut {
    Float4 dA;
    Float4 dB;
    Float4 dC;
};

struct SettleVelIn {
    Float4 r1; // xyz = mic(x_h1 - x_o)
    Float4 r2; // xyz = mic(x_h2 - x_o)
    Float4 v0;
    Float4 v1;
    Float4 v2;
};

struct SettleVelOut {
    Float4 v0;
    Float4 v1;
    Float4 v2;
};

struct LincsConstraint {
    uint32_t i;
    uint32_t j;
    float d0;
    float S;
};

struct ExclPairRecord {
    uint32_t i;
    uint32_t j;
    float w_lj;
    float w_coul;
};

static_assert(sizeof(BoxUniforms) == 26 * 4, "BoxUniforms layout");
static_assert(sizeof(Float4) == 16, "Float4 size");
static_assert(sizeof(LincsConstraint) == 16, "LincsConstraint size");
static_assert(sizeof(ExclPairRecord) == 16, "ExclPairRecord size");

static const char* BIOMOL_METAL_SHADER_SOURCE = R"(
#include <metal_stdlib>
using namespace metal;

constant uint TG_SIZE_C = 256u;

struct BoxUniforms {
    uint has_box;
    uint is_triclinic;
    float L0;
    float L1;
    float L2;
    float inv_L0;
    float inv_L1;
    float inv_L2;
    float H[9];
    float Hinv[9];
};

struct BondedUniforms {
    uint n_terms;
    float k_coul;
    uint _pad0;
    uint _pad1;
    BoxUniforms box;
};

struct SettlePosUniforms {
    uint n_waters;
    float d_oh;
    float d_hh;
    float m_o;
    float m_h;
    float ra;
    float rb;
    float rc;
};

struct SettleVelUniforms {
    uint n_waters;
    float inv_mo;
    float inv_mh;
    uint _pad0;
};

struct LincsUniforms {
    uint n_atoms;
    uint n_constraints;
    uint mode;
    uint _pad0;
    BoxUniforms box;
};

struct PmeGridUniforms {
    uint n_atoms;
    uint nx;
    uint ny;
    uint nz;
    float k_coul;
    float four_pi_over_v;
    float inv_4a2;
    float inv_ngrid;
    float Hinv[9];
    uint _pad[3];
};

struct PmeDirectUniforms {
    uint n_atoms;
    uint n_excl;
    uint do_lj;
    uint do_coul;
    float rcut;
    float rc2;
    float alpha;
    float k_coul;
    float two_a_over_sqrtpi;
    float _pad[3];
    BoxUniforms box;
};

struct AlchemUniforms {
    uint n_atoms;
    uint n_excl;
    float rcut;
    float rc2;
    float lam_lj;
    float one_minus_lam;
    float alpha_sc;
    float _pad0;
    BoxUniforms box;
};

struct VerletKdUniforms {
    uint n_atoms;
    float kick_dt;
    float drift_dt;
    uint _pad0;
};

struct VerletKdResUniforms {
    uint n_atoms;
    float kick_dt;
    float drift_dt;
    uint save_cons;
};

struct SettleResUniforms {
    uint n_waters;
    float d_oh;
    float d_hh;
    float m_o;
    float m_h;
    float ra;
    float rb;
    float rc;
    float inv_mo;
    float inv_mh;
    uint _pad0;
    uint _pad1;
    BoxUniforms box;
};

struct NlUniforms {
    uint n_atoms;
    uint ncell;
    uint nc0;
    uint nc1;
    uint nc2;
    float half_skin2;
    float rlist_guard2;
    uint force_rebuild;
    BoxUniforms box;
};

struct ScanUniforms {
    uint n;
    uint n_blocks;
    uint has_copy;
    uint check_overflow;
};

struct Fft1dUniforms {
    uint L;
    uint log2_L;
    uint inner_stride;
    uint _pad0;
    float dir;
    float _pad1;
};

struct SettleWaterIn {
    float4 b0;
    float4 c0;
    float4 xp0;
    float4 xp1;
    float4 xp2;
};

struct SettleWaterOut {
    float4 dA;
    float4 dB;
    float4 dC;
};

struct SettleVelIn {
    float4 r1;
    float4 r2;
    float4 v0;
    float4 v1;
    float4 v2;
};

struct SettleVelOut {
    float4 v0;
    float4 v1;
    float4 v2;
};

struct LincsConstraint {
    uint i;
    uint j;
    float d0;
    float S;
};

struct ExclPairRecord {
    uint i;
    uint j;
    float w_lj;
    float w_coul;
};

inline void atomic_add_f3(device atomic_float* f, uint atom_idx, float3 df) {
    uint base = 3u * atom_idx;
    atomic_fetch_add_explicit(&f[base + 0u], df.x, memory_order_relaxed);
    atomic_fetch_add_explicit(&f[base + 1u], df.y, memory_order_relaxed);
    atomic_fetch_add_explicit(&f[base + 2u], df.z, memory_order_relaxed);
}

inline float3 mic_disp(float3 dr0, constant BoxUniforms& b) {
    if (b.has_box == 0u) return dr0;
    if (b.is_triclinic == 0u) {
        return float3(
            dr0.x - b.L0 * rint(dr0.x * b.inv_L0),
            dr0.y - b.L1 * rint(dr0.y * b.inv_L1),
            dr0.z - b.L2 * rint(dr0.z * b.inv_L2)
        );
    }
    const float f0 = b.Hinv[0] * dr0.x + b.Hinv[3] * dr0.y + b.Hinv[6] * dr0.z;
    const float f1 = b.Hinv[1] * dr0.x + b.Hinv[4] * dr0.y + b.Hinv[7] * dr0.z;
    const float f2 = b.Hinv[2] * dr0.x + b.Hinv[5] * dr0.y + b.Hinv[8] * dr0.z;
    const float n0 = rint(f0);
    const float n1 = rint(f1);
    const float n2 = rint(f2);
    float3 best = dr0 - float3(
        b.H[0] * n0 + b.H[3] * n1 + b.H[6] * n2,
        b.H[1] * n0 + b.H[4] * n1 + b.H[7] * n2,
        b.H[2] * n0 + b.H[5] * n1 + b.H[8] * n2
    );
    float best2 = dot(best, best);
    for (int da = -1; da <= 1; ++da) {
        for (int db = -1; db <= 1; ++db) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (da == 0 && db == 0 && dc == 0) continue;
                const float na = n0 + (float)da;
                const float nb = n1 + (float)db;
                const float nc = n2 + (float)dc;
                const float3 cand = dr0 - float3(
                    b.H[0] * na + b.H[3] * nb + b.H[6] * nc,
                    b.H[1] * na + b.H[4] * nb + b.H[7] * nc,
                    b.H[2] * na + b.H[5] * nb + b.H[8] * nc
                );
                const float c2 = dot(cand, cand);
                if (c2 < best2) {
                    best2 = c2;
                    best = cand;
                }
            }
        }
    }
    return best;
}

inline void tg_reduce_sum(float val, uint tid, uint tg_id, threadgroup float* sdata, device float* partial_out) {
    sdata[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE_C >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partial_out[tg_id] = sdata[0];
    }
}

// High-accuracy single-precision erf(x) and erfc(x) for x >= 0.
// Uses polynomial/rational approx for erfc(x) = exp(-x^2) * R(x) for x > 1,
// and Chebyshev/Taylor-free rational for erf(x) on [0, 1].
inline float erf_pos_f(float x) {
    // Abramowitz & Stegun 7.1.26 (max abs error <= 1.5e-7)
    const float t = 1.0f / (1.0f + 0.3275911f * x);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return 1.0f - poly * exp(-x * x);
}

inline float erfc_pos_f(float x) {
    if (x >= 10.0f) return 0.0f;
    // Use A&S 7.1.26 for x <= 2.5, and continued-fraction / asymptotic rational for x > 2.5
    // so relative error stays ~1e-7 even in the tail of erfc(alpha*r).
    if (x <= 2.5f) {
        const float t = 1.0f / (1.0f + 0.3275911f * x);
        const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
        return poly * exp(-x * x);
    }
    // 6-level continued fraction: erfc(x) = (exp(-x^2) / sqrt(pi)) / (x + 0.5/(x + 1/(x + 1.5/(x + 2/(x + 2.5/(x + 3/x))))))
    const float inv_sqrtpi = 0.5641895835477563f;
    float cf = x + 3.0f / x;
    cf = x + 2.5f / cf;
    cf = x + 2.0f / cf;
    cf = x + 1.5f / cf;
    cf = x + 1.0f / cf;
    cf = x + 0.5f / cf;
    return exp(-x * x) * inv_sqrtpi / cf;
}

// -----------------------------------------------------------------------------
// 1. Bonded + 1-4 Kernels
// -----------------------------------------------------------------------------

kernel void biomol_bonds_kernel(
    device const float4*      pos      [[buffer(0)]],
    device const int2*        bond_ij  [[buffer(1)]],
    device const float2*      bond_kr0 [[buffer(2)]],
    device atomic_float*      forces   [[buffer(3)]],
    device float*             u_part   [[buffer(4)]],
    constant BondedUniforms&  u        [[buffer(5)]],
    uint gid   [[thread_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float sdata[TG_SIZE_C];
    float e = 0.0f;
    if (gid < u.n_terms) {
        const int2 ij = bond_ij[gid];
        const float2 kr0 = bond_kr0[gid];
        const float3 dr = mic_disp(pos[ij.x].xyz - pos[ij.y].xyz, u.box);
        const float r2 = dot(dr, dr);
        if (r2 > 1e-24f) {
            const float r = sqrt(r2);
            const float diff = r - kr0.y;
            e = 0.5f * kr0.x * diff * diff;
            const float3 f = (-kr0.x * diff / r) * dr;
            atomic_add_f3(forces, (uint)ij.x, f);
            atomic_add_f3(forces, (uint)ij.y, -f);
        }
    }
    tg_reduce_sum(e, tid, tg_id, sdata, u_part);
}

kernel void biomol_angles_kernel(
    device const float4*      pos      [[buffer(0)]],
    device const int4*        ang_ijk  [[buffer(1)]],
    device const float2*      ang_kt0  [[buffer(2)]],
    device atomic_float*      forces   [[buffer(3)]],
    device float*             u_part   [[buffer(4)]],
    constant BondedUniforms&  u        [[buffer(5)]],
    uint gid   [[thread_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float sdata[TG_SIZE_C];
    float e = 0.0f;
    if (gid < u.n_terms) {
        const int4 ijk = ang_ijk[gid];
        const float2 kt0 = ang_kt0[gid];
        const float3 r_ij = mic_disp(pos[ijk.x].xyz - pos[ijk.y].xyz, u.box);
        const float3 r_kj = mic_disp(pos[ijk.z].xyz - pos[ijk.y].xyz, u.box);
        const float r1_sq = dot(r_ij, r_ij);
        const float r2_sq = dot(r_kj, r_kj);
        if (r1_sq > 1e-24f && r2_sq > 1e-24f) {
            const float r1 = sqrt(r1_sq);
            const float r2 = sqrt(r2_sq);
            const float inv_r1 = 1.0f / r1;
            const float inv_r2 = 1.0f / r2;
            const float ct = clamp(dot(r_ij, r_kj) * (inv_r1 * inv_r2), -1.0f, 1.0f);
            const float th = acos(ct);
            const float dth = th - kt0.y;
            e = 0.5f * kt0.x * dth * dth;
            const float st = sin(th);
            if (abs(st) >= 1e-7f) {
                const float fac = (kt0.x * dth) / (r1 * r2 * st);
                const float3 fi = fac * (r_kj - (ct * r2 * inv_r1) * r_ij);
                const float3 fk = fac * (r_ij - (ct * r1 * inv_r2) * r_kj);
                const float3 fj = -(fi + fk);
                atomic_add_f3(forces, (uint)ijk.x, fi);
                atomic_add_f3(forces, (uint)ijk.y, fj);
                atomic_add_f3(forces, (uint)ijk.z, fk);
            }
        }
    }
    tg_reduce_sum(e, tid, tg_id, sdata, u_part);
}

kernel void biomol_torsions_kernel(
    device const float4*      pos      [[buffer(0)]],
    device const int4*        tor_ijkl [[buffer(1)]],
    device const float4*      tor_par  [[buffer(2)]], // x=k, y=n, z=phase
    device atomic_float*      forces   [[buffer(3)]],
    device float*             u_part   [[buffer(4)]],
    constant BondedUniforms&  u        [[buffer(5)]],
    uint gid   [[thread_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float sdata[TG_SIZE_C];
    float e = 0.0f;
    if (gid < u.n_terms) {
        const int4 q = tor_ijkl[gid];
        const float4 p = tor_par[gid];
        const float3 b1 = mic_disp(pos[q.y].xyz - pos[q.x].xyz, u.box);
        const float3 b2 = mic_disp(pos[q.z].xyz - pos[q.y].xyz, u.box);
        const float3 b3 = mic_disp(pos[q.w].xyz - pos[q.z].xyz, u.box);
        const float3 n1 = cross(b1, b2);
        const float3 n2 = cross(b2, b3);
        const float n1sq = dot(n1, n1);
        const float n2sq = dot(n2, n2);
        const float b2sq = dot(b2, b2);
        if (n1sq > 1e-24f && n2sq > 1e-24f && b2sq > 1e-24f) {
            const float lb2 = sqrt(b2sq);
            const float x = dot(n1, n2);
            const float y = dot(cross(n1, n2), b2) / lb2;
            const float phi = atan2(y, x);
            const float arg = p.y * phi - p.z;
            e = p.x * (1.0f + cos(arg));
            const float mult = p.x * p.y * sin(arg);
            const float3 gi = (-lb2 / n1sq) * n1;
            const float3 gl = ( lb2 / n2sq) * n2;
            const float c12 = dot(b1, b2) / b2sq;
            const float c32 = dot(b3, b2) / b2sq;
            const float3 gj = -(1.0f + c12) * gi + c32 * gl;
            const float3 gk = c12 * gi - (1.0f + c32) * gl;
            atomic_add_f3(forces, (uint)q.x, mult * gi);
            atomic_add_f3(forces, (uint)q.y, mult * gj);
            atomic_add_f3(forces, (uint)q.z, mult * gk);
            atomic_add_f3(forces, (uint)q.w, mult * gl);
        }
    }
    tg_reduce_sum(e, tid, tg_id, sdata, u_part);
}

kernel void biomol_pairs14_kernel(
    device const float4*      pos      [[buffer(0)]],
    device const int2*        pair_ij  [[buffer(1)]],
    device const float4*      pair_par [[buffer(2)]], // x=sigma, y=eps, z=qq_scaled
    device atomic_float*      forces   [[buffer(3)]],
    device float*             u_part   [[buffer(4)]],
    constant BondedUniforms&  u        [[buffer(5)]],
    uint gid   [[thread_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float sdata[TG_SIZE_C];
    float e = 0.0f;
    if (gid < u.n_terms) {
        const int2 ij = pair_ij[gid];
        const float4 par = pair_par[gid];
        const float3 dr = mic_disp(pos[ij.x].xyz - pos[ij.y].xyz, u.box);
        const float r2 = dot(dr, dr);
        if (r2 > 1e-24f) {
            const float inv_r2 = 1.0f / r2;
            const float inv_r = rsqrt(r2);
            const float sr2 = (par.x * par.x) * inv_r2;
            const float sr6 = sr2 * sr2 * sr2;
            const float u_lj = 4.0f * par.y * sr6 * (sr6 - 1.0f);
            const float u_c = u.k_coul * par.z * inv_r;
            e = u_lj + u_c;
            const float cff = (24.0f * par.y * sr6 * (2.0f * sr6 - 1.0f) + u_c) * inv_r2;
            const float3 f = cff * dr;
            atomic_add_f3(forces, (uint)ij.x, f);
            atomic_add_f3(forces, (uint)ij.y, -f);
        }
    }
    tg_reduce_sum(e, tid, tg_id, sdata, u_part);
}

// -----------------------------------------------------------------------------
// 2. SETTLE & LINCS Constraints
// -----------------------------------------------------------------------------

kernel void biomol_settle_positions_kernel(
    device const SettleWaterIn* in_w  [[buffer(0)]],
    device SettleWaterOut*      out_w [[buffer(1)]],
    constant SettlePosUniforms& u     [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= u.n_waters) return;
    const SettleWaterIn w = in_w[gid];
    const float3 b0 = w.b0.xyz;
    const float3 c0 = w.c0.xyz;
    const float3 xp0 = w.xp0.xyz;
    const float3 xp1 = w.xp1.xyz;
    const float3 xp2 = w.xp2.xyz;

    const float mt = u.m_o + 2.0f * u.m_h;
    const float3 cm = (u.m_o * xp0 + u.m_h * (b0 + xp1) + u.m_h * (c0 + xp2)) / mt;
    const float3 xa = xp0 - cm;
    const float3 xb = b0 + xp1 - cm;
    const float3 xc = c0 + xp2 - cm;

    const float3 az = cross(b0, c0);
    const float3 ax = cross(xa, az);
    const float3 ay = cross(az, ax);
    const float3 ex = normalize(ax);
    const float3 ey = normalize(ay);
    const float3 ez = normalize(az);

    const float3 b0d = float3(dot(ex, b0), dot(ey, b0), dot(ez, b0));
    const float3 c0d = float3(dot(ex, c0), dot(ey, c0), dot(ez, c0));
    const float zad = dot(ez, xa);
    const float3 xb1d = float3(dot(ex, xb), dot(ey, xb), dot(ez, xb));
    const float3 xc1d = float3(dot(ex, xc), dot(ey, xc), dot(ez, xc));

    const float sphi = clamp(zad / u.ra, -0.999999f, 0.999999f);
    const float cphi = sqrt(max(1e-12f, 1.0f - sphi * sphi));
    const float spsi = clamp((xb1d.z - xc1d.z) / (2.0f * u.rc * cphi), -0.999999f, 0.999999f);
    const float cpsi = sqrt(max(0.0f, 1.0f - spsi * spsi));

    const float yA = u.ra * cphi;
    float xB = -u.rc * cpsi;
    const float yB = -u.rb * cphi - u.rc * spsi * sphi;
    const float yC = -u.rb * cphi + u.rc * spsi * sphi;

    const float hh2 = 4.0f * xB * xB + (yB - yC) * (yB - yC) + (xb1d.z - xc1d.z) * (xb1d.z - xc1d.z);
    const float rad = max(0.0f, 4.0f * xB * xB - hh2 + u.d_hh * u.d_hh);
    xB -= 0.5f * (2.0f * xB + sqrt(rad));

    const float alpha = xB * (b0d.x - c0d.x) + b0d.y * yB + c0d.y * yC;
    const float beta  = xB * (c0d.y - b0d.y) + b0d.x * yB + c0d.x * yC;
    const float gamma = b0d.x * xb1d.y - xb1d.x * b0d.y + c0d.x * xc1d.y - xc1d.x * c0d.y;
    const float den = alpha * alpha + beta * beta;
    const float discr = max(0.0f, den - gamma * gamma);
    const float st = clamp((alpha * gamma - beta * sqrt(discr)) / max(den, 1e-24f), -1.0f, 1.0f);
    const float ct = sqrt(max(0.0f, 1.0f - st * st));

    const float3 a3 = float3(-yA * st, yA * ct, zad);
    const float3 b3 = float3(xB * ct - yB * st, xB * st + yB * ct, xb1d.z);
    const float3 c3 = float3(-xB * ct - yC * st, -xB * st + yC * ct, xc1d.z);

    SettleWaterOut o;
    o.dA = float4(cm + ex * a3.x + ey * a3.y + ez * a3.z, 0.0f);
    o.dB = float4(cm + ex * b3.x + ey * b3.y + ez * b3.z, 0.0f);
    o.dC = float4(cm + ex * c3.x + ey * c3.y + ez * c3.z, 0.0f);
    out_w[gid] = o;
}

kernel void biomol_settle_velocities_kernel(
    device const SettleVelIn*   in_w  [[buffer(0)]],
    device SettleVelOut*        out_w [[buffer(1)]],
    constant SettleVelUniforms& u     [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= u.n_waters) return;
    const SettleVelIn w = in_w[gid];
    const float3 r1 = w.r1.xyz;
    const float3 r2 = w.r2.xyz;
    const float3 r3 = r2 - r1;
    const float3 v0 = w.v0.xyz;
    const float3 v1 = w.v1.xyz;
    const float3 v2 = w.v2.xyz;

    const float wo = u.inv_mo;
    const float wh = u.inv_mh;

    const float a00 = (wo + wh) * dot(r1, r1);
    const float a01 = wo * dot(r1, r2);
    const float a02 = -wh * dot(r1, r3);
    const float a11 = (wo + wh) * dot(r2, r2);
    const float a12 = wh * dot(r2, r3);
    const float a22 = 2.0f * wh * dot(r3, r3);

    const float b0 = dot(r1, v1 - v0);
    const float b1 = dot(r2, v2 - v0);
    const float b2 = dot(r3, v2 - v1);

    // Symmetric 3x3 cofactor solve
    const float c00 = a11 * a22 - a12 * a12;
    const float c01 = a02 * a12 - a01 * a22;
    const float c02 = a01 * a12 - a02 * a11;
    const float c11 = a00 * a22 - a02 * a02;
    const float c12 = a01 * a02 - a00 * a12;
    const float c22 = a00 * a11 - a01 * a01;
    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    const float inv_det = (abs(det) > 1e-30f) ? (1.0f / det) : 0.0f;

    const float l0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det;
    const float l1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det;
    const float l2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det;

    SettleVelOut o;
    o.v0 = float4(v0 + wo * (l0 * r1 + l1 * r2), 0.0f);
    o.v1 = float4(v1 - wh * (l0 * r1 - l2 * r3), 0.0f);
    o.v2 = float4(v2 - wh * (l1 * r2 + l2 * r3), 0.0f);
    out_w[gid] = o;
}

kernel void biomol_lincs_setup_kernel(
    device const float4*          pos_ref [[buffer(0)]],
    device const float4*          pos     [[buffer(1)]],
    device const float4*          vel     [[buffer(2)]],
    device const LincsConstraint* cons    [[buffer(3)]],
    device float4*                B_dir   [[buffer(4)]],
    device float*                 rhs     [[buffer(5)]],
    device float*                 w_sol   [[buffer(6)]],
    device float*                 v_cur   [[buffer(7)]],
    constant LincsUniforms&       u       [[buffer(8)]],
    uint k [[thread_position_in_grid]])
{
    if (k >= u.n_constraints) return;
    const LincsConstraint c = cons[k];
    float rval = 0.0f;
    if (u.mode == 0u) {
        const float3 bref = mic_disp(pos_ref[c.i].xyz - pos_ref[c.j].xyz, u.box);
        const float3 bdir = normalize(bref);
        B_dir[k] = float4(bdir, 0.0f);
        const float3 rcur = mic_disp(pos[c.i].xyz - pos[c.j].xyz, u.box);
        rval = c.S * (dot(bdir, rcur) - c.d0);
    } else if (u.mode == 1u) {
        const float3 rcur = mic_disp(pos[c.i].xyz - pos[c.j].xyz, u.box);
        const float p = sqrt(max(0.0f, 2.0f * c.d0 * c.d0 - dot(rcur, rcur)));
        rval = c.S * (c.d0 - p);
    } else {
        const float3 bref = mic_disp(pos[c.i].xyz - pos[c.j].xyz, u.box);
        const float3 bdir = normalize(bref);
        B_dir[k] = float4(bdir, 0.0f);
        rval = c.S * dot(bdir, vel[c.i].xyz - vel[c.j].xyz);
    }
    rhs[k] = rval;
    w_sol[k] = rval;
    v_cur[k] = rval;
}

kernel void biomol_lincs_clear_atom_tmp(
    device float*           atom_tmp [[buffer(0)]],
    constant LincsUniforms& u        [[buffer(1)]],
    uint a [[thread_position_in_grid]])
{
    if (a >= u.n_atoms) return;
    uint base = 3u * a;
    atom_tmp[base + 0u] = 0.0f;
    atom_tmp[base + 1u] = 0.0f;
    atom_tmp[base + 2u] = 0.0f;
}

kernel void biomol_lincs_scatter_kernel(
    device const LincsConstraint* cons     [[buffer(0)]],
    device const float4*          B_dir    [[buffer(1)]],
    device const float*           v_cur    [[buffer(2)]],
    device const float*           inv_mass [[buffer(3)]],
    device atomic_float*          atom_tmp [[buffer(4)]],
    constant LincsUniforms&       u        [[buffer(5)]],
    uint k [[thread_position_in_grid]])
{
    if (k >= u.n_constraints) return;
    const LincsConstraint c = cons[k];
    const float3 bdir = B_dir[k].xyz;
    const float y = c.S * v_cur[k];
    atomic_add_f3(atom_tmp, c.i, ( inv_mass[c.i] * y) * bdir);
    atomic_add_f3(atom_tmp, c.j, (-inv_mass[c.j] * y) * bdir);
}

kernel void biomol_lincs_gather_kernel(
    device const LincsConstraint* cons     [[buffer(0)]],
    device const float4*          B_dir    [[buffer(1)]],
    device const float*           atom_tmp [[buffer(2)]],
    device float*                 v_cur    [[buffer(3)]],
    device float*                 w_sol    [[buffer(4)]],
    constant LincsUniforms&       u        [[buffer(5)]],
    uint k [[thread_position_in_grid]])
{
    if (k >= u.n_constraints) return;
    const LincsConstraint c = cons[k];
    const float3 bdir = B_dir[k].xyz;
    const float3 ti = float3(atom_tmp[3u*c.i], atom_tmp[3u*c.i+1u], atom_tmp[3u*c.i+2u]);
    const float3 tj = float3(atom_tmp[3u*c.j], atom_tmp[3u*c.j+1u], atom_tmp[3u*c.j+2u]);
    const float Av = v_cur[k] - c.S * dot(bdir, ti - tj);
    v_cur[k] = Av;
    w_sol[k] += Av;
}

kernel void biomol_lincs_apply_atom_kernel(
    device float4*          vec      [[buffer(0)]],
    device const float*     atom_tmp [[buffer(1)]],
    constant LincsUniforms& u        [[buffer(2)]],
    uint a [[thread_position_in_grid]])
{
    if (a >= u.n_atoms) return;
    float4 v = vec[a];
    uint base = 3u * a;
    v.x -= atom_tmp[base + 0u];
    v.y -= atom_tmp[base + 1u];
    v.z -= atom_tmp[base + 2u];
    vec[a] = v;
}

// -----------------------------------------------------------------------------
// 3. PME Reciprocal + Direct Space + Exclusions
// -----------------------------------------------------------------------------

inline void bspline4(float t, thread float4& w, thread float4& dw) {
    const float om = 1.0f - t;
    const float t2 = t * t;
    const float om2 = om * om;
    w.x = (1.0f / 6.0f) * om2 * om;
    w.w = (1.0f / 6.0f) * t2 * t;
    w.y = (1.0f / 6.0f) * (4.0f - 6.0f * t2 + 3.0f * t2 * t);
    w.z = 1.0f - w.x - w.y - w.w;
    dw.x = -0.5f * om2;
    dw.w =  0.5f * t2;
    dw.y = -2.0f * t + 1.5f * t2;
    dw.z = -(dw.x + dw.y + dw.w);
}

inline int wrap_grid(int idx, int n) {
    int r = idx % n;
    return (r < 0) ? (r + n) : r;
}

kernel void biomol_pme_clear_grid(
    device float*            q_re [[buffer(0)]],
    device float*            q_im [[buffer(1)]],
    constant PmeGridUniforms& u   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint ngrid = u.nx * u.ny * u.nz;
    if (gid >= ngrid) return;
    q_re[gid] = 0.0f;
    q_im[gid] = 0.0f;
}

kernel void biomol_pme_spread_kernel(
    device const float4*      pos_q [[buffer(0)]],
    device atomic_float*      q_re  [[buffer(1)]],
    constant PmeGridUniforms& u     [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= u.n_atoms) return;
    const float4 pq = pos_q[i];
    const float qi = pq.w;
    if (qi == 0.0f) return;

    const float s0 = u.Hinv[0] * pq.x + u.Hinv[3] * pq.y + u.Hinv[6] * pq.z;
    const float s1 = u.Hinv[1] * pq.x + u.Hinv[4] * pq.y + u.Hinv[7] * pq.z;
    const float s2 = u.Hinv[2] * pq.x + u.Hinv[5] * pq.y + u.Hinv[8] * pq.z;

    const float u0 = (s0 - floor(s0)) * (float)u.nx;
    const float u1 = (s1 - floor(s1)) * (float)u.ny;
    const float u2 = (s2 - floor(s2)) * (float)u.nz;

    const int f0 = (int)floor(u0);
    const int f1 = (int)floor(u1);
    const int f2 = (int)floor(u2);

    float4 wx, wy, wz, dwx, dwy, dwz;
    bspline4(u0 - (float)f0, wx, dwx);
    bspline4(u1 - (float)f1, wy, dwy);
    bspline4(u2 - (float)f2, wz, dwz);

    int ix[4], iy[4], iz[4];
    for (int k = 0; k < 4; ++k) {
        ix[k] = wrap_grid(f0 - 1 + k, (int)u.nx);
        iy[k] = wrap_grid(f1 - 1 + k, (int)u.ny);
        iz[k] = wrap_grid(f2 - 1 + k, (int)u.nz);
    }

    const uint ny = u.ny;
    const uint nz = u.nz;
    const float wxa[4] = {wx.x, wx.y, wx.z, wx.w};
    const float wya[4] = {wy.x, wy.y, wy.z, wy.w};
    const float wza[4] = {wz.x, wz.y, wz.z, wz.w};

    for (int a = 0; a < 4; ++a) {
        const float qwx = qi * wxa[a];
        const uint row_x = (uint)ix[a] * ny;
        for (int b = 0; b < 4; ++b) {
            const float qwxy = qwx * wya[b];
            const uint base_xy = (row_x + (uint)iy[b]) * nz;
            for (int c = 0; c < 4; ++c) {
                atomic_fetch_add_explicit(&q_re[base_xy + (uint)iz[c]], qwxy * wza[c], memory_order_relaxed);
            }
        }
    }
}

inline float bspline4_mod2(int m, uint n) {
    // Exact cubic B-spline modulus squared |b(m)|^2 = 1 / (2/3 + 1/3 cos(2*pi*m/n))^2
    // so multiplying by 1/|b(m)|^2 divides by (2/3 + 1/3 cos(2*pi*m/n))^2.
    const float theta = 6.2831853071795864769f * (float)m / (float)n;
    const float c = (2.0f / 3.0f) + (1.0f / 3.0f) * cos(theta);
    return c * c;
}

kernel void biomol_pme_kspace_kernel(
    device float*             q_re   [[buffer(0)]],
    device float*             q_im   [[buffer(1)]],
    device float*             u_part [[buffer(2)]],
    constant PmeGridUniforms& u      [[buffer(3)]],
    uint gid   [[thread_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float sdata[TG_SIZE_C];
    const uint ngrid = u.nx * u.ny * u.nz;
    float e_k = 0.0f;

    if (gid < ngrid) {
        const uint iz = gid % u.nz;
        const uint tmp = gid / u.nz;
        const uint iy = tmp % u.ny;
        const uint ix = tmp / u.ny;

        const int m1 = (ix <= u.nx / 2u) ? (int)ix : (int)ix - (int)u.nx;
        const int m2 = (iy <= u.ny / 2u) ? (int)iy : (int)iy - (int)u.ny;
        const int m3 = (iz <= u.nz / 2u) ? (int)iz : (int)iz - (int)u.nz;

        float g = 0.0f;
        if (!(m1 == 0 && m2 == 0 && m3 == 0)) {
            const float twopi = 6.2831853071795864769f;
            // Reciprocal lattice vector k = 2*pi * H^{-T} * m
            // Hinv is column-major, so rows of Hinv are columns of H^{-T}:
            const float kx = twopi * (u.Hinv[0] * (float)m1 + u.Hinv[1] * (float)m2 + u.Hinv[2] * (float)m3);
            const float ky = twopi * (u.Hinv[3] * (float)m1 + u.Hinv[4] * (float)m2 + u.Hinv[5] * (float)m3);
            const float kz = twopi * (u.Hinv[6] * (float)m1 + u.Hinv[7] * (float)m2 + u.Hinv[8] * (float)m3);
            const float k2 = kx * kx + ky * ky + kz * kz;
            if (k2 > 0.0f) {
                const float b2 = bspline4_mod2(m1, u.nx) * bspline4_mod2(m2, u.ny) * bspline4_mod2(m3, u.nz);
                g = u.k_coul * u.four_pi_over_v * exp(-k2 * u.inv_4a2) / (k2 * max(b2, 1e-12f));
            }
        }
        const float re = q_re[gid];
        const float im = q_im[gid];
        e_k = 0.5f * g * (re * re + im * im);
        q_re[gid] = re * g;
        q_im[gid] = im * g;
    }
    tg_reduce_sum(e_k, tid, tg_id, sdata, u_part);
}

kernel void biomol_pme_gather_kernel(
    device const float4*      pos_q    [[buffer(0)]],
    device const float*       phi_re   [[buffer(1)]],
    device atomic_float*      forces   [[buffer(2)]],
    device float*             chg_grad [[buffer(3)]], // optional potential phi_i (accumulated)
    constant PmeGridUniforms& u        [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= u.n_atoms) return;
    const float4 pq = pos_q[i];
    const float qi = pq.w;

    const float s0 = u.Hinv[0] * pq.x + u.Hinv[3] * pq.y + u.Hinv[6] * pq.z;
    const float s1 = u.Hinv[1] * pq.x + u.Hinv[4] * pq.y + u.Hinv[7] * pq.z;
    const float s2 = u.Hinv[2] * pq.x + u.Hinv[5] * pq.y + u.Hinv[8] * pq.z;

    const float u0 = (s0 - floor(s0)) * (float)u.nx;
    const float u1 = (s1 - floor(s1)) * (float)u.ny;
    const float u2 = (s2 - floor(s2)) * (float)u.nz;

    const int f0 = (int)floor(u0);
    const int f1 = (int)floor(u1);
    const int f2 = (int)floor(u2);

    float4 wx, wy, wz, dwx, dwy, dwz;
    bspline4(u0 - (float)f0, wx, dwx);
    bspline4(u1 - (float)f1, wy, dwy);
    bspline4(u2 - (float)f2, wz, dwz);
    dwx *= (float)u.nx;
    dwy *= (float)u.ny;
    dwz *= (float)u.nz;

    int ix[4], iy[4], iz[4];
    for (int k = 0; k < 4; ++k) {
        ix[k] = wrap_grid(f0 - 1 + k, (int)u.nx);
        iy[k] = wrap_grid(f1 - 1 + k, (int)u.ny);
        iz[k] = wrap_grid(f2 - 1 + k, (int)u.nz);
    }

    const uint ny = u.ny;
    const uint nz = u.nz;
    const float wxa[4] = {wx.x, wx.y, wx.z, wx.w};
    const float wya[4] = {wy.x, wy.y, wy.z, wy.w};
    const float wza[4] = {wz.x, wz.y, wz.z, wz.w};
    const float dwxa[4] = {dwx.x, dwx.y, dwx.z, dwx.w};
    const float dwya[4] = {dwy.x, dwy.y, dwy.z, dwy.w};
    const float dwza[4] = {dwz.x, dwz.y, dwz.z, dwz.w};

    float phi_val = 0.0f;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    for (int a = 0; a < 4; ++a) {
        const uint row_x = (uint)ix[a] * ny;
        float p2 = 0.0f, d1_2 = 0.0f, d2_2 = 0.0f, d3_2 = 0.0f;
        for (int b = 0; b < 4; ++b) {
            const uint base_xy = (row_x + (uint)iy[b]) * nz;
            float p3 = 0.0f, d3_3 = 0.0f;
            for (int c = 0; c < 4; ++c) {
                const float v = phi_re[base_xy + (uint)iz[c]];
                p3 += v * wza[c];
                d3_3 += v * dwza[c];
            }
            p2 += p3 * wya[b];
            d2_2 += p3 * dwya[b];
            d3_2 += d3_3 * wya[b];
        }
        phi_val += p2 * wxa[a];
        g0 += p2 * dwxa[a];
        g1 += d2_2 * wxa[a];
        g2 += d3_2 * wxa[a];
    }

    if (chg_grad != nullptr) {
        chg_grad[i] = phi_val;
    }

    if (qi != 0.0f) {
        // F_i = -q_i * Hinv^T * g  (since ds/dx = Hinv, note column-major Hinv: (Hinv^T * g)_0 = Hinv[0]*g0 + Hinv[1]*g1 + Hinv[2]*g2)
        const float fx = -qi * (u.Hinv[0] * g0 + u.Hinv[1] * g1 + u.Hinv[2] * g2);
        const float fy = -qi * (u.Hinv[3] * g0 + u.Hinv[4] * g1 + u.Hinv[5] * g2);
        const float fz = -qi * (u.Hinv[6] * g0 + u.Hinv[7] * g1 + u.Hinv[8] * g2);
        atomic_add_f3(forces, i, float3(fx, fy, fz));
    }
}

kernel void biomol_pme_direct_csr_kernel(
    device const float4*      pos_q    [[buffer(0)]],
    device const float2*      sig_eps  [[buffer(1)]],
    device const uint*        row_ptr  [[buffer(2)]],
    device const uint*        col_idx  [[buffer(3)]],
    device atomic_float*      forces   [[buffer(4)]],
    device atomic_float*      chg_grad [[buffer(5)]], // optional dU_direct / dq_i
    device float*             u_lj_p   [[buffer(6)]],
    device float*             u_coul_p [[buffer(7)]],
    constant PmeDirectUniforms& u      [[buffer(8)]],
    uint gid   [[thread_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float s_lj[TG_SIZE_C];
    threadgroup float s_coul[TG_SIZE_C];
    float e_lj = 0.0f;
    float e_coul = 0.0f;

    if (gid < u.n_atoms) {
        const float4 pi = pos_q[gid];
        const float2 sei = sig_eps[gid];
        const uint start = row_ptr[gid];
        const uint end = row_ptr[gid + 1u];
        float3 fi = float3(0.0f);
        float gi_coul = 0.0f;

        for (uint idx = start; idx < end; ++idx) {
            const uint j = col_idx[idx];
            const float4 pj = pos_q[j];
            const float3 dr = mic_disp(pi.xyz - pj.xyz, u.box);
            const float r2 = dot(dr, dr);
            if (r2 < u.rc2 && r2 > 1e-24f) {
                const float inv_r2 = 1.0f / r2;
                const float inv_r = rsqrt(r2);
                float cff = 0.0f;

                if (u.do_lj != 0u) {
                    const float2 sej = sig_eps[j];
                    const float eps = sqrt(sei.y * sej.y);
                    if (eps > 0.0f) {
                        const float sig = 0.5f * (sei.x + sej.x);
                        const float sr2 = (sig * sig) * inv_r2;
                        const float sr6 = sr2 * sr2 * sr2;
                        e_lj += 4.0f * eps * sr6 * (sr6 - 1.0f);
                        cff += 24.0f * eps * sr6 * (2.0f * sr6 - 1.0f) * inv_r2;
                    }
                }
                if (u.do_coul != 0u) {
                    const float qj = pj.w;
                    const float r = r2 * inv_r;
                    const float z = u.alpha * r;
                    const float er = erfc_pos_f(z);
                    const float er_over_r = er * inv_r;
                    const float kv = u.k_coul * er_over_r;
                    if (chg_grad != nullptr) {
                        gi_coul += qj * kv;
                        atomic_fetch_add_explicit(&chg_grad[j], pi.w * kv, memory_order_relaxed);
                    }
                    const float kqq = pi.w * qj * u.k_coul;
                    if (kqq != 0.0f) {
                        e_coul += kqq * er_over_r;
                        cff += kqq * (u.two_a_over_sqrtpi * exp(-z * z) + er_over_r) * inv_r2;
                    }
                }
                if (cff != 0.0f) {
                    const float3 fij = cff * dr;
                    fi += fij;
                    atomic_add_f3(forces, j, -fij);
                }
            }
        }
        atomic_add_f3(forces, gid, fi);
        if (chg_grad != nullptr && gi_coul != 0.0f) {
            atomic_fetch_add_explicit(&chg_grad[gid], gi_coul, memory_order_relaxed);
        }
    }
    tg_reduce_sum(e_lj, tid, tg_id, s_lj, u_lj_p);
    tg_reduce_sum(e_coul, tid, tg_id, s_coul, u_coul_p);
}

kernel void biomol_pme_excl_kernel(
    device const float4*         pos_q    [[buffer(0)]],
    device const float2*         sig_eps  [[buffer(1)]],
    device const ExclPairRecord* excl     [[buffer(2)]],
    device atomic_float*         forces   [[buffer(3)]],
    device atomic_float*         chg_grad [[buffer(4)]],
    device float*                u_lj_p   [[buffer(5)]],
    device float*                u_coul_p [[buffer(6)]],
    constant PmeDirectUniforms&  u        [[buffer(7)]],
    uint gid   [[thread_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float s_lj[TG_SIZE_C];
    threadgroup float s_coul[TG_SIZE_C];
    float e_lj = 0.0f;
    float e_coul = 0.0f;

    if (gid < u.n_excl) {
        const ExclPairRecord rec = excl[gid];
        const uint i = rec.i;
        const uint j = rec.j;
        const float4 pi = pos_q[i];
        const float4 pj = pos_q[j];
        const float3 dr = mic_disp(pi.xyz - pj.xyz, u.box);
        const float r2 = dot(dr, dr);
        if (r2 > 1e-24f) {
            const float inv_r2 = 1.0f / r2;
            const float inv_r = rsqrt(r2);
            const float r = r2 * inv_r;
            float cff = 0.0f;

            if (u.do_lj != 0u && rec.w_lj != 0.0f && r2 < u.rc2) {
                const float2 sei = sig_eps[i];
                const float2 sej = sig_eps[j];
                const float eps = rec.w_lj * sqrt(sei.y * sej.y);
                if (eps > 0.0f) {
                    const float sig = 0.5f * (sei.x + sej.x);
                    const float sr2 = (sig * sig) * inv_r2;
                    const float sr6 = sr2 * sr2 * sr2;
                    e_lj += 4.0f * eps * sr6 * (sr6 - 1.0f);
                    cff += 24.0f * eps * sr6 * (2.0f * sr6 - 1.0f) * inv_r2;
                }
            }

            if (u.do_coul != 0u) {
                // Exact PME reciprocal-overlap removal: -erf(alpha*r)/r + w_coul / r
                const float z = u.alpha * r;
                float erf_over_r;
                float d_erf_fac; // -d(erf(alpha*r)/r)/dr / r = (erf(z)/r - 2a/sqrt(pi)*exp(-z^2)) / r^2
                if (z < 1e-3f) {
                    const float a3 = u.alpha * u.alpha * u.alpha;
                    erf_over_r = u.two_a_over_sqrtpi * (1.0f - (1.0f / 3.0f) * z * z);
                    d_erf_fac = (4.0f / 3.0f / 1.7724538509f) * a3;
                } else {
                    erf_over_r = erf_pos_f(z) * inv_r;
                    d_erf_fac = (erf_over_r - u.two_a_over_sqrtpi * exp(-z * z)) * inv_r2;
                }
                const float w_term = (rec.w_coul != 0.0f && r2 < u.rc2) ? (rec.w_coul * inv_r) : 0.0f;
                const float w_cff  = (rec.w_coul != 0.0f && r2 < u.rc2) ? (rec.w_coul * inv_r * inv_r2) : 0.0f;
                const float kv = u.k_coul * (w_term - erf_over_r);
                if (chg_grad != nullptr) {
                    atomic_fetch_add_explicit(&chg_grad[i], pj.w * kv, memory_order_relaxed);
                    atomic_fetch_add_explicit(&chg_grad[j], pi.w * kv, memory_order_relaxed);
                }
                const float kqq = pi.w * pj.w * u.k_coul;
                if (kqq != 0.0f) {
                    e_coul += kqq * (w_term - erf_over_r);
                    cff += kqq * (w_cff - d_erf_fac);
                }
            }

            if (cff != 0.0f) {
                const float3 fij = cff * dr;
                atomic_add_f3(forces, i, fij);
                atomic_add_f3(forces, j, -fij);
            }
        }
    }
    tg_reduce_sum(e_lj, tid, tg_id, s_lj, u_lj_p);
    tg_reduce_sum(e_coul, tid, tg_id, s_coul, u_coul_p);
}

// -----------------------------------------------------------------------------
// 4. Alchemical Beutler Soft-Core LJ Kernel
// -----------------------------------------------------------------------------

kernel void biomol_alchem_lj_csr_kernel(
    device const float4*   pos_q    [[buffer(0)]],
    device const float2*   sig_eps  [[buffer(1)]],
    device const int*      lig_mask [[buffer(2)]],
    device const uint*     row_ptr  [[buffer(3)]],
    device const uint*     col_idx  [[buffer(4)]],
    device atomic_float*   forces   [[buffer(5)]],
    device float*          u_lj_p   [[buffer(6)]],
    device float*          du_lj_p  [[buffer(7)]],
    constant AlchemUniforms& u      [[buffer(8)]],
    uint gid   [[thread_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float s_ulj[TG_SIZE_C];
    threadgroup float s_du[TG_SIZE_C];
    float e_lj = 0.0f;
    float du_lj = 0.0f;

    if (gid < u.n_atoms) {
        const float4 pi = pos_q[gid];
        const float2 sei = sig_eps[gid];
        const int mi = lig_mask[gid];
        const uint start = row_ptr[gid];
        const uint end = row_ptr[gid + 1u];
        float3 fi = float3(0.0f);
        const float soft_shift = u.alpha_sc * u.one_minus_lam * u.one_minus_lam;

        for (uint idx = start; idx < end; ++idx) {
            const uint j = col_idx[idx];
            const float4 pj = pos_q[j];
            const float3 dr = mic_disp(pi.xyz - pj.xyz, u.box);
            const float r2 = dot(dr, dr);
            if (r2 < u.rc2) {
                const float2 sej = sig_eps[j];
                const float eps = sqrt(sei.y * sej.y);
                if (eps > 0.0f) {
                    const float sig = 0.5f * (sei.x + sej.x);
                    if (mi == lig_mask[j]) {
                        if (r2 > 1e-24f) {
                            const float inv_r2 = 1.0f / r2;
                            const float sr2 = (sig * sig) * inv_r2;
                            const float sr6 = sr2 * sr2 * sr2;
                            e_lj += 4.0f * eps * sr6 * (sr6 - 1.0f);
                            const float cff = 24.0f * eps * sr6 * (2.0f * sr6 - 1.0f) * inv_r2;
                            const float3 fij = cff * dr;
                            fi += fij;
                            atomic_add_f3(forces, j, -fij);
                        }
                    } else {
                        const float s2 = sig * sig;
                        const float s6 = s2 * s2 * s2;
                        const float r4 = r2 * r2;
                        const float r6 = r4 * r2;
                        const float denom = r6 + soft_shift * s6;
                        if (denom > 1e-24f && s6 > 0.0f) {
                            const float z = s6 / denom;
                            e_lj += 4.0f * u.lam_lj * eps * z * (z - 1.0f);
                            du_lj += 4.0f * eps * z * (z - 1.0f)
                                   + 8.0f * u.lam_lj * u.alpha_sc * u.one_minus_lam * eps * z * z * (2.0f * z - 1.0f);
                            if (u.lam_lj != 0.0f && r2 > 1e-24f) {
                                const float cff = 24.0f * u.lam_lj * eps * (r4 / s6) * z * z * (2.0f * z - 1.0f);
                                const float3 fij = cff * dr;
                                fi += fij;
                                atomic_add_f3(forces, j, -fij);
                            }
                        }
                    }
                }
            }
        }
        atomic_add_f3(forces, gid, fi);
    }
    tg_reduce_sum(e_lj, tid, tg_id, s_ulj, u_lj_p);
    tg_reduce_sum(du_lj, tid, tg_id, s_du, du_lj_p);
}

kernel void biomol_alchem_lj_excl_kernel(
    device const float4*         pos_q    [[buffer(0)]],
    device const float2*         sig_eps  [[buffer(1)]],
    device const int*            lig_mask [[buffer(2)]],
    device const ExclPairRecord* excl     [[buffer(3)]],
    device atomic_float*         forces   [[buffer(4)]],
    device float*                u_lj_p   [[buffer(5)]],
    device float*                du_lj_p  [[buffer(6)]],
    constant AlchemUniforms&       u        [[buffer(7)]],
    uint gid   [[thread_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float s_ulj[TG_SIZE_C];
    threadgroup float s_du[TG_SIZE_C];
    float e_lj = 0.0f;
    float du_lj = 0.0f;

    if (gid < u.n_excl) {
        const ExclPairRecord rec = excl[gid];
        if (rec.w_lj != 0.0f) {
            const uint i = rec.i;
            const uint j = rec.j;
            const float3 dr = mic_disp(pos_q[i].xyz - pos_q[j].xyz, u.box);
            const float r2 = dot(dr, dr);
            if (r2 < u.rc2) {
                const float2 sei = sig_eps[i];
                const float2 sej = sig_eps[j];
                const float eps = rec.w_lj * sqrt(sei.y * sej.y);
                if (eps > 0.0f) {
                    const float sig = 0.5f * (sei.x + sej.x);
                    if (lig_mask[i] == lig_mask[j]) {
                        if (r2 > 1e-24f) {
                            const float inv_r2 = 1.0f / r2;
                            const float sr2 = (sig * sig) * inv_r2;
                            const float sr6 = sr2 * sr2 * sr2;
                            e_lj += 4.0f * eps * sr6 * (sr6 - 1.0f);
                            const float3 fij = (24.0f * eps * sr6 * (2.0f * sr6 - 1.0f) * inv_r2) * dr;
                            atomic_add_f3(forces, i, fij);
                            atomic_add_f3(forces, j, -fij);
                        }
                    } else {
                        const float soft_shift = u.alpha_sc * u.one_minus_lam * u.one_minus_lam;
                        const float s2 = sig * sig;
                        const float s6 = s2 * s2 * s2;
                        const float r4 = r2 * r2;
                        const float r6 = r4 * r2;
                        const float denom = r6 + soft_shift * s6;
                        if (denom > 1e-24f && s6 > 0.0f) {
                            const float z = s6 / denom;
                            e_lj += 4.0f * u.lam_lj * eps * z * (z - 1.0f);
                            du_lj += 4.0f * eps * z * (z - 1.0f)
                                   + 8.0f * u.lam_lj * u.alpha_sc * u.one_minus_lam * eps * z * z * (2.0f * z - 1.0f);
                            if (u.lam_lj != 0.0f && r2 > 1e-24f) {
                                const float3 fij = (24.0f * u.lam_lj * eps * (r4 / s6) * z * z * (2.0f * z - 1.0f)) * dr;
                                atomic_add_f3(forces, i, fij);
                                atomic_add_f3(forces, j, -fij);
                            }
                        }
                    }
                }
            }
        }
    }
    tg_reduce_sum(e_lj, tid, tg_id, s_ulj, u_lj_p);
    tg_reduce_sum(du_lj, tid, tg_id, s_du, du_lj_p);
}

// -----------------------------------------------------------------------------
// 5. Verlet Kick-Drift Helper
// -----------------------------------------------------------------------------

kernel void biomol_verlet_kd_kernel(
    device float*             pos      [[buffer(0)]],
    device float*             vel      [[buffer(1)]],
    device const float*       forces   [[buffer(2)]],
    device const float*       inv_mass [[buffer(3)]],
    constant VerletKdUniforms& u       [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= u.n_atoms) return;
    const float im = inv_mass[i];
    const uint b = 3u * i;
    float vx = vel[b + 0u];
    float vy = vel[b + 1u];
    float vz = vel[b + 2u];
    if (u.kick_dt != 0.0f) {
        const float k = u.kick_dt * im;
        vx = fma(k, forces[b + 0u], vx);
        vy = fma(k, forces[b + 1u], vy);
        vz = fma(k, forces[b + 2u], vz);
        vel[b + 0u] = vx;
        vel[b + 1u] = vy;
        vel[b + 2u] = vz;
    }
    if (u.drift_dt != 0.0f) {
        pos[b + 0u] = fma(u.drift_dt, vx, pos[b + 0u]);
        pos[b + 1u] = fma(u.drift_dt, vy, pos[b + 1u]);
        pos[b + 2u] = fma(u.drift_dt, vz, pos[b + 2u]);
    }
}

// -----------------------------------------------------------------------------
// 6. GPU Resident MD, Neighbor List Builder, Exclusive Scan & 1D Radix-2 FFT
// -----------------------------------------------------------------------------

kernel void biomol_zero_forces_kernel(
    device float*  forces   [[buffer(0)]],
    constant uint& n_floats [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_floats) return;
    forces[gid] = 0.0f;
}

kernel void biomol_verlet_kd_posq_kernel(
    device float4*               pos_q        [[buffer(0)]],
    device float4*               vel_invm     [[buffer(1)]],
    device const float*          forces       [[buffer(2)]],
    device float4*               pos_ref_step [[buffer(3)]],
    device float4*               pos_uncons   [[buffer(4)]],
    constant VerletKdResUniforms& u           [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= u.n_atoms) return;
    float4 pq = pos_q[i];
    if (u.save_cons != 0u) {
        pos_ref_step[i] = pq;
    }
    float4 vi = vel_invm[i];
    if (u.kick_dt != 0.0f) {
        const float k = u.kick_dt * vi.w;
        const uint b = 3u * i;
        vi.x = fma(k, forces[b + 0u], vi.x);
        vi.y = fma(k, forces[b + 1u], vi.y);
        vi.z = fma(k, forces[b + 2u], vi.z);
        vel_invm[i] = vi;
    }
    if (u.drift_dt != 0.0f) {
        pq.x = fma(u.drift_dt, vi.x, pq.x);
        pq.y = fma(u.drift_dt, vi.y, pq.y);
        pq.z = fma(u.drift_dt, vi.z, pq.z);
        pos_q[i] = pq;
        if (u.save_cons != 0u) {
            pos_uncons[i] = pq;
        }
    }
}

kernel void biomol_rattle_vel_fix_kernel(
    device const float4*         pos_q      [[buffer(0)]],
    device const float4*         pos_uncons [[buffer(1)]],
    device float4*               vel_invm   [[buffer(2)]],
    constant VerletKdResUniforms& u         [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= u.n_atoms) return;
    float4 vi = vel_invm[i];
    const float3 d = pos_q[i].xyz - pos_uncons[i].xyz;
    vi.x = fma(u.kick_dt, d.x, vi.x);
    vi.y = fma(u.kick_dt, d.y, vi.y);
    vi.z = fma(u.kick_dt, d.z, vi.z);
    vel_invm[i] = vi;
}

kernel void biomol_settle_positions_res_kernel(
    device float4*              pos_q        [[buffer(0)]],
    device const float4*        pos_ref_step [[buffer(1)]],
    device const int*           triples      [[buffer(2)]],
    constant SettleResUniforms& u            [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= u.n_waters) return;
    const uint io  = (uint)triples[3u * gid + 0u];
    const uint ih1 = (uint)triples[3u * gid + 1u];
    const uint ih2 = (uint)triples[3u * gid + 2u];

    const float3 ref_o  = pos_ref_step[io].xyz;
    const float3 ref_h1 = pos_ref_step[ih1].xyz;
    const float3 ref_h2 = pos_ref_step[ih2].xyz;

    const float4 pq_o  = pos_q[io];
    const float4 pq_h1 = pos_q[ih1];
    const float4 pq_h2 = pos_q[ih2];

    const float3 b0 = mic_disp(ref_h1 - ref_o, u.box);
    const float3 c0 = mic_disp(ref_h2 - ref_o, u.box);
    const float3 xp0 = mic_disp(pq_o.xyz  - ref_o,  u.box);
    const float3 xp1 = mic_disp(pq_h1.xyz - ref_h1, u.box);
    const float3 xp2 = mic_disp(pq_h2.xyz - ref_h2, u.box);

    const float mt = u.m_o + 2.0f * u.m_h;
    const float3 cm = (u.m_o * xp0 + u.m_h * (b0 + xp1) + u.m_h * (c0 + xp2)) / mt;
    const float3 xa = xp0 - cm;
    const float3 xb = b0 + xp1 - cm;
    const float3 xc = c0 + xp2 - cm;

    const float3 az = cross(b0, c0);
    const float3 ax = cross(xa, az);
    const float3 ay = cross(az, ax);
    const float3 ex = normalize(ax);
    const float3 ey = normalize(ay);
    const float3 ez = normalize(az);

    const float3 b0d = float3(dot(ex, b0), dot(ey, b0), dot(ez, b0));
    const float3 c0d = float3(dot(ex, c0), dot(ey, c0), dot(ez, c0));
    const float zad = dot(ez, xa);
    const float3 xb1d = float3(dot(ex, xb), dot(ey, xb), dot(ez, xb));
    const float3 xc1d = float3(dot(ex, xc), dot(ey, xc), dot(ez, xc));

    const float sphi = clamp(zad / u.ra, -0.999999f, 0.999999f);
    const float cphi = sqrt(max(1e-12f, 1.0f - sphi * sphi));
    const float spsi = clamp((xb1d.z - xc1d.z) / (2.0f * u.rc * cphi), -0.999999f, 0.999999f);
    const float cpsi = sqrt(max(0.0f, 1.0f - spsi * spsi));

    const float yA = u.ra * cphi;
    float xB = -u.rc * cpsi;
    const float yB = -u.rb * cphi - u.rc * spsi * sphi;
    const float yC = -u.rb * cphi + u.rc * spsi * sphi;

    const float hh2 = 4.0f * xB * xB + (yB - yC) * (yB - yC) + (xb1d.z - xc1d.z) * (xb1d.z - xc1d.z);
    const float rad = max(0.0f, 4.0f * xB * xB - hh2 + u.d_hh * u.d_hh);
    xB -= 0.5f * (2.0f * xB + sqrt(rad));

    const float alpha = xB * (b0d.x - c0d.x) + b0d.y * yB + c0d.y * yC;
    const float beta  = xB * (c0d.y - b0d.y) + b0d.x * yB + c0d.x * yC;
    const float gamma = b0d.x * xb1d.y - xb1d.x * b0d.y + c0d.x * xc1d.y - xc1d.x * c0d.y;
    const float den = alpha * alpha + beta * beta;
    const float discr = max(0.0f, den - gamma * gamma);
    const float st = clamp((alpha * gamma - beta * sqrt(discr)) / max(den, 1e-24f), -1.0f, 1.0f);
    const float ct = sqrt(max(0.0f, 1.0f - st * st));

    const float3 a3 = float3(-yA * st, yA * ct, zad);
    const float3 b3 = float3(xB * ct - yB * st, xB * st + yB * ct, xb1d.z);
    const float3 c3 = float3(-xB * ct - yC * st, -xB * st + yC * ct, xc1d.z);

    const float3 dA = cm + ex * a3.x + ey * a3.y + ez * a3.z;
    const float3 dB = cm + ex * b3.x + ey * b3.y + ez * b3.z;
    const float3 dC = cm + ex * c3.x + ey * c3.y + ez * c3.z;

    pos_q[io]  = float4(ref_o  + dA,        pq_o.w);
    pos_q[ih1] = float4(ref_h1 + (dB - b0), pq_h1.w);
    pos_q[ih2] = float4(ref_h2 + (dC - c0), pq_h2.w);
}

kernel void biomol_settle_velocities_res_kernel(
    device const float4*        pos_q    [[buffer(0)]],
    device float4*              vel_invm [[buffer(1)]],
    device const int*           triples  [[buffer(2)]],
    constant SettleResUniforms& u        [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= u.n_waters) return;
    const uint io  = (uint)triples[3u * gid + 0u];
    const uint ih1 = (uint)triples[3u * gid + 1u];
    const uint ih2 = (uint)triples[3u * gid + 2u];

    const float3 po = pos_q[io].xyz;
    const float3 r1 = mic_disp(pos_q[ih1].xyz - po, u.box);
    const float3 r2 = mic_disp(pos_q[ih2].xyz - po, u.box);
    const float3 r3 = r2 - r1;

    const float4 vw0 = vel_invm[io];
    const float4 vw1 = vel_invm[ih1];
    const float4 vw2 = vel_invm[ih2];
    const float3 v0 = vw0.xyz;
    const float3 v1 = vw1.xyz;
    const float3 v2 = vw2.xyz;

    const float wo = u.inv_mo;
    const float wh = u.inv_mh;

    const float a00 = (wo + wh) * dot(r1, r1);
    const float a01 = wo * dot(r1, r2);
    const float a02 = -wh * dot(r1, r3);
    const float a11 = (wo + wh) * dot(r2, r2);
    const float a12 = wh * dot(r2, r3);
    const float a22 = 2.0f * wh * dot(r3, r3);

    const float b0 = dot(r1, v1 - v0);
    const float b1 = dot(r2, v2 - v0);
    const float b2 = dot(r3, v2 - v1);

    const float c00 = a11 * a22 - a12 * a12;
    const float c01 = a02 * a12 - a01 * a22;
    const float c02 = a01 * a12 - a02 * a11;
    const float c11 = a00 * a22 - a02 * a02;
    const float c12 = a01 * a02 - a00 * a12;
    const float c22 = a00 * a11 - a01 * a01;
    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    const float inv_det = (abs(det) > 1e-30f) ? (1.0f / det) : 0.0f;

    const float l0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det;
    const float l1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det;
    const float l2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det;

    vel_invm[io]  = float4(v0 + wo * (l0 * r1 + l1 * r2), vw0.w);
    vel_invm[ih1] = float4(v1 - wh * (l0 * r1 - l2 * r3), vw1.w);
    vel_invm[ih2] = float4(v2 - wh * (l1 * r2 + l2 * r3), vw2.w);
}

inline bool is_excluded_bsearch(device const uint* excl_adj, uint lo, uint hi, uint target) {
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1;
        const uint val = excl_adj[mid];
        if (val == target) return true;
        if (val < target) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

kernel void biomol_nl_check_drift_kernel(
    device const float4* pos_q    [[buffer(0)]],
    device const float4* ref_pos  [[buffer(1)]],
    device atomic_uint*  nl_state [[buffer(2)]],
    constant NlUniforms& u        [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= u.n_atoms) return;
    if (u.force_rebuild != 0u || u.half_skin2 <= 0.0f) {
        if (i == 0u) {
            atomic_store_explicit(&nl_state[0], 1u, memory_order_relaxed);
        }
        return;
    }
    if (atomic_load_explicit(&nl_state[0], memory_order_relaxed) != 0u) return;
    const float3 dr = pos_q[i].xyz - ref_pos[i].xyz;
    if (dot(dr, dr) > u.half_skin2) {
        atomic_store_explicit(&nl_state[0], 1u, memory_order_relaxed);
    }
}

kernel void biomol_nl_clear_cells_kernel(
    device const uint*   nl_state    [[buffer(0)]],
    device uint*         cell_counts [[buffer(1)]],
    constant NlUniforms& u           [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (nl_state[0] == 0u) return;
    if (gid >= u.ncell) return;
    cell_counts[gid] = 0u;
}

kernel void biomol_nl_cell_count_kernel(
    device const uint*   nl_state    [[buffer(0)]],
    device const float4* pos_q       [[buffer(1)]],
    device uint*         atom_cell   [[buffer(2)]],
    device atomic_uint*  cell_counts [[buffer(3)]],
    constant NlUniforms& u           [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (nl_state[0] == 0u) return;
    if (i >= u.n_atoms) return;
    const float4 pq = pos_q[i];
    float s0, s1, s2;
    if (u.box.is_triclinic == 0u) {
        s0 = pq.x * u.box.inv_L0;
        s1 = pq.y * u.box.inv_L1;
        s2 = pq.z * u.box.inv_L2;
    } else {
        s0 = u.box.Hinv[0] * pq.x + u.box.Hinv[3] * pq.y + u.box.Hinv[6] * pq.z;
        s1 = u.box.Hinv[1] * pq.x + u.box.Hinv[4] * pq.y + u.box.Hinv[7] * pq.z;
        s2 = u.box.Hinv[2] * pq.x + u.box.Hinv[5] * pq.y + u.box.Hinv[8] * pq.z;
    }
    s0 -= floor(s0);
    s1 -= floor(s1);
    s2 -= floor(s2);
    const int c0 = clamp((int)(s0 * (float)u.nc0), 0, (int)u.nc0 - 1);
    const int c1 = clamp((int)(s1 * (float)u.nc1), 0, (int)u.nc1 - 1);
    const int c2 = clamp((int)(s2 * (float)u.nc2), 0, (int)u.nc2 - 1);
    const uint cid = (uint)((c0 * (int)u.nc1 + c1) * (int)u.nc2 + c2);
    atom_cell[i] = cid;
    atomic_fetch_add_explicit(&cell_counts[cid], 1u, memory_order_relaxed);
}

kernel void biomol_scan_local_u32(
    device const uint*     nl_state   [[buffer(0)]],
    device const uint*     in_arr     [[buffer(1)]],
    device uint*           out_arr    [[buffer(2)]],
    device uint*           block_sums [[buffer(3)]],
    constant ScanUniforms& u          [[buffer(4)]],
    uint gid   [[thread_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (nl_state[0] == 0u) return;
    threadgroup uint sdata[TG_SIZE_C];
    const uint val = (gid < u.n) ? in_arr[gid] : 0u;
    sdata[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = 1u; offset < TG_SIZE_C; offset <<= 1u) {
        const uint tmp = (tid >= offset) ? sdata[tid - offset] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sdata[tid] += tmp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (gid < u.n) {
        out_arr[gid] = (tid == 0u) ? 0u : sdata[tid - 1u];
    }
    if (tid == 0u) {
        block_sums[tg_id] = sdata[TG_SIZE_C - 1u];
    }
}

kernel void biomol_scan_spine_u32(
    device const uint*     nl_state   [[buffer(0)]],
    device uint*           block_sums [[buffer(1)]],
    constant ScanUniforms& u          [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (nl_state[0] == 0u) return;
    threadgroup uint sdata[TG_SIZE_C];
    const uint val = (tid < u.n_blocks) ? block_sums[tid] : 0u;
    sdata[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = 1u; offset < TG_SIZE_C; offset <<= 1u) {
        const uint tmp = (tid >= offset) ? sdata[tid - offset] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sdata[tid] += tmp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < u.n_blocks) {
        block_sums[tid] = (tid == 0u) ? 0u : sdata[tid - 1u];
    }
    if (tid == 0u) {
        block_sums[TG_SIZE_C] = sdata[TG_SIZE_C - 1u];
    }
}

kernel void biomol_scan_add_u32(
    device uint*           nl_state   [[buffer(0)]],
    device uint*           out_arr    [[buffer(1)]],
    device uint*           copy_arr   [[buffer(2)]],
    device const uint*     block_sums [[buffer(3)]],
    constant ScanUniforms& u          [[buffer(4)]],
    uint gid   [[thread_position_in_grid]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (nl_state[0] == 0u) return;
    if (gid < u.n) {
        const uint v = out_arr[gid] + block_sums[tg_id];
        out_arr[gid] = v;
        if (u.has_copy != 0u) {
            copy_arr[gid] = v;
        }
    }
    if (gid == 0u) {
        const uint tot = block_sums[TG_SIZE_C];
        out_arr[u.n] = tot;
        if (u.check_overflow != 0u) {
            nl_state[2] = tot;
            if (tot > nl_state[3]) {
                nl_state[1] = 1u;
            }
        }
    }
}

kernel void biomol_nl_cell_scatter_kernel(
    device const uint*   nl_state     [[buffer(0)]],
    device const float4* pos_q        [[buffer(1)]],
    device const uint*   atom_cell    [[buffer(2)]],
    device atomic_uint*  cell_cursors [[buffer(3)]],
    device uint*         cell_atoms   [[buffer(4)]],
    device float4*       cell_pos     [[buffer(5)]],
    constant NlUniforms& u            [[buffer(6)]],
    uint i [[thread_position_in_grid]])
{
    if (nl_state[0] == 0u) return;
    if (i >= u.n_atoms) return;
    const uint cid = atom_cell[i];
    const uint slot = atomic_fetch_add_explicit(&cell_cursors[cid], 1u, memory_order_relaxed);
    cell_atoms[slot] = i;
    const float4 pq = pos_q[i];
    cell_pos[slot] = float4(pq.x, pq.y, pq.z, as_type<float>(i));
}

kernel void biomol_nl_count_kernel(
    device const uint*   nl_state     [[buffer(0)]],
    device const float4* pos_q        [[buffer(1)]],
    device const uint*   atom_cell    [[buffer(2)]],
    device const uint*   cell_offsets [[buffer(3)]],
    device const float4* cell_pos     [[buffer(4)]],
    device const uint*   excl_ptr     [[buffer(5)]],
    device const uint*   excl_adj     [[buffer(6)]],
    device uint*         deg          [[buffer(7)]],
    constant NlUniforms& u            [[buffer(8)]],
    uint i [[thread_position_in_grid]])
{
    if (nl_state[0] == 0u) return;
    if (i >= u.n_atoms) return;
    const uint cid = atom_cell[i];
    const int c2 = (int)(cid % u.nc2);
    const int tmp = (int)(cid / u.nc2);
    const int c1 = tmp % (int)u.nc1;
    const int c0 = tmp / (int)u.nc1;
    const float3 pi = pos_q[i].xyz;
    const uint ex_s = excl_ptr[i];
    const uint ex_e = excl_ptr[i + 1u];
    uint cnt = 0u;
    for (int d0 = -1; d0 <= 1; ++d0) {
        int n0 = c0 + d0;
        if (n0 < 0) n0 += (int)u.nc0;
        else if (n0 >= (int)u.nc0) n0 -= (int)u.nc0;
        for (int d1 = -1; d1 <= 1; ++d1) {
            int n1 = c1 + d1;
            if (n1 < 0) n1 += (int)u.nc1;
            else if (n1 >= (int)u.nc1) n1 -= (int)u.nc1;
            for (int d2 = -1; d2 <= 1; ++d2) {
                int n2 = c2 + d2;
                if (n2 < 0) n2 += (int)u.nc2;
                else if (n2 >= (int)u.nc2) n2 -= (int)u.nc2;
                const uint ncid = (uint)((n0 * (int)u.nc1 + n1) * (int)u.nc2 + n2);
                const uint s = cell_offsets[ncid];
                const uint e = cell_offsets[ncid + 1u];
                for (uint p = s; p < e; ++p) {
                    const float4 cp = cell_pos[p];
                    const uint j = as_type<uint>(cp.w);
                    if (j <= i) continue;
                    const float3 dr = mic_disp(pi - cp.xyz, u.box);
                    if (dot(dr, dr) < u.rlist_guard2) {
                        if (!is_excluded_bsearch(excl_adj, ex_s, ex_e, j)) {
                            ++cnt;
                        }
                    }
                }
            }
        }
    }
    deg[i] = cnt;
}

kernel void biomol_nl_fill_kernel(
    device const uint*   nl_state     [[buffer(0)]],
    device const float4* pos_q        [[buffer(1)]],
    device float4*       ref_pos      [[buffer(2)]],
    device const uint*   atom_cell    [[buffer(3)]],
    device const uint*   cell_offsets [[buffer(4)]],
    device const float4* cell_pos     [[buffer(5)]],
    device const uint*   excl_ptr     [[buffer(6)]],
    device const uint*   excl_adj     [[buffer(7)]],
    device const uint*   row_ptr      [[buffer(8)]],
    device uint*         col_idx      [[buffer(9)]],
    constant NlUniforms& u            [[buffer(10)]],
    uint i [[thread_position_in_grid]])
{
    if (nl_state[0] == 0u) return;
    if (i >= u.n_atoms) return;
    const float4 pq_i = pos_q[i];
    ref_pos[i] = pq_i;
    if (nl_state[1] != 0u) return;

    const uint col_cap = nl_state[3];
    const uint cid = atom_cell[i];
    const int c2 = (int)(cid % u.nc2);
    const int tmp = (int)(cid / u.nc2);
    const int c1 = tmp % (int)u.nc1;
    const int c0 = tmp / (int)u.nc1;
    const float3 pi = pq_i.xyz;
    const uint ex_s = excl_ptr[i];
    const uint ex_e = excl_ptr[i + 1u];
    uint out_idx = row_ptr[i];

    for (int d0 = -1; d0 <= 1; ++d0) {
        int n0 = c0 + d0;
        if (n0 < 0) n0 += (int)u.nc0;
        else if (n0 >= (int)u.nc0) n0 -= (int)u.nc0;
        for (int d1 = -1; d1 <= 1; ++d1) {
            int n1 = c1 + d1;
            if (n1 < 0) n1 += (int)u.nc1;
            else if (n1 >= (int)u.nc1) n1 -= (int)u.nc1;
            for (int d2 = -1; d2 <= 1; ++d2) {
                int n2 = c2 + d2;
                if (n2 < 0) n2 += (int)u.nc2;
                else if (n2 >= (int)u.nc2) n2 -= (int)u.nc2;
                const uint ncid = (uint)((n0 * (int)u.nc1 + n1) * (int)u.nc2 + n2);
                const uint s = cell_offsets[ncid];
                const uint e = cell_offsets[ncid + 1u];
                for (uint p = s; p < e; ++p) {
                    const float4 cp = cell_pos[p];
                    const uint j = as_type<uint>(cp.w);
                    if (j <= i) continue;
                    const float3 dr = mic_disp(pi - cp.xyz, u.box);
                    if (dot(dr, dr) < u.rlist_guard2) {
                        if (!is_excluded_bsearch(excl_adj, ex_s, ex_e, j)) {
                            if (out_idx < col_cap) {
                                col_idx[out_idx++] = j;
                            }
                        }
                    }
                }
            }
        }
    }
}

kernel void biomol_nl_allpairs_count_kernel(
    device const uint*   nl_state [[buffer(0)]],
    device const float4* pos_q    [[buffer(1)]],
    device const uint*   excl_ptr [[buffer(2)]],
    device const uint*   excl_adj [[buffer(3)]],
    device uint*         deg      [[buffer(4)]],
    constant NlUniforms& u        [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (nl_state[0] == 0u) return;
    if (i >= u.n_atoms) return;
    const float3 pi = pos_q[i].xyz;
    const uint ex_s = excl_ptr[i];
    const uint ex_e = excl_ptr[i + 1u];
    uint cnt = 0u;
    for (uint j = i + 1u; j < u.n_atoms; ++j) {
        const float3 dr = mic_disp(pi - pos_q[j].xyz, u.box);
        if (dot(dr, dr) < u.rlist_guard2) {
            if (!is_excluded_bsearch(excl_adj, ex_s, ex_e, j)) {
                ++cnt;
            }
        }
    }
    deg[i] = cnt;
}

kernel void biomol_nl_allpairs_fill_kernel(
    device const uint*   nl_state [[buffer(0)]],
    device const float4* pos_q    [[buffer(1)]],
    device float4*       ref_pos  [[buffer(2)]],
    device const uint*   excl_ptr [[buffer(3)]],
    device const uint*   excl_adj [[buffer(4)]],
    device const uint*   row_ptr  [[buffer(5)]],
    device uint*         col_idx  [[buffer(6)]],
    constant NlUniforms& u        [[buffer(7)]],
    uint i [[thread_position_in_grid]])
{
    if (nl_state[0] == 0u) return;
    if (i >= u.n_atoms) return;
    const float4 pq_i = pos_q[i];
    ref_pos[i] = pq_i;
    if (nl_state[1] != 0u) return;

    const uint col_cap = nl_state[3];
    const float3 pi = pq_i.xyz;
    const uint ex_s = excl_ptr[i];
    const uint ex_e = excl_ptr[i + 1u];
    uint out_idx = row_ptr[i];
    for (uint j = i + 1u; j < u.n_atoms; ++j) {
        const float3 dr = mic_disp(pi - pos_q[j].xyz, u.box);
        if (dot(dr, dr) < u.rlist_guard2) {
            if (!is_excluded_bsearch(excl_adj, ex_s, ex_e, j)) {
                if (out_idx < col_cap) {
                    col_idx[out_idx++] = j;
                }
            }
        }
    }
}

kernel void biomol_nl_mark_clean_kernel(
    device uint* nl_state [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0u && nl_state[0] != 0u && nl_state[1] == 0u) {
        nl_state[0] = 0u;
    }
}

inline uint bitrev_u32(uint x, uint log2_n) {
    uint r = 0u;
    for (uint b = 0u; b < log2_n; ++b) {
        r = (r << 1u) | (x & 1u);
        x >>= 1u;
    }
    return r;
}

kernel void biomol_fft1d_axis_kernel(
    device float*            q_re [[buffer(0)]],
    device float*            q_im [[buffer(1)]],
    constant Fft1dUniforms&  u    [[buffer(2)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    threadgroup float2 sdata[256];
    const uint outer = tg_id / u.inner_stride;
    const uint rem   = tg_id - outer * u.inner_stride;
    const uint base  = outer * (u.L * u.inner_stride) + rem;
    const uint idx   = base + tid * u.inner_stride;

    const uint rev = bitrev_u32(tid, u.log2_L);
    sdata[rev] = float2(q_re[idx], q_im[idx]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 1u; s <= u.log2_L; ++s) {
        const uint m = 1u << s;
        const uint half_m = m >> 1u;
        if (tid < (u.L >> 1u)) {
            const uint k = tid & (half_m - 1u);
            const uint j = ((tid >> (s - 1u)) << s) + k;
            const float angle = u.dir * 6.2831853071795864769f * (float)k / (float)m;
            float c_ang;
            const float s_ang = sincos(angle, c_ang);
            const float2 u_val = sdata[j];
            const float2 t_raw = sdata[j + half_m];
            const float2 t = float2(c_ang * t_raw.x - s_ang * t_raw.y,
                                    c_ang * t_raw.y + s_ang * t_raw.x);
            sdata[j]          = u_val + t;
            sdata[j + half_m] = u_val - t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float2 out_val = sdata[tid];
    q_re[idx] = out_val.x;
    q_im[idx] = out_val.y;
}
)";

struct BiomolMetalContext {
    std::mutex init_mtx;
    bool initialized = false;
    bool available = false;

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLBuffer> dummy_buf = nil;

    id<MTLComputePipelineState> pso_bonds = nil;
    id<MTLComputePipelineState> pso_angles = nil;
    id<MTLComputePipelineState> pso_torsions = nil;
    id<MTLComputePipelineState> pso_pairs14 = nil;
    id<MTLComputePipelineState> pso_settle_pos = nil;
    id<MTLComputePipelineState> pso_settle_vel = nil;
    id<MTLComputePipelineState> pso_lincs_setup = nil;
    id<MTLComputePipelineState> pso_lincs_clear = nil;
    id<MTLComputePipelineState> pso_lincs_scatter = nil;
    id<MTLComputePipelineState> pso_lincs_gather = nil;
    id<MTLComputePipelineState> pso_lincs_apply = nil;
    id<MTLComputePipelineState> pso_pme_clear = nil;
    id<MTLComputePipelineState> pso_pme_spread = nil;
    id<MTLComputePipelineState> pso_pme_kspace = nil;
    id<MTLComputePipelineState> pso_pme_gather = nil;
    id<MTLComputePipelineState> pso_pme_direct = nil;
    id<MTLComputePipelineState> pso_pme_excl = nil;
    id<MTLComputePipelineState> pso_alchem_lj_csr = nil;
    id<MTLComputePipelineState> pso_alchem_lj_excl = nil;
    id<MTLComputePipelineState> pso_verlet_kd = nil;
    id<MTLComputePipelineState> pso_zero_forces = nil;
    id<MTLComputePipelineState> pso_verlet_kd_posq = nil;
    id<MTLComputePipelineState> pso_rattle_vel_fix = nil;
    id<MTLComputePipelineState> pso_settle_pos_res = nil;
    id<MTLComputePipelineState> pso_settle_vel_res = nil;
    id<MTLComputePipelineState> pso_nl_check_drift = nil;
    id<MTLComputePipelineState> pso_nl_clear_cells = nil;
    id<MTLComputePipelineState> pso_nl_cell_count = nil;
    id<MTLComputePipelineState> pso_scan_local = nil;
    id<MTLComputePipelineState> pso_scan_spine = nil;
    id<MTLComputePipelineState> pso_scan_add = nil;
    id<MTLComputePipelineState> pso_nl_cell_scatter = nil;
    id<MTLComputePipelineState> pso_nl_count = nil;
    id<MTLComputePipelineState> pso_nl_fill = nil;
    id<MTLComputePipelineState> pso_nl_allpairs_count = nil;
    id<MTLComputePipelineState> pso_nl_allpairs_fill = nil;
    id<MTLComputePipelineState> pso_nl_mark_clean = nil;
    id<MTLComputePipelineState> pso_fft1d_axis = nil;

    // Reusable shared scratch buffers for stateless constraint & integrator APIs
    std::mutex scratch_mtx;
    id<MTLBuffer> settle_in_buf = nil, settle_out_buf = nil;
    size_t settle_cap_bytes = 0;

    id<MTLBuffer> lincs_pos_ref = nil, lincs_pos = nil, lincs_vel = nil, lincs_invm = nil;
    id<MTLBuffer> lincs_atom_tmp = nil;
    size_t lincs_atom_cap = 0;
    id<MTLBuffer> lincs_cons = nil, lincs_bdir = nil, lincs_rhs = nil, lincs_w = nil, lincs_v = nil;
    size_t lincs_cons_cap = 0;

    id<MTLBuffer> kd_pos = nil, kd_vel = nil, kd_f = nil, kd_invm = nil;
    size_t kd_atom_cap = 0;

    bool ensure_init() {
        std::lock_guard<std::mutex> lk(init_mtx);
        if (initialized) return available;
        initialized = true;

        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) {
                available = false;
                return false;
            }
            queue = [device newCommandQueue];
            if (!queue) {
                available = false;
                return false;
            }

            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:BIOMOL_METAL_SHADER_SOURCE];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 13.0, *)) {
                [opts setLanguageVersion:MTLLanguageVersion3_0];
            }
            library = [device newLibraryWithSource:src options:opts error:&err];
            [opts release];
            if (!library) {
                NSLog(@"trium_gpu_biomol_metal: shader compile failed: %@", err);
                available = false;
                return false;
            }

            auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
                id<MTLFunction> fn = [library newFunctionWithName:name];
                if (!fn) {
                    NSLog(@"trium_gpu_biomol_metal: missing function %@", name);
                    return nil;
                }
                NSError* perr = nil;
                id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&perr];
                [fn release];
                if (!pso) {
                    NSLog(@"trium_gpu_biomol_metal: pipeline failed for %@: %@", name, perr);
                }
                return pso;
            };

            pso_bonds         = make_pso(@"biomol_bonds_kernel");
            pso_angles        = make_pso(@"biomol_angles_kernel");
            pso_torsions      = make_pso(@"biomol_torsions_kernel");
            pso_pairs14       = make_pso(@"biomol_pairs14_kernel");
            pso_settle_pos    = make_pso(@"biomol_settle_positions_kernel");
            pso_settle_vel    = make_pso(@"biomol_settle_velocities_kernel");
            pso_lincs_setup   = make_pso(@"biomol_lincs_setup_kernel");
            pso_lincs_clear   = make_pso(@"biomol_lincs_clear_atom_tmp");
            pso_lincs_scatter = make_pso(@"biomol_lincs_scatter_kernel");
            pso_lincs_gather  = make_pso(@"biomol_lincs_gather_kernel");
            pso_lincs_apply   = make_pso(@"biomol_lincs_apply_atom_kernel");
            pso_pme_clear     = make_pso(@"biomol_pme_clear_grid");
            pso_pme_spread    = make_pso(@"biomol_pme_spread_kernel");
            pso_pme_kspace    = make_pso(@"biomol_pme_kspace_kernel");
            pso_pme_gather    = make_pso(@"biomol_pme_gather_kernel");
            pso_pme_direct    = make_pso(@"biomol_pme_direct_csr_kernel");
            pso_pme_excl      = make_pso(@"biomol_pme_excl_kernel");
            pso_alchem_lj_csr = make_pso(@"biomol_alchem_lj_csr_kernel");
            pso_alchem_lj_excl= make_pso(@"biomol_alchem_lj_excl_kernel");
            pso_verlet_kd     = make_pso(@"biomol_verlet_kd_kernel");
            pso_zero_forces   = make_pso(@"biomol_zero_forces_kernel");
            pso_verlet_kd_posq= make_pso(@"biomol_verlet_kd_posq_kernel");
            pso_rattle_vel_fix= make_pso(@"biomol_rattle_vel_fix_kernel");
            pso_settle_pos_res= make_pso(@"biomol_settle_positions_res_kernel");
            pso_settle_vel_res= make_pso(@"biomol_settle_velocities_res_kernel");
            pso_nl_check_drift= make_pso(@"biomol_nl_check_drift_kernel");
            pso_nl_clear_cells= make_pso(@"biomol_nl_clear_cells_kernel");
            pso_nl_cell_count = make_pso(@"biomol_nl_cell_count_kernel");
            pso_scan_local    = make_pso(@"biomol_scan_local_u32");
            pso_scan_spine    = make_pso(@"biomol_scan_spine_u32");
            pso_scan_add      = make_pso(@"biomol_scan_add_u32");
            pso_nl_cell_scatter= make_pso(@"biomol_nl_cell_scatter_kernel");
            pso_nl_count      = make_pso(@"biomol_nl_count_kernel");
            pso_nl_fill       = make_pso(@"biomol_nl_fill_kernel");
            pso_nl_allpairs_count = make_pso(@"biomol_nl_allpairs_count_kernel");
            pso_nl_allpairs_fill  = make_pso(@"biomol_nl_allpairs_fill_kernel");
            pso_nl_mark_clean = make_pso(@"biomol_nl_mark_clean_kernel");
            pso_fft1d_axis    = make_pso(@"biomol_fft1d_axis_kernel");

            dummy_buf = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];

            available = pso_bonds && pso_angles && pso_torsions && pso_pairs14 &&
                        pso_settle_pos && pso_settle_vel &&
                        pso_lincs_setup && pso_lincs_clear && pso_lincs_scatter && pso_lincs_gather && pso_lincs_apply &&
                        pso_pme_clear && pso_pme_spread && pso_pme_kspace && pso_pme_gather && pso_pme_direct && pso_pme_excl &&
                        pso_alchem_lj_csr && pso_alchem_lj_excl && pso_verlet_kd &&
                        pso_zero_forces && pso_verlet_kd_posq && pso_rattle_vel_fix &&
                        pso_settle_pos_res && pso_settle_vel_res &&
                        pso_nl_check_drift && pso_nl_clear_cells && pso_nl_cell_count &&
                        pso_scan_local && pso_scan_spine && pso_scan_add &&
                        pso_nl_cell_scatter && pso_nl_count && pso_nl_fill &&
                        pso_nl_allpairs_count && pso_nl_allpairs_fill && pso_nl_mark_clean &&
                        pso_fft1d_axis && dummy_buf;
            return available;
        }
    }
};

BiomolMetalContext& get_ctx() {
    static BiomolMetalContext ctx;
    return ctx;
}

id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes) {
    return [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
}

void ensure_buf(id<MTLDevice> dev, id<MTLBuffer>& buf, size_t& cap, size_t needed) {
    if (!buf || cap < needed) {
        if (buf) [buf release];
        cap = std::max<size_t>(needed, 64);
        buf = alloc_shared(dev, cap);
    }
}

struct HostBoxInfo {
    bool has_box = false;
    bool is_triclinic = false;
    double H[9]{};
    double Hinv[9]{};
    double volume = 0.0;
    double widths[3]{};
    BoxUniforms gpu{};
};

HostBoxInfo parse_box_col9(const double* box_col9) {
    HostBoxInfo info;
    if (!box_col9) return info;
    info.has_box = true;
    for (int k = 0; k < 9; ++k) info.H[k] = box_col9[k];

    const double off_max = std::max({
        std::abs(info.H[1]), std::abs(info.H[2]),
        std::abs(info.H[3]), std::abs(info.H[5]),
        std::abs(info.H[6]), std::abs(info.H[7])
    });
    info.is_triclinic = (off_max > 1e-12);

    // Columns a, b, c
    const double ax = info.H[0], ay = info.H[1], az = info.H[2];
    const double bx = info.H[3], by = info.H[4], bz = info.H[5];
    const double cx = info.H[6], cy = info.H[7], cz = info.H[8];

    const double bcx = by * cz - bz * cy;
    const double bcy = bz * cx - bx * cz;
    const double bcz = bx * cy - by * cx;

    const double cax = cy * az - cz * ay;
    const double cay = cz * ax - cx * az;
    const double caz = cx * ay - cy * ax;

    const double abx = ay * bz - az * by;
    const double aby = az * bx - ax * bz;
    const double abz = ax * by - ay * bx;

    const double det = ax * bcx + ay * bcy + az * bcz;
    info.volume = std::abs(det);
    if (info.volume > 1e-30) {
        const double inv_det = 1.0 / det;
        // Hinv rows are (b x c)/det, (c x a)/det, (a x b)/det; stored column-major
        info.Hinv[0] = bcx * inv_det; info.Hinv[3] = bcy * inv_det; info.Hinv[6] = bcz * inv_det;
        info.Hinv[1] = cax * inv_det; info.Hinv[4] = cay * inv_det; info.Hinv[7] = caz * inv_det;
        info.Hinv[2] = abx * inv_det; info.Hinv[5] = aby * inv_det; info.Hinv[8] = abz * inv_det;

        info.widths[0] = info.volume / std::max(1e-30, std::sqrt(bcx * bcx + bcy * bcy + bcz * bcz));
        info.widths[1] = info.volume / std::max(1e-30, std::sqrt(cax * cax + cay * cay + caz * caz));
        info.widths[2] = info.volume / std::max(1e-30, std::sqrt(abx * abx + aby * aby + abz * abz));
    }

    info.gpu.has_box = 1u;
    info.gpu.is_triclinic = info.is_triclinic ? 1u : 0u;
    info.gpu.L0 = static_cast<float>(info.H[0]);
    info.gpu.L1 = static_cast<float>(info.H[4]);
    info.gpu.L2 = static_cast<float>(info.H[8]);
    info.gpu.inv_L0 = (info.H[0] != 0.0) ? static_cast<float>(1.0 / info.H[0]) : 0.0f;
    info.gpu.inv_L1 = (info.H[4] != 0.0) ? static_cast<float>(1.0 / info.H[4]) : 0.0f;
    info.gpu.inv_L2 = (info.H[8] != 0.0) ? static_cast<float>(1.0 / info.H[8]) : 0.0f;
    for (int k = 0; k < 9; ++k) {
        info.gpu.H[k] = static_cast<float>(info.H[k]);
        info.gpu.Hinv[k] = static_cast<float>(info.Hinv[k]);
    }
    return info;
}

inline void mic_disp_host(double dx0, double dy0, double dz0, const HostBoxInfo& box, double& dx, double& dy, double& dz) {
    dx = dx0; dy = dy0; dz = dz0;
    if (!box.has_box) return;
    if (!box.is_triclinic) {
        dx -= box.H[0] * std::nearbyint(dx0 / box.H[0]);
        dy -= box.H[4] * std::nearbyint(dy0 / box.H[4]);
        dz -= box.H[8] * std::nearbyint(dz0 / box.H[8]);
        return;
    }
    const double f0 = box.Hinv[0] * dx0 + box.Hinv[3] * dy0 + box.Hinv[6] * dz0;
    const double f1 = box.Hinv[1] * dx0 + box.Hinv[4] * dy0 + box.Hinv[7] * dz0;
    const double f2 = box.Hinv[2] * dx0 + box.Hinv[5] * dy0 + box.Hinv[8] * dz0;
    const double n0 = std::nearbyint(f0);
    const double n1 = std::nearbyint(f1);
    const double n2 = std::nearbyint(f2);
    double bx = dx0 - (box.H[0] * n0 + box.H[3] * n1 + box.H[6] * n2);
    double by = dy0 - (box.H[1] * n0 + box.H[4] * n1 + box.H[7] * n2);
    double bz = dz0 - (box.H[2] * n0 + box.H[5] * n1 + box.H[8] * n2);
    double b2 = bx * bx + by * by + bz * bz;
    for (int da = -1; da <= 1; ++da) {
        for (int db = -1; db <= 1; ++db) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (da == 0 && db == 0 && dc == 0) continue;
                const double na = n0 + da, nb = n1 + db, nc = n2 + dc;
                const double rx = dx0 - (box.H[0] * na + box.H[3] * nb + box.H[6] * nc);
                const double ry = dy0 - (box.H[1] * na + box.H[4] * nb + box.H[7] * nc);
                const double rz = dz0 - (box.H[2] * na + box.H[5] * nb + box.H[8] * nc);
                const double r2c = rx * rx + ry * ry + rz * rz;
                if (r2c < b2) {
                    b2 = r2c; bx = rx; by = ry; bz = rz;
                }
            }
        }
    }
    dx = bx; dy = by; dz = bz;
}

inline size_t num_groups_for(size_t n) {
    return (n + TG_SIZE - 1) / TG_SIZE;
}

inline double sum_partials_fp64(id<MTLBuffer> buf, size_t n_groups) {
    if (!buf || n_groups == 0) return 0.0;
    const float* p = static_cast<const float*>([buf contents]);
    double s = 0.0;
    for (size_t i = 0; i < n_groups; ++i) s += static_cast<double>(p[i]);
    return s;
}

// =============================================================================
// 1. Bonded Plan Struct
// =============================================================================

struct BiomolBondedPlan {
    size_t n_atoms = 0;
    size_t n_bonds = 0, n_angles = 0, n_torsions = 0, n_pairs14 = 0;
    std::mutex eval_mtx;

    id<MTLBuffer> buf_pos = nil;
    id<MTLBuffer> buf_forces = nil;
    id<MTLBuffer> buf_bond_ij = nil, buf_bond_kr0 = nil, buf_u_bond = nil;
    id<MTLBuffer> buf_ang_ijk = nil, buf_ang_kt0 = nil, buf_u_ang = nil;
    id<MTLBuffer> buf_tor_ijkl = nil, buf_tor_par = nil, buf_u_tor = nil;
    id<MTLBuffer> buf_p14_ij = nil, buf_p14_par = nil, buf_u_p14 = nil;

    size_t ng_bond = 0, ng_ang = 0, ng_tor = 0, ng_p14 = 0;

    ~BiomolBondedPlan() {
        @autoreleasepool {
            if (buf_pos) [buf_pos release];
            if (buf_forces) [buf_forces release];
            if (buf_bond_ij) [buf_bond_ij release];
            if (buf_bond_kr0) [buf_bond_kr0 release];
            if (buf_u_bond) [buf_u_bond release];
            if (buf_ang_ijk) [buf_ang_ijk release];
            if (buf_ang_kt0) [buf_ang_kt0 release];
            if (buf_u_ang) [buf_u_ang release];
            if (buf_tor_ijkl) [buf_tor_ijkl release];
            if (buf_tor_par) [buf_tor_par release];
            if (buf_u_tor) [buf_u_tor release];
            if (buf_p14_ij) [buf_p14_ij release];
            if (buf_p14_par) [buf_p14_par release];
            if (buf_u_p14) [buf_u_p14 release];
        }
    }
};

// =============================================================================
// 3. PME Plan Struct (Zero-copy Accelerate vDSP 3D FFT + O(N) Linked-Cell CSR)
// =============================================================================

inline uint32_t next_pow2_min4(int32_t n) {
    uint32_t v = (n < 4) ? 4u : static_cast<uint32_t>(n);
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v++;
    return v;
}

inline uint32_t ilog2_pow2(uint32_t n) {
    uint32_t l = 0;
    while ((1u << l) < n) ++l;
    return l;
}

struct BiomolPmePlan {
    size_t n_atoms = 0;
    double rcut = 0.9;
    double alpha = 0.35;
    double skin = 0.18;
    uint32_t nx = 32, ny = 32, nz = 32;
    uint32_t log2_nx = 5, log2_ny = 5, log2_nz = 5;
    size_t ngrid = 32768;
    FFTSetup fft_setup = nullptr;

    std::vector<double> charges;
    std::vector<double> sigma;
    std::vector<double> epsilon;
    std::vector<ExclPairRecord> excl_records;
    // Per-atom sorted exclusions for O(1) lookup during CSR neighbor-list build (storing j > i)
    std::vector<uint32_t> excl_ptr;
    std::vector<uint32_t> excl_adj_j;

    // Neighbor list & drift tracking
    std::vector<double> ref_pos;
    HostBoxInfo cached_box;
    bool list_valid = false;
    std::vector<uint32_t> csr_row_ptr;
    std::vector<uint32_t> csr_col_idx;
    bool use_all_pairs = false;

    // Reusable cell-list scratch
    std::vector<int32_t> atom_cell;
    std::vector<uint32_t> cell_counts;
    std::vector<uint32_t> cell_offsets;
    std::vector<uint32_t> cell_atoms;
    std::vector<double> wrapped_pos;

    std::mutex eval_mtx;

    // Metal shared buffers
    id<MTLBuffer> buf_pos_q = nil;      // Float4[n_atoms]
    id<MTLBuffer> buf_sig_eps = nil;    // Float2[n_atoms]
    id<MTLBuffer> buf_forces = nil;     // float[3 * n_atoms]
    id<MTLBuffer> buf_chg_grad = nil;   // float[n_atoms] (potential phi_i)
    id<MTLBuffer> buf_grid_re = nil;    // float[ngrid] (shared with vDSP & GPU FFT)
    id<MTLBuffer> buf_grid_im = nil;    // float[ngrid] (shared with vDSP & GPU FFT)
    id<MTLBuffer> buf_row_ptr = nil;    // uint32_t[n_atoms + 1]
    id<MTLBuffer> buf_col_idx = nil;    // uint32_t[cap]
    size_t col_idx_cap = 0;
    size_t col_idx_elems = 0;
    id<MTLBuffer> buf_excl = nil;       // ExclPairRecord[n_excl]
    id<MTLBuffer> buf_u_kspace = nil;
    id<MTLBuffer> buf_u_lj = nil;
    id<MTLBuffer> buf_u_coul = nil;
    id<MTLBuffer> buf_u_excl_lj = nil;
    id<MTLBuffer> buf_u_excl_coul = nil;

    // GPU neighbor-list buffers
    id<MTLBuffer> buf_excl_ptr = nil;     // uint32_t[n_atoms + 1]
    id<MTLBuffer> buf_excl_adj = nil;     // uint32_t[max(excl_nnz, 1)]
    id<MTLBuffer> buf_nl_state = nil;     // uint32_t[4]: [0]=needs_rebuild, [1]=overflow, [2]=total_nnz, [3]=col_cap
    id<MTLBuffer> buf_ref_pos = nil;      // Float4[n_atoms]
    id<MTLBuffer> buf_atom_cell = nil;    // uint32_t[n_atoms]
    id<MTLBuffer> buf_deg = nil;          // uint32_t[n_atoms]
    id<MTLBuffer> buf_scan_spine = nil;   // uint32_t[257]
    id<MTLBuffer> buf_cell_atoms = nil;   // uint32_t[n_atoms]
    id<MTLBuffer> buf_cell_pos = nil;     // Float4[n_atoms]
    id<MTLBuffer> buf_cell_counts = nil;  // uint32_t[ncell + 1]
    id<MTLBuffer> buf_cell_offsets = nil; // uint32_t[ncell + 1]
    id<MTLBuffer> buf_cell_cursors = nil; // uint32_t[ncell + 1]
    size_t cell_cap_bytes = 0;

    // Resident MD batch buffers (allocated lazily on first md_batch_run)
    bool do_coul_default = true;
    bool do_lj_default = true;
    id<MTLBuffer> buf_vel_invm = nil;       // Float4[n_atoms] (vx, vy, vz, inv_mass)
    id<MTLBuffer> buf_pos_ref_step = nil;   // Float4[n_atoms]
    id<MTLBuffer> buf_pos_uncons = nil;     // Float4[n_atoms]
    id<MTLBuffer> buf_md_invm = nil;        // float[n_atoms]
    id<MTLBuffer> buf_settle_triples = nil; // int32_t[3 * n_waters]
    size_t md_waters_cap = 0;
    id<MTLBuffer> buf_md_lincs_cons = nil;
    id<MTLBuffer> buf_md_lincs_bdir = nil;
    id<MTLBuffer> buf_md_lincs_rhs = nil;
    id<MTLBuffer> buf_md_lincs_w = nil;
    id<MTLBuffer> buf_md_lincs_v = nil;
    id<MTLBuffer> buf_md_lincs_atom_tmp = nil;
    size_t md_lincs_cap = 0;

    // Alchemical scratch buffers (allocated lazily on first alchemical_eval)
    id<MTLBuffer> buf_lig_mask = nil;   // int32_t[n_atoms]
    id<MTLBuffer> buf_alch_ulj = nil;
    id<MTLBuffer> buf_alch_dulj = nil;
    id<MTLBuffer> buf_alch_excl_ulj = nil;
    id<MTLBuffer> buf_alch_excl_dulj = nil;
    std::vector<float> tmp_forces_f;
    std::vector<float> tmp_forces2_f;
    std::vector<float> tmp_phi_f;

    ~BiomolPmePlan() {
        if (fft_setup) vDSP_destroy_fftsetup(fft_setup);
        @autoreleasepool {
            if (buf_pos_q) [buf_pos_q release];
            if (buf_sig_eps) [buf_sig_eps release];
            if (buf_forces) [buf_forces release];
            if (buf_chg_grad) [buf_chg_grad release];
            if (buf_grid_re) [buf_grid_re release];
            if (buf_grid_im) [buf_grid_im release];
            if (buf_row_ptr) [buf_row_ptr release];
            if (buf_col_idx) [buf_col_idx release];
            if (buf_excl) [buf_excl release];
            if (buf_u_kspace) [buf_u_kspace release];
            if (buf_u_lj) [buf_u_lj release];
            if (buf_u_coul) [buf_u_coul release];
            if (buf_u_excl_lj) [buf_u_excl_lj release];
            if (buf_u_excl_coul) [buf_u_excl_coul release];
            if (buf_excl_ptr) [buf_excl_ptr release];
            if (buf_excl_adj) [buf_excl_adj release];
            if (buf_nl_state) [buf_nl_state release];
            if (buf_ref_pos) [buf_ref_pos release];
            if (buf_atom_cell) [buf_atom_cell release];
            if (buf_deg) [buf_deg release];
            if (buf_scan_spine) [buf_scan_spine release];
            if (buf_cell_atoms) [buf_cell_atoms release];
            if (buf_cell_pos) [buf_cell_pos release];
            if (buf_cell_counts) [buf_cell_counts release];
            if (buf_cell_offsets) [buf_cell_offsets release];
            if (buf_cell_cursors) [buf_cell_cursors release];
            if (buf_vel_invm) [buf_vel_invm release];
            if (buf_pos_ref_step) [buf_pos_ref_step release];
            if (buf_pos_uncons) [buf_pos_uncons release];
            if (buf_md_invm) [buf_md_invm release];
            if (buf_settle_triples) [buf_settle_triples release];
            if (buf_md_lincs_cons) [buf_md_lincs_cons release];
            if (buf_md_lincs_bdir) [buf_md_lincs_bdir release];
            if (buf_md_lincs_rhs) [buf_md_lincs_rhs release];
            if (buf_md_lincs_w) [buf_md_lincs_w release];
            if (buf_md_lincs_v) [buf_md_lincs_v release];
            if (buf_md_lincs_atom_tmp) [buf_md_lincs_atom_tmp release];
            if (buf_lig_mask) [buf_lig_mask release];
            if (buf_alch_ulj) [buf_alch_ulj release];
            if (buf_alch_dulj) [buf_alch_dulj release];
            if (buf_alch_excl_ulj) [buf_alch_excl_ulj release];
            if (buf_alch_excl_dulj) [buf_alch_excl_dulj release];
        }
    }

    void vdsp_fft3d(FFTDirection dir) {
        float* rp = static_cast<float*>([buf_grid_re contents]);
        float* ip = static_cast<float*>([buf_grid_im contents]);
        const size_t plane = static_cast<size_t>(ny) * static_cast<size_t>(nz);
        DSPSplitComplex full{rp, ip};
        // Z axis: nx*ny signals of length nz, element stride 1, signal stride nz
        vDSP_fftm_zip(fft_setup, &full, 1, static_cast<vDSP_Stride>(nz), log2_nz, static_cast<vDSP_Length>(nx) * ny, dir);
        // Y axis: per X-plane, nz signals of length ny, element stride nz, signal stride 1
        for (uint32_t ix = 0; ix < nx; ++ix) {
            DSPSplitComplex slice{rp + ix * plane, ip + ix * plane};
            vDSP_fftm_zip(fft_setup, &slice, static_cast<vDSP_Stride>(nz), 1, log2_ny, nz, dir);
        }
        // X axis: ny*nz signals of length nx, element stride ny*nz, signal stride 1
        vDSP_fftm_zip(fft_setup, &full, static_cast<vDSP_Stride>(plane), 1, log2_nx, plane, dir);
    }

    bool is_excluded_pair(uint32_t lo, uint32_t hi) const {
        const uint32_t s = excl_ptr[lo];
        const uint32_t e = excl_ptr[lo + 1];
        for (uint32_t p = s; p < e; ++p) {
            const uint32_t v = excl_adj_j[p];
            if (v == hi) return true;
            if (v > hi) break;
        }
        return false;
    }

    void ensure_cell_buffers(id<MTLDevice> dev, uint32_t ncell) {
        const size_t needed = static_cast<size_t>(ncell + 1u) * sizeof(uint32_t);
        if (!buf_cell_counts || cell_cap_bytes < needed) {
            if (buf_cell_counts) [buf_cell_counts release];
            if (buf_cell_offsets) [buf_cell_offsets release];
            if (buf_cell_cursors) [buf_cell_cursors release];
            cell_cap_bytes = std::max<size_t>(needed, 256);
            buf_cell_counts = alloc_shared(dev, cell_cap_bytes);
            buf_cell_offsets = alloc_shared(dev, cell_cap_bytes);
            buf_cell_cursors = alloc_shared(dev, cell_cap_bytes);
        }
    }

    void ensure_neighbor_list(id<MTLDevice> dev, const double* pos_xyz, const HostBoxInfo& box) {
        const double min_w = std::min({box.widths[0], box.widths[1], box.widths[2]});
        double eff_skin = std::min(0.28, 0.28 * rcut);
        if (rcut + eff_skin >= 0.49 * min_w) {
            eff_skin = std::max(0.0, 0.48 * min_w - rcut);
        }
        const double rlist = rcut + eff_skin;
        const double rlist2 = rlist * rlist;
        const double half_skin2 = (0.5 * eff_skin) * (0.5 * eff_skin);

        bool need_rebuild = !list_valid;
        if (!need_rebuild) {
            if (box.is_triclinic != cached_box.is_triclinic) {
                need_rebuild = true;
            } else {
                for (int k = 0; k < 9; ++k) {
                    if (std::abs(box.H[k] - cached_box.H[k]) > 1e-9) {
                        need_rebuild = true;
                        break;
                    }
                }
            }
        }
        if (!need_rebuild && eff_skin > 0.0) {
            for (size_t i = 0; i < n_atoms; ++i) {
                const double dx = pos_xyz[3 * i + 0] - ref_pos[3 * i + 0];
                const double dy = pos_xyz[3 * i + 1] - ref_pos[3 * i + 1];
                const double dz = pos_xyz[3 * i + 2] - ref_pos[3 * i + 2];
                if (dx * dx + dy * dy + dz * dz > half_skin2) {
                    need_rebuild = true;
                    break;
                }
            }
        } else if (!need_rebuild && eff_skin == 0.0) {
            need_rebuild = true;
        }

        if (!need_rebuild) return;

        skin = eff_skin;
        cached_box = box;
        std::copy(pos_xyz, pos_xyz + 3 * n_atoms, ref_pos.begin());
        list_valid = true;

        csr_row_ptr.assign(n_atoms + 1, 0u);
        if (n_atoms < 2) {
            uint32_t* rp = static_cast<uint32_t*>([buf_row_ptr contents]);
            std::memcpy(rp, csr_row_ptr.data(), (n_atoms + 1) * sizeof(uint32_t));
            return;
        }

        // Determine cell grid
        int nc0 = std::max(1, std::min(32, static_cast<int>(std::floor(box.widths[0] / rlist))));
        int nc1 = std::max(1, std::min(32, static_cast<int>(std::floor(box.widths[1] / rlist))));
        int nc2 = std::max(1, std::min(32, static_cast<int>(std::floor(box.widths[2] / rlist))));
        const bool can_use_cells = (nc0 >= 3 && nc1 >= 3 && nc2 >= 3 && n_atoms >= 128);

        if (can_use_cells) {
            const uint32_t ncell = static_cast<uint32_t>(nc0 * nc1 * nc2);
            atom_cell.resize(n_atoms);
            cell_counts.assign(ncell, 0u);
            wrapped_pos.resize(3 * n_atoms);

            for (size_t i = 0; i < n_atoms; ++i) {
                const double x = pos_xyz[3 * i + 0];
                const double y = pos_xyz[3 * i + 1];
                const double z = pos_xyz[3 * i + 2];
                double s0, s1, s2;
                if (!box.is_triclinic) {
                    s0 = x / box.H[0];
                    s1 = y / box.H[4];
                    s2 = z / box.H[8];
                } else {
                    s0 = box.Hinv[0] * x + box.Hinv[3] * y + box.Hinv[6] * z;
                    s1 = box.Hinv[1] * x + box.Hinv[4] * y + box.Hinv[7] * z;
                    s2 = box.Hinv[2] * x + box.Hinv[5] * y + box.Hinv[8] * z;
                }
                s0 -= std::floor(s0);
                s1 -= std::floor(s1);
                s2 -= std::floor(s2);
                int c0 = std::min(nc0 - 1, std::max(0, static_cast<int>(s0 * nc0)));
                int c1 = std::min(nc1 - 1, std::max(0, static_cast<int>(s1 * nc1)));
                int c2 = std::min(nc2 - 1, std::max(0, static_cast<int>(s2 * nc2)));
                int cid = (c0 * nc1 + c1) * nc2 + c2;
                atom_cell[i] = cid;
                cell_counts[cid]++;
                wrapped_pos[3 * i + 0] = x;
                wrapped_pos[3 * i + 1] = y;
                wrapped_pos[3 * i + 2] = z;
            }

            cell_offsets.resize(ncell + 1);
            uint32_t acc = 0;
            for (uint32_t c = 0; c < ncell; ++c) {
                cell_offsets[c] = acc;
                acc += cell_counts[c];
                cell_counts[c] = cell_offsets[c];
            }
            cell_offsets[ncell] = acc;
            cell_atoms.resize(n_atoms);
            for (size_t i = 0; i < n_atoms; ++i) {
                const uint32_t pos_idx = cell_counts[atom_cell[i]]++;
                cell_atoms[pos_idx] = static_cast<uint32_t>(i);
            }

            // Pass 1: parallel neighbor counts per atom i (only j > i)
            std::vector<uint32_t> deg(n_atoms, 0u);
            uint32_t* deg_p = deg.data();
            const int32_t* atom_cell_p = atom_cell.data();
            const double* wpos_p = wrapped_pos.data();
            const uint32_t* cell_off_p = cell_offsets.data();
            const uint32_t* cell_atoms_p = cell_atoms.data();
            const uint32_t* excl_ptr_p = excl_ptr.data();
            const uint32_t* excl_adj_p = excl_adj_j.data();
            auto is_excl = [&](uint32_t lo, uint32_t hi) -> bool {
                const uint32_t s = excl_ptr_p[lo];
                const uint32_t e = excl_ptr_p[lo + 1];
                for (uint32_t p = s; p < e; ++p) {
                    const uint32_t v = excl_adj_p[p];
                    if (v == hi) return true;
                    if (v > hi) break;
                }
                return false;
            };
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
            dispatch_apply(n_atoms, q, ^(size_t i) {
                const uint32_t ui = static_cast<uint32_t>(i);
                const int cid = atom_cell_p[i];
                const int c2 = cid % nc2;
                const int tmp = cid / nc2;
                const int c1 = tmp % nc1;
                const int c0 = tmp / nc1;
                const double xi = wpos_p[3 * i + 0];
                const double yi = wpos_p[3 * i + 1];
                const double zi = wpos_p[3 * i + 2];
                uint32_t cnt = 0;
                for (int d0 = -1; d0 <= 1; ++d0) {
                    int n0 = (c0 + d0 + nc0) % nc0;
                    for (int d1 = -1; d1 <= 1; ++d1) {
                        int n1 = (c1 + d1 + nc1) % nc1;
                        for (int d2 = -1; d2 <= 1; ++d2) {
                            int n2 = (c2 + d2 + nc2) % nc2;
                            const int ncid = (n0 * nc1 + n1) * nc2 + n2;
                            const uint32_t s = cell_off_p[ncid];
                            const uint32_t e = cell_off_p[ncid + 1];
                            for (uint32_t p = s; p < e; ++p) {
                                const uint32_t j = cell_atoms_p[p];
                                if (j <= ui) continue;
                                double dx, dy, dz;
                                mic_disp_host(xi - wpos_p[3 * j + 0],
                                              yi - wpos_p[3 * j + 1],
                                              zi - wpos_p[3 * j + 2],
                                              box, dx, dy, dz);
                                if (dx * dx + dy * dy + dz * dz < rlist2) {
                                    if (!is_excl(ui, j)) {
                                        ++cnt;
                                    }
                                }
                            }
                        }
                    }
                }
                deg_p[i] = cnt;
            });

            uint32_t total_nnz = 0;
            for (size_t i = 0; i < n_atoms; ++i) {
                csr_row_ptr[i] = total_nnz;
                total_nnz += deg[i];
            }
            csr_row_ptr[n_atoms] = total_nnz;

            ensure_buf(dev, buf_col_idx, col_idx_cap, std::max<size_t>(total_nnz, 1) * sizeof(uint32_t));
            col_idx_elems = col_idx_cap / sizeof(uint32_t);
            uint32_t* col_out = static_cast<uint32_t*>([buf_col_idx contents]);
            const uint32_t* row_ptr_p = csr_row_ptr.data();

            // Pass 2: parallel fill directly into shared Metal buffer
            dispatch_apply(n_atoms, q, ^(size_t i) {
                const uint32_t ui = static_cast<uint32_t>(i);
                const int cid = atom_cell_p[i];
                const int c2 = cid % nc2;
                const int tmp = cid / nc2;
                const int c1 = tmp % nc1;
                const int c0 = tmp / nc1;
                const double xi = wpos_p[3 * i + 0];
                const double yi = wpos_p[3 * i + 1];
                const double zi = wpos_p[3 * i + 2];
                uint32_t out_idx = row_ptr_p[i];
                for (int d0 = -1; d0 <= 1; ++d0) {
                    int n0 = (c0 + d0 + nc0) % nc0;
                    for (int d1 = -1; d1 <= 1; ++d1) {
                        int n1 = (c1 + d1 + nc1) % nc1;
                        for (int d2 = -1; d2 <= 1; ++d2) {
                            int n2 = (c2 + d2 + nc2) % nc2;
                            const int ncid = (n0 * nc1 + n1) * nc2 + n2;
                            const uint32_t s = cell_off_p[ncid];
                            const uint32_t e = cell_off_p[ncid + 1];
                            for (uint32_t p = s; p < e; ++p) {
                                const uint32_t j = cell_atoms_p[p];
                                if (j <= ui) continue;
                                double dx, dy, dz;
                                mic_disp_host(xi - wpos_p[3 * j + 0],
                                              yi - wpos_p[3 * j + 1],
                                              zi - wpos_p[3 * j + 2],
                                              box, dx, dy, dz);
                                if (dx * dx + dy * dy + dz * dz < rlist2) {
                                    if (!is_excl(ui, j)) {
                                        col_out[out_idx++] = j;
                                    }
                                }
                            }
                        }
                    }
                }
            });
        } else {
            // Small system or narrow box fallback: O(N^2) filtered by rlist2 & exclusions
            std::vector<uint32_t> tmp_cols;
            tmp_cols.reserve(n_atoms * 32);
            for (size_t i = 0; i < n_atoms; ++i) {
                csr_row_ptr[i] = static_cast<uint32_t>(tmp_cols.size());
                const double xi = pos_xyz[3 * i + 0];
                const double yi = pos_xyz[3 * i + 1];
                const double zi = pos_xyz[3 * i + 2];
                for (size_t j = i + 1; j < n_atoms; ++j) {
                    double dx, dy, dz;
                    mic_disp_host(xi - pos_xyz[3 * j + 0],
                                  yi - pos_xyz[3 * j + 1],
                                  zi - pos_xyz[3 * j + 2],
                                  box, dx, dy, dz);
                    if (dx * dx + dy * dy + dz * dz < rlist2) {
                        if (!is_excluded_pair(static_cast<uint32_t>(i), static_cast<uint32_t>(j))) {
                            tmp_cols.push_back(static_cast<uint32_t>(j));
                        }
                    }
                }
            }
            csr_row_ptr[n_atoms] = static_cast<uint32_t>(tmp_cols.size());
            ensure_buf(dev, buf_col_idx, col_idx_cap, std::max<size_t>(tmp_cols.size(), 1) * sizeof(uint32_t));
            col_idx_elems = col_idx_cap / sizeof(uint32_t);
            if (!tmp_cols.empty()) {
                std::memcpy([buf_col_idx contents], tmp_cols.data(), tmp_cols.size() * sizeof(uint32_t));
            }
        }

        std::memcpy([buf_row_ptr contents], csr_row_ptr.data(), (n_atoms + 1) * sizeof(uint32_t));
    }
};

inline bool boxes_differ(const HostBoxInfo& a, const HostBoxInfo& b) {
    if (a.is_triclinic != b.is_triclinic || !b.has_box) return true;
    for (int k = 0; k < 9; ++k) {
        if (std::abs(a.H[k] - b.H[k]) > 1e-9) return true;
    }
    return false;
}

static void encode_gpu_scan_u32(
    id<MTLComputeCommandEncoder> enc,
    BiomolMetalContext& ctx,
    BiomolPmePlan& plan,
    id<MTLBuffer> in_arr,
    id<MTLBuffer> out_arr,
    id<MTLBuffer> copy_arr,
    uint32_t n,
    bool has_copy,
    bool check_overflow
) {
    const uint32_t n_blocks = static_cast<uint32_t>(num_groups_for(n));
    const MTLSize tg = MTLSizeMake(TG_SIZE, 1, 1);
    ScanUniforms su{};
    su.n = n;
    su.n_blocks = n_blocks;
    su.has_copy = has_copy ? 1u : 0u;
    su.check_overflow = check_overflow ? 1u : 0u;

    [enc setComputePipelineState:ctx.pso_scan_local];
    [enc setBuffer:plan.buf_nl_state offset:0 atIndex:0];
    [enc setBuffer:in_arr offset:0 atIndex:1];
    [enc setBuffer:out_arr offset:0 atIndex:2];
    [enc setBuffer:plan.buf_scan_spine offset:0 atIndex:3];
    [enc setBytes:&su length:sizeof(su) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:tg];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:ctx.pso_scan_spine];
    [enc setBuffer:plan.buf_nl_state offset:0 atIndex:0];
    [enc setBuffer:plan.buf_scan_spine offset:0 atIndex:1];
    [enc setBytes:&su length:sizeof(su) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:ctx.pso_scan_add];
    [enc setBuffer:plan.buf_nl_state offset:0 atIndex:0];
    [enc setBuffer:out_arr offset:0 atIndex:1];
    [enc setBuffer:(has_copy && copy_arr) ? copy_arr : ctx.dummy_buf offset:0 atIndex:2];
    [enc setBuffer:plan.buf_scan_spine offset:0 atIndex:3];
    [enc setBytes:&su length:sizeof(su) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:tg];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void encode_gpu_nl_build(
    id<MTLComputeCommandEncoder> enc,
    BiomolMetalContext& ctx,
    BiomolPmePlan& plan,
    const NlUniforms& nlu,
    bool can_use_cells
) {
    const MTLSize tg = MTLSizeMake(TG_SIZE, 1, 1);
    const size_t ng_atoms = num_groups_for(nlu.n_atoms);

    [enc setComputePipelineState:ctx.pso_nl_check_drift];
    [enc setBuffer:plan.buf_pos_q offset:0 atIndex:0];
    [enc setBuffer:plan.buf_ref_pos offset:0 atIndex:1];
    [enc setBuffer:plan.buf_nl_state offset:0 atIndex:2];
    [enc setBytes:&nlu length:sizeof(nlu) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (can_use_cells) {
        const size_t ng_cells = num_groups_for(nlu.ncell);

        [enc setComputePipelineState:ctx.pso_nl_clear_cells];
        [enc setBuffer:plan.buf_nl_state offset:0 atIndex:0];
        [enc setBuffer:plan.buf_cell_counts offset:0 atIndex:1];
        [enc setBytes:&nlu length:sizeof(nlu) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(ng_cells, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:ctx.pso_nl_cell_count];
        [enc setBuffer:plan.buf_nl_state offset:0 atIndex:0];
        [enc setBuffer:plan.buf_pos_q offset:0 atIndex:1];
        [enc setBuffer:plan.buf_atom_cell offset:0 atIndex:2];
        [enc setBuffer:plan.buf_cell_counts offset:0 atIndex:3];
        [enc setBytes:&nlu length:sizeof(nlu) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_gpu_scan_u32(
            enc, ctx, plan,
            plan.buf_cell_counts, plan.buf_cell_offsets, plan.buf_cell_cursors,
            nlu.ncell, true, false
        );

        [enc setComputePipelineState:ctx.pso_nl_cell_scatter];
        [enc setBuffer:plan.buf_nl_state offset:0 atIndex:0];
        [enc setBuffer:plan.buf_pos_q offset:0 atIndex:1];
        [enc setBuffer:plan.buf_atom_cell offset:0 atIndex:2];
        [enc setBuffer:plan.buf_cell_cursors offset:0 atIndex:3];
        [enc setBuffer:plan.buf_cell_atoms offset:0 atIndex:4];
        [enc setBuffer:plan.buf_cell_pos offset:0 atIndex:5];
        [enc setBytes:&nlu length:sizeof(nlu) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:ctx.pso_nl_count];
        [enc setBuffer:plan.buf_nl_state offset:0 atIndex:0];
        [enc setBuffer:plan.buf_pos_q offset:0 atIndex:1];
        [enc setBuffer:plan.buf_atom_cell offset:0 atIndex:2];
        [enc setBuffer:plan.buf_cell_offsets offset:0 atIndex:3];
        [enc setBuffer:plan.buf_cell_pos offset:0 atIndex:4];
        [enc setBuffer:plan.buf_excl_ptr offset:0 atIndex:5];
        [enc setBuffer:plan.buf_excl_adj offset:0 atIndex:6];
        [enc setBuffer:plan.buf_deg offset:0 atIndex:7];
        [enc setBytes:&nlu length:sizeof(nlu) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_gpu_scan_u32(
            enc, ctx, plan,
            plan.buf_deg, plan.buf_row_ptr, nil,
            nlu.n_atoms, false, true
        );

        [enc setComputePipelineState:ctx.pso_nl_fill];
        [enc setBuffer:plan.buf_nl_state offset:0 atIndex:0];
        [enc setBuffer:plan.buf_pos_q offset:0 atIndex:1];
        [enc setBuffer:plan.buf_ref_pos offset:0 atIndex:2];
        [enc setBuffer:plan.buf_atom_cell offset:0 atIndex:3];
        [enc setBuffer:plan.buf_cell_offsets offset:0 atIndex:4];
        [enc setBuffer:plan.buf_cell_pos offset:0 atIndex:5];
        [enc setBuffer:plan.buf_excl_ptr offset:0 atIndex:6];
        [enc setBuffer:plan.buf_excl_adj offset:0 atIndex:7];
        [enc setBuffer:plan.buf_row_ptr offset:0 atIndex:8];
        [enc setBuffer:plan.buf_col_idx offset:0 atIndex:9];
        [enc setBytes:&nlu length:sizeof(nlu) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    } else {
        [enc setComputePipelineState:ctx.pso_nl_allpairs_count];
        [enc setBuffer:plan.buf_nl_state offset:0 atIndex:0];
        [enc setBuffer:plan.buf_pos_q offset:0 atIndex:1];
        [enc setBuffer:plan.buf_excl_ptr offset:0 atIndex:2];
        [enc setBuffer:plan.buf_excl_adj offset:0 atIndex:3];
        [enc setBuffer:plan.buf_deg offset:0 atIndex:4];
        [enc setBytes:&nlu length:sizeof(nlu) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_gpu_scan_u32(
            enc, ctx, plan,
            plan.buf_deg, plan.buf_row_ptr, nil,
            nlu.n_atoms, false, true
        );

        [enc setComputePipelineState:ctx.pso_nl_allpairs_fill];
        [enc setBuffer:plan.buf_nl_state offset:0 atIndex:0];
        [enc setBuffer:plan.buf_pos_q offset:0 atIndex:1];
        [enc setBuffer:plan.buf_ref_pos offset:0 atIndex:2];
        [enc setBuffer:plan.buf_excl_ptr offset:0 atIndex:3];
        [enc setBuffer:plan.buf_excl_adj offset:0 atIndex:4];
        [enc setBuffer:plan.buf_row_ptr offset:0 atIndex:5];
        [enc setBuffer:plan.buf_col_idx offset:0 atIndex:6];
        [enc setBytes:&nlu length:sizeof(nlu) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    [enc setComputePipelineState:ctx.pso_nl_mark_clean];
    [enc setBuffer:plan.buf_nl_state offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void encode_gpu_fft3d(
    id<MTLComputeCommandEncoder> enc,
    BiomolMetalContext& ctx,
    BiomolPmePlan& plan,
    float dir
) {
    Fft1dUniforms fu{};
    fu.dir = dir;

    // Z axis
    fu.L = plan.nz;
    fu.log2_L = plan.log2_nz;
    fu.inner_stride = 1u;
    [enc setComputePipelineState:ctx.pso_fft1d_axis];
    [enc setBuffer:plan.buf_grid_re offset:0 atIndex:0];
    [enc setBuffer:plan.buf_grid_im offset:0 atIndex:1];
    [enc setBytes:&fu length:sizeof(fu) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<size_t>(plan.nx) * plan.ny, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(plan.nz, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Y axis
    fu.L = plan.ny;
    fu.log2_L = plan.log2_ny;
    fu.inner_stride = plan.nz;
    [enc setComputePipelineState:ctx.pso_fft1d_axis];
    [enc setBuffer:plan.buf_grid_re offset:0 atIndex:0];
    [enc setBuffer:plan.buf_grid_im offset:0 atIndex:1];
    [enc setBytes:&fu length:sizeof(fu) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<size_t>(plan.nx) * plan.nz, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(plan.ny, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // X axis
    fu.L = plan.nx;
    fu.log2_L = plan.log2_nx;
    fu.inner_stride = plan.ny * plan.nz;
    [enc setComputePipelineState:ctx.pso_fft1d_axis];
    [enc setBuffer:plan.buf_grid_re offset:0 atIndex:0];
    [enc setBuffer:plan.buf_grid_im offset:0 atIndex:1];
    [enc setBytes:&fu length:sizeof(fu) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<size_t>(plan.ny) * plan.nz, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(plan.nx, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void encode_pme_gpu_forces(
    id<MTLComputeCommandEncoder> enc,
    BiomolMetalContext& ctx,
    BiomolPmePlan& plan,
    const PmeGridUniforms& gu,
    const PmeDirectUniforms& du,
    bool do_coul,
    bool need_chg_grad
) {
    const MTLSize tg = MTLSizeMake(TG_SIZE, 1, 1);
    const size_t ng_atoms = num_groups_for(plan.n_atoms);
    const size_t ng_grid  = num_groups_for(plan.ngrid);
    const size_t ng_excl  = plan.excl_records.empty() ? 0 : num_groups_for(plan.excl_records.size());

    if (do_coul) {
        [enc setComputePipelineState:ctx.pso_pme_clear];
        [enc setBuffer:plan.buf_grid_re offset:0 atIndex:0];
        [enc setBuffer:plan.buf_grid_im offset:0 atIndex:1];
        [enc setBytes:&gu length:sizeof(gu) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(ng_grid, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:ctx.pso_pme_spread];
        [enc setBuffer:plan.buf_pos_q offset:0 atIndex:0];
        [enc setBuffer:plan.buf_grid_re offset:0 atIndex:1];
        [enc setBytes:&gu length:sizeof(gu) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_gpu_fft3d(enc, ctx, plan, -1.0f);

        [enc setComputePipelineState:ctx.pso_pme_kspace];
        [enc setBuffer:plan.buf_grid_re offset:0 atIndex:0];
        [enc setBuffer:plan.buf_grid_im offset:0 atIndex:1];
        [enc setBuffer:plan.buf_u_kspace offset:0 atIndex:2];
        [enc setBytes:&gu length:sizeof(gu) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ng_grid, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_gpu_fft3d(enc, ctx, plan, +1.0f);

        [enc setComputePipelineState:ctx.pso_pme_gather];
        [enc setBuffer:plan.buf_pos_q offset:0 atIndex:0];
        [enc setBuffer:plan.buf_grid_re offset:0 atIndex:1];
        [enc setBuffer:plan.buf_forces offset:0 atIndex:2];
        [enc setBuffer:need_chg_grad ? plan.buf_chg_grad : nil offset:0 atIndex:3];
        [enc setBytes:&gu length:sizeof(gu) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
    }

    [enc setComputePipelineState:ctx.pso_pme_direct];
    [enc setBuffer:plan.buf_pos_q offset:0 atIndex:0];
    [enc setBuffer:plan.buf_sig_eps offset:0 atIndex:1];
    [enc setBuffer:plan.buf_row_ptr offset:0 atIndex:2];
    [enc setBuffer:plan.buf_col_idx offset:0 atIndex:3];
    [enc setBuffer:plan.buf_forces offset:0 atIndex:4];
    [enc setBuffer:need_chg_grad ? plan.buf_chg_grad : nil offset:0 atIndex:5];
    [enc setBuffer:plan.buf_u_lj offset:0 atIndex:6];
    [enc setBuffer:plan.buf_u_coul offset:0 atIndex:7];
    [enc setBytes:&du length:sizeof(du) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];

    if (ng_excl > 0) {
        [enc setComputePipelineState:ctx.pso_pme_excl];
        [enc setBuffer:plan.buf_pos_q offset:0 atIndex:0];
        [enc setBuffer:plan.buf_sig_eps offset:0 atIndex:1];
        [enc setBuffer:plan.buf_excl offset:0 atIndex:2];
        [enc setBuffer:plan.buf_forces offset:0 atIndex:3];
        [enc setBuffer:need_chg_grad ? plan.buf_chg_grad : nil offset:0 atIndex:4];
        [enc setBuffer:plan.buf_u_excl_lj offset:0 atIndex:5];
        [enc setBuffer:plan.buf_u_excl_coul offset:0 atIndex:6];
        [enc setBytes:&du length:sizeof(du) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(ng_excl, 1, 1) threadsPerThreadgroup:tg];
    }
}

static void encode_bonded_into_forces(
    id<MTLComputeCommandEncoder> enc,
    BiomolMetalContext& ctx,
    BiomolBondedPlan& bplan,
    id<MTLBuffer> pos_buf,
    id<MTLBuffer> forces_buf,
    const BoxUniforms& box_gpu
) {
    BondedUniforms u{};
    u.k_coul = static_cast<float>(K_COUL_VAL);
    u.box = box_gpu;
    const MTLSize tg = MTLSizeMake(TG_SIZE, 1, 1);

    if (bplan.n_bonds > 0) {
        u.n_terms = static_cast<uint32_t>(bplan.n_bonds);
        [enc setComputePipelineState:ctx.pso_bonds];
        [enc setBuffer:pos_buf offset:0 atIndex:0];
        [enc setBuffer:bplan.buf_bond_ij offset:0 atIndex:1];
        [enc setBuffer:bplan.buf_bond_kr0 offset:0 atIndex:2];
        [enc setBuffer:forces_buf offset:0 atIndex:3];
        [enc setBuffer:bplan.buf_u_bond offset:0 atIndex:4];
        [enc setBytes:&u length:sizeof(u) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(bplan.ng_bond, 1, 1) threadsPerThreadgroup:tg];
    }
    if (bplan.n_angles > 0) {
        u.n_terms = static_cast<uint32_t>(bplan.n_angles);
        [enc setComputePipelineState:ctx.pso_angles];
        [enc setBuffer:pos_buf offset:0 atIndex:0];
        [enc setBuffer:bplan.buf_ang_ijk offset:0 atIndex:1];
        [enc setBuffer:bplan.buf_ang_kt0 offset:0 atIndex:2];
        [enc setBuffer:forces_buf offset:0 atIndex:3];
        [enc setBuffer:bplan.buf_u_ang offset:0 atIndex:4];
        [enc setBytes:&u length:sizeof(u) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(bplan.ng_ang, 1, 1) threadsPerThreadgroup:tg];
    }
    if (bplan.n_torsions > 0) {
        u.n_terms = static_cast<uint32_t>(bplan.n_torsions);
        [enc setComputePipelineState:ctx.pso_torsions];
        [enc setBuffer:pos_buf offset:0 atIndex:0];
        [enc setBuffer:bplan.buf_tor_ijkl offset:0 atIndex:1];
        [enc setBuffer:bplan.buf_tor_par offset:0 atIndex:2];
        [enc setBuffer:forces_buf offset:0 atIndex:3];
        [enc setBuffer:bplan.buf_u_tor offset:0 atIndex:4];
        [enc setBytes:&u length:sizeof(u) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(bplan.ng_tor, 1, 1) threadsPerThreadgroup:tg];
    }
    if (bplan.n_pairs14 > 0) {
        u.n_terms = static_cast<uint32_t>(bplan.n_pairs14);
        [enc setComputePipelineState:ctx.pso_pairs14];
        [enc setBuffer:pos_buf offset:0 atIndex:0];
        [enc setBuffer:bplan.buf_p14_ij offset:0 atIndex:1];
        [enc setBuffer:bplan.buf_p14_par offset:0 atIndex:2];
        [enc setBuffer:forces_buf offset:0 atIndex:3];
        [enc setBuffer:bplan.buf_u_p14 offset:0 atIndex:4];
        [enc setBytes:&u length:sizeof(u) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(bplan.ng_p14, 1, 1) threadsPerThreadgroup:tg];
    }
}

static void prepare_nl_params(
    BiomolMetalContext& ctx,
    BiomolPmePlan& plan,
    const HostBoxInfo& box,
    double& out_eff_skin,
    bool& out_can_use_cells,
    NlUniforms& out_nlu
) {
    const double min_w = std::min({box.widths[0], box.widths[1], box.widths[2]});
    double eff_skin = std::min(0.28, 0.28 * plan.rcut);
    if (plan.rcut + eff_skin >= 0.49 * min_w) {
        eff_skin = std::max(0.0, 0.48 * min_w - plan.rcut);
    }
    const double rlist = plan.rcut + eff_skin;
    const int nc0 = std::max(1, std::min(32, static_cast<int>(std::floor(box.widths[0] / rlist))));
    const int nc1 = std::max(1, std::min(32, static_cast<int>(std::floor(box.widths[1] / rlist))));
    const int nc2 = std::max(1, std::min(32, static_cast<int>(std::floor(box.widths[2] / rlist))));
    const bool can_use_cells = (nc0 >= 3 && nc1 >= 3 && nc2 >= 3 && plan.n_atoms >= 128);
    if (can_use_cells) {
        plan.ensure_cell_buffers(ctx.device, static_cast<uint32_t>(nc0 * nc1 * nc2));
    }

    out_eff_skin = eff_skin;
    out_can_use_cells = can_use_cells;
    out_nlu = NlUniforms{};
    out_nlu.n_atoms = static_cast<uint32_t>(plan.n_atoms);
    out_nlu.ncell = static_cast<uint32_t>(nc0 * nc1 * nc2);
    out_nlu.nc0 = static_cast<uint32_t>(nc0);
    out_nlu.nc1 = static_cast<uint32_t>(nc1);
    out_nlu.nc2 = static_cast<uint32_t>(nc2);
    out_nlu.half_skin2 = static_cast<float>((0.5 * eff_skin) * (0.5 * eff_skin));
    out_nlu.rlist_guard2 = static_cast<float>((rlist + 1e-4) * (rlist + 1e-4));
    out_nlu.force_rebuild = (!plan.list_valid || boxes_differ(box, plan.cached_box) || eff_skin == 0.0) ? 1u : 0u;
    out_nlu.box = box.gpu;
}

static bool handle_nl_overflow_if_needed(BiomolMetalContext& ctx, BiomolPmePlan& plan) {
    uint32_t* nls = static_cast<uint32_t*>([plan.buf_nl_state contents]);
    if (nls[1] == 0u) return false;
    const size_t needed_elems = static_cast<size_t>(nls[2]);
    const size_t new_elems = std::max<size_t>(needed_elems + needed_elems / 2u + 256u, plan.col_idx_elems * 2u);
    ensure_buf(ctx.device, plan.buf_col_idx, plan.col_idx_cap, new_elems * sizeof(uint32_t));
    plan.col_idx_elems = plan.col_idx_cap / sizeof(uint32_t);
    nls[0] = 1u;
    nls[1] = 0u;
    nls[3] = static_cast<uint32_t>(plan.col_idx_elems);
    return true;
}

// Helper: execute one PME evaluation with custom charge array (pos_q already packed if custom_charges == nullptr,
// or packed from pos_xyz + custom_charges).
struct PmeEvalResult {
    double u_lj = 0.0;
    double u_direct_coul = 0.0;
    double u_recip = 0.0;
    double u_self_bg = 0.0;
    double u_excl_coul = 0.0;
    double u_excl_lj = 0.0;
    double total() const {
        return u_lj + u_direct_coul + u_recip + u_self_bg + u_excl_coul + u_excl_lj;
    }
};

PmeEvalResult run_pme_internal(
    BiomolPmePlan& plan,
    const double* pos_xyz,
    const double* charges_vec,
    const HostBoxInfo& box,
    bool do_lj,
    bool do_coul,
    bool need_chg_grad,
    float* out_forces_f, // optional, length 3*n_atoms (adds or writes)
    float* out_phi_f     // optional, length n_atoms (total dU_elec/dq_i)
) {
    PmeEvalResult res;
    BiomolMetalContext& ctx = get_ctx();
    if (!ctx.ensure_init() || !box.has_box || box.volume <= 1e-30) return res;

    const size_t n = plan.n_atoms;
    const bool use_gpu_nl = (n >= 2 && n <= 65536);
    const bool use_gpu_fft = (std::max({plan.nx, plan.ny, plan.nz}) <= 256);

    // Pack Float4(x, y, z, q) & compute sum(q), sum(q^2) in FP64
    Float4* pq = static_cast<Float4*>([plan.buf_pos_q contents]);
    double sum_q = 0.0, sum_q2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double qi = charges_vec[i];
        sum_q += qi;
        sum_q2 += qi * qi;
        pq[i] = Float4{
            static_cast<float>(pos_xyz[3 * i + 0]),
            static_cast<float>(pos_xyz[3 * i + 1]),
            static_cast<float>(pos_xyz[3 * i + 2]),
            static_cast<float>(qi)
        };
    }

    const size_t ng_atoms = num_groups_for(n);
    const size_t ng_grid  = num_groups_for(plan.ngrid);
    const size_t ng_excl  = plan.excl_records.empty() ? 0 : num_groups_for(plan.excl_records.size());

    PmeGridUniforms gu{};
    gu.n_atoms = static_cast<uint32_t>(n);
    gu.nx = plan.nx;
    gu.ny = plan.ny;
    gu.nz = plan.nz;
    gu.k_coul = static_cast<float>(K_COUL_VAL);
    gu.four_pi_over_v = static_cast<float>(4.0 * PI_VAL / box.volume);
    gu.inv_4a2 = static_cast<float>(1.0 / (4.0 * plan.alpha * plan.alpha));
    gu.inv_ngrid = static_cast<float>(1.0 / static_cast<double>(plan.ngrid));
    for (int k = 0; k < 9; ++k) gu.Hinv[k] = box.gpu.Hinv[k];

    PmeDirectUniforms du{};
    du.n_atoms = static_cast<uint32_t>(n);
    du.n_excl = static_cast<uint32_t>(plan.excl_records.size());
    du.do_lj = do_lj ? 1u : 0u;
    du.do_coul = do_coul ? 1u : 0u;
    du.rcut = static_cast<float>(plan.rcut);
    du.rc2 = static_cast<float>(plan.rcut * plan.rcut);
    du.alpha = static_cast<float>(plan.alpha);
    du.k_coul = static_cast<float>(K_COUL_VAL);
    du.two_a_over_sqrtpi = static_cast<float>(2.0 * plan.alpha / SQRT_PI_VAL);
    du.box = box.gpu;

    double eff_skin = 0.0;
    bool can_use_cells = false;
    NlUniforms nlu{};
    if (use_gpu_nl) {
        prepare_nl_params(ctx, plan, box, eff_skin, can_use_cells, nlu);
    } else {
        plan.ensure_neighbor_list(ctx.device, pos_xyz, box);
    }

    for (int attempt = 0; attempt < 2; ++attempt) {
        if (use_gpu_nl) {
            uint32_t* nls = static_cast<uint32_t*>([plan.buf_nl_state contents]);
            if (attempt > 0 || nlu.force_rebuild != 0u) {
                nls[0] = 1u;
                nlu.force_rebuild = 1u;
            }
            nls[1] = 0u;
            nls[3] = static_cast<uint32_t>(plan.col_idx_elems);
        }

        if (use_gpu_fft) {
            // Fast path: 1 single command buffer for NL + PME (clear, spread, 3D FFT, kspace, 3D IFFT, gather, direct, excl)!
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

                const uint32_t nf = static_cast<uint32_t>(3 * n);
                [enc setComputePipelineState:ctx.pso_zero_forces];
                [enc setBuffer:plan.buf_forces offset:0 atIndex:0];
                [enc setBytes:&nf length:sizeof(nf) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(num_groups_for(3 * n), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(TG_SIZE, 1, 1)];
                if (need_chg_grad) {
                    const uint32_t ncg = static_cast<uint32_t>(n);
                    [enc setBuffer:plan.buf_chg_grad offset:0 atIndex:0];
                    [enc setBytes:&ncg length:sizeof(ncg) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(TG_SIZE, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (use_gpu_nl) {
                    encode_gpu_nl_build(enc, ctx, plan, nlu, can_use_cells);
                }

                encode_pme_gpu_forces(enc, ctx, plan, gu, du, do_coul, need_chg_grad);

                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
            }
        } else {
            // Fallback for >256 grid dimension: Accelerate vDSP 3D FFT
            std::memset([plan.buf_forces contents], 0, 3 * n * sizeof(float));
            if (need_chg_grad) {
                std::memset([plan.buf_chg_grad contents], 0, n * sizeof(float));
            }
            @autoreleasepool {
                if (use_gpu_nl) {
                    id<MTLCommandBuffer> cmd0 = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc0 = [cmd0 computeCommandEncoder];
                    encode_gpu_nl_build(enc0, ctx, plan, nlu, can_use_cells);
                    [enc0 endEncoding];
                    [cmd0 commit];
                    [cmd0 waitUntilCompleted];
                }
                if (do_coul) {
                    id<MTLCommandBuffer> cmd1 = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc1 = [cmd1 computeCommandEncoder];
                    [enc1 setComputePipelineState:ctx.pso_pme_clear];
                    [enc1 setBuffer:plan.buf_grid_re offset:0 atIndex:0];
                    [enc1 setBuffer:plan.buf_grid_im offset:0 atIndex:1];
                    [enc1 setBytes:&gu length:sizeof(gu) atIndex:2];
                    [enc1 dispatchThreadgroups:MTLSizeMake(ng_grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG_SIZE, 1, 1)];
                    [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc1 setComputePipelineState:ctx.pso_pme_spread];
                    [enc1 setBuffer:plan.buf_pos_q offset:0 atIndex:0];
                    [enc1 setBuffer:plan.buf_grid_re offset:0 atIndex:1];
                    [enc1 setBytes:&gu length:sizeof(gu) atIndex:2];
                    [enc1 dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG_SIZE, 1, 1)];
                    [enc1 endEncoding];
                    [cmd1 commit];
                    [cmd1 waitUntilCompleted];

                    plan.vdsp_fft3d(kFFTDirection_Forward);

                    id<MTLCommandBuffer> cmd2 = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 = [cmd2 computeCommandEncoder];
                    [enc2 setComputePipelineState:ctx.pso_pme_kspace];
                    [enc2 setBuffer:plan.buf_grid_re offset:0 atIndex:0];
                    [enc2 setBuffer:plan.buf_grid_im offset:0 atIndex:1];
                    [enc2 setBuffer:plan.buf_u_kspace offset:0 atIndex:2];
                    [enc2 setBytes:&gu length:sizeof(gu) atIndex:3];
                    [enc2 dispatchThreadgroups:MTLSizeMake(ng_grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG_SIZE, 1, 1)];
                    [enc2 endEncoding];
                    [cmd2 commit];
                    [cmd2 waitUntilCompleted];

                    plan.vdsp_fft3d(kFFTDirection_Inverse);
                }

                id<MTLCommandBuffer> cmd3 = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc3 = [cmd3 computeCommandEncoder];
                if (do_coul) {
                    [enc3 setComputePipelineState:ctx.pso_pme_gather];
                    [enc3 setBuffer:plan.buf_pos_q offset:0 atIndex:0];
                    [enc3 setBuffer:plan.buf_grid_re offset:0 atIndex:1];
                    [enc3 setBuffer:plan.buf_forces offset:0 atIndex:2];
                    [enc3 setBuffer:need_chg_grad ? plan.buf_chg_grad : nil offset:0 atIndex:3];
                    [enc3 setBytes:&gu length:sizeof(gu) atIndex:4];
                    [enc3 dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG_SIZE, 1, 1)];
                }
                [enc3 setComputePipelineState:ctx.pso_pme_direct];
                [enc3 setBuffer:plan.buf_pos_q offset:0 atIndex:0];
                [enc3 setBuffer:plan.buf_sig_eps offset:0 atIndex:1];
                [enc3 setBuffer:plan.buf_row_ptr offset:0 atIndex:2];
                [enc3 setBuffer:plan.buf_col_idx offset:0 atIndex:3];
                [enc3 setBuffer:plan.buf_forces offset:0 atIndex:4];
                [enc3 setBuffer:need_chg_grad ? plan.buf_chg_grad : nil offset:0 atIndex:5];
                [enc3 setBuffer:plan.buf_u_lj offset:0 atIndex:6];
                [enc3 setBuffer:plan.buf_u_coul offset:0 atIndex:7];
                [enc3 setBytes:&du length:sizeof(du) atIndex:8];
                [enc3 dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG_SIZE, 1, 1)];
                if (ng_excl > 0) {
                    [enc3 setComputePipelineState:ctx.pso_pme_excl];
                    [enc3 setBuffer:plan.buf_pos_q offset:0 atIndex:0];
                    [enc3 setBuffer:plan.buf_sig_eps offset:0 atIndex:1];
                    [enc3 setBuffer:plan.buf_excl offset:0 atIndex:2];
                    [enc3 setBuffer:plan.buf_forces offset:0 atIndex:3];
                    [enc3 setBuffer:need_chg_grad ? plan.buf_chg_grad : nil offset:0 atIndex:4];
                    [enc3 setBuffer:plan.buf_u_excl_lj offset:0 atIndex:5];
                    [enc3 setBuffer:plan.buf_u_excl_coul offset:0 atIndex:6];
                    [enc3 setBytes:&du length:sizeof(du) atIndex:7];
                    [enc3 dispatchThreadgroups:MTLSizeMake(ng_excl, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG_SIZE, 1, 1)];
                }
                [enc3 endEncoding];
                [cmd3 commit];
                [cmd3 waitUntilCompleted];
            }
        }

        if (use_gpu_nl && handle_nl_overflow_if_needed(ctx, plan)) {
            continue;
        }
        break;
    }

    if (use_gpu_nl) {
        plan.list_valid = true;
        plan.cached_box = box;
        plan.skin = eff_skin;
    }

    res.u_recip = do_coul ? sum_partials_fp64(plan.buf_u_kspace, ng_grid) : 0.0;
    res.u_lj = do_lj ? sum_partials_fp64(plan.buf_u_lj, ng_atoms) : 0.0;
    res.u_direct_coul = do_coul ? sum_partials_fp64(plan.buf_u_coul, ng_atoms) : 0.0;
    res.u_excl_lj = (do_lj && ng_excl > 0) ? sum_partials_fp64(plan.buf_u_excl_lj, ng_excl) : 0.0;
    res.u_excl_coul = (do_coul && ng_excl > 0) ? sum_partials_fp64(plan.buf_u_excl_coul, ng_excl) : 0.0;

    if (do_coul) {
        const double u_self = -K_COUL_VAL * (plan.alpha / SQRT_PI_VAL) * sum_q2;
        const double u_bg   = -K_COUL_VAL * (PI_VAL / (2.0 * plan.alpha * plan.alpha * box.volume)) * (sum_q * sum_q);
        res.u_self_bg = u_self + u_bg;
    }

    if (out_forces_f) {
        std::memcpy(out_forces_f, [plan.buf_forces contents], 3 * n * sizeof(float));
    }
    if (out_phi_f && need_chg_grad) {
        const float* phi_gpu = static_cast<const float*>([plan.buf_chg_grad contents]);
        const double self_c = -2.0 * K_COUL_VAL * (plan.alpha / SQRT_PI_VAL);
        const double bg_term = -K_COUL_VAL * (PI_VAL / (plan.alpha * plan.alpha * box.volume)) * sum_q;
        for (size_t i = 0; i < n; ++i) {
            out_phi_f[i] = static_cast<float>(static_cast<double>(phi_gpu[i]) + self_c * charges_vec[i] + bg_term);
        }
    }
    return res;
}

} // namespace

// =============================================================================
// Exported C ABI
// =============================================================================

XBT_GPU_EXPORT void* xbt_gpu_biomol_bonded_create(
    size_t n_atoms,
    size_t n_bonds, const int32_t* bond_ij, const double* bond_k, const double* bond_r0,
    size_t n_angles, const int32_t* ang_ijk, const double* ang_k, const double* ang_theta0,
    size_t n_torsions, const int32_t* tor_ijkl, const double* tor_k, const int32_t* tor_n, const double* tor_phase,
    size_t n_pairs14, const int32_t* pair14_ij, const double* pair14_sigma, const double* pair14_eps, const double* pair14_qq
) {
    if (n_atoms == 0) return nullptr;
    BiomolMetalContext& ctx = get_ctx();
    if (!ctx.ensure_init()) return nullptr;

    auto plan = std::make_unique<BiomolBondedPlan>();
    plan->n_atoms = n_atoms;
    plan->n_bonds = n_bonds;
    plan->n_angles = n_angles;
    plan->n_torsions = n_torsions;
    plan->n_pairs14 = n_pairs14;

    @autoreleasepool {
        plan->buf_pos = alloc_shared(ctx.device, n_atoms * sizeof(Float4));
        plan->buf_forces = alloc_shared(ctx.device, 3 * n_atoms * sizeof(float));

        if (n_bonds > 0 && bond_ij && bond_k && bond_r0) {
            plan->ng_bond = num_groups_for(n_bonds);
            plan->buf_bond_ij = alloc_shared(ctx.device, n_bonds * 2 * sizeof(int32_t));
            plan->buf_bond_kr0 = alloc_shared(ctx.device, n_bonds * sizeof(Float2));
            plan->buf_u_bond = alloc_shared(ctx.device, plan->ng_bond * sizeof(float));
            std::memcpy([plan->buf_bond_ij contents], bond_ij, n_bonds * 2 * sizeof(int32_t));
            Float2* dst = static_cast<Float2*>([plan->buf_bond_kr0 contents]);
            for (size_t i = 0; i < n_bonds; ++i) {
                dst[i] = Float2{static_cast<float>(bond_k[i]), static_cast<float>(bond_r0[i])};
            }
        } else {
            plan->n_bonds = 0;
        }

        if (n_angles > 0 && ang_ijk && ang_k && ang_theta0) {
            plan->ng_ang = num_groups_for(n_angles);
            plan->buf_ang_ijk = alloc_shared(ctx.device, n_angles * 4 * sizeof(int32_t));
            plan->buf_ang_kt0 = alloc_shared(ctx.device, n_angles * sizeof(Float2));
            plan->buf_u_ang = alloc_shared(ctx.device, plan->ng_ang * sizeof(float));
            int32_t* idst = static_cast<int32_t*>([plan->buf_ang_ijk contents]);
            Float2* pdst = static_cast<Float2*>([plan->buf_ang_kt0 contents]);
            for (size_t i = 0; i < n_angles; ++i) {
                idst[4 * i + 0] = ang_ijk[3 * i + 0];
                idst[4 * i + 1] = ang_ijk[3 * i + 1];
                idst[4 * i + 2] = ang_ijk[3 * i + 2];
                idst[4 * i + 3] = 0;
                pdst[i] = Float2{static_cast<float>(ang_k[i]), static_cast<float>(ang_theta0[i])};
            }
        } else {
            plan->n_angles = 0;
        }

        if (n_torsions > 0 && tor_ijkl && tor_k && tor_n && tor_phase) {
            plan->ng_tor = num_groups_for(n_torsions);
            plan->buf_tor_ijkl = alloc_shared(ctx.device, n_torsions * 4 * sizeof(int32_t));
            plan->buf_tor_par = alloc_shared(ctx.device, n_torsions * sizeof(Float4));
            plan->buf_u_tor = alloc_shared(ctx.device, plan->ng_tor * sizeof(float));
            std::memcpy([plan->buf_tor_ijkl contents], tor_ijkl, n_torsions * 4 * sizeof(int32_t));
            Float4* pdst = static_cast<Float4*>([plan->buf_tor_par contents]);
            for (size_t i = 0; i < n_torsions; ++i) {
                pdst[i] = Float4{
                    static_cast<float>(tor_k[i]),
                    static_cast<float>(tor_n[i]),
                    static_cast<float>(tor_phase[i]),
                    0.0f
                };
            }
        } else {
            plan->n_torsions = 0;
        }

        if (n_pairs14 > 0 && pair14_ij && pair14_sigma && pair14_eps && pair14_qq) {
            plan->ng_p14 = num_groups_for(n_pairs14);
            plan->buf_p14_ij = alloc_shared(ctx.device, n_pairs14 * 2 * sizeof(int32_t));
            plan->buf_p14_par = alloc_shared(ctx.device, n_pairs14 * sizeof(Float4));
            plan->buf_u_p14 = alloc_shared(ctx.device, plan->ng_p14 * sizeof(float));
            std::memcpy([plan->buf_p14_ij contents], pair14_ij, n_pairs14 * 2 * sizeof(int32_t));
            Float4* pdst = static_cast<Float4*>([plan->buf_p14_par contents]);
            for (size_t i = 0; i < n_pairs14; ++i) {
                pdst[i] = Float4{
                    static_cast<float>(pair14_sigma[i]),
                    static_cast<float>(pair14_eps[i]),
                    static_cast<float>(pair14_qq[i]),
                    0.0f
                };
            }
        } else {
            plan->n_pairs14 = 0;
        }
    }

    return plan.release();
}

XBT_GPU_EXPORT double xbt_gpu_biomol_bonded_eval(
    void* plan_ptr,
    const double* pos_xyz,
    const double* box_col9_opt,
    double* out_forces_xyz,
    double* out_energies4_opt
) {
    if (!plan_ptr || !pos_xyz) return 0.0;
    BiomolBondedPlan& plan = *static_cast<BiomolBondedPlan*>(plan_ptr);
    std::lock_guard<std::mutex> lk(plan.eval_mtx);

    BiomolMetalContext& ctx = get_ctx();
    if (!ctx.ensure_init()) return 0.0;

    Float4* p_dst = static_cast<Float4*>([plan.buf_pos contents]);
    for (size_t i = 0; i < plan.n_atoms; ++i) {
        p_dst[i] = Float4{
            static_cast<float>(pos_xyz[3 * i + 0]),
            static_cast<float>(pos_xyz[3 * i + 1]),
            static_cast<float>(pos_xyz[3 * i + 2]),
            0.0f
        };
    }
    std::memset([plan.buf_forces contents], 0, 3 * plan.n_atoms * sizeof(float));

    const HostBoxInfo box = parse_box_col9(box_col9_opt);

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        encode_bonded_into_forces(enc, ctx, plan, plan.buf_pos, plan.buf_forces, box.gpu);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    const double eb = sum_partials_fp64(plan.buf_u_bond, plan.ng_bond);
    const double ea = sum_partials_fp64(plan.buf_u_ang, plan.ng_ang);
    const double et = sum_partials_fp64(plan.buf_u_tor, plan.ng_tor);
    const double ep = sum_partials_fp64(plan.buf_u_p14, plan.ng_p14);

    if (out_energies4_opt) {
        out_energies4_opt[0] = eb;
        out_energies4_opt[1] = ea;
        out_energies4_opt[2] = et;
        out_energies4_opt[3] = ep;
    }
    if (out_forces_xyz) {
        const float* f_src = static_cast<const float*>([plan.buf_forces contents]);
        for (size_t i = 0; i < 3 * plan.n_atoms; ++i) {
            out_forces_xyz[i] = static_cast<double>(f_src[i]);
        }
    }
    return eb + ea + et + ep;
}

XBT_GPU_EXPORT void xbt_gpu_biomol_bonded_destroy(void* plan_ptr) {
    if (plan_ptr) delete static_cast<BiomolBondedPlan*>(plan_ptr);
}

// -----------------------------------------------------------------------------
// 2. SETTLE & LINCS Exports
// -----------------------------------------------------------------------------

XBT_GPU_EXPORT int32_t xbt_gpu_biomol_settle_positions(
    size_t n_waters,
    const int32_t* triples_int3,
    double d_oh,
    double d_hh,
    double m_o,
    double m_h,
    double* pos_xyz,
    const double* pos_ref_xyz,
    const double* box_col9_opt
) {
    if (n_waters == 0) return 1;
    if (!triples_int3 || !pos_xyz || !pos_ref_xyz || d_oh <= 0.0 || d_hh <= 0.0 || m_o <= 0.0 || m_h <= 0.0) return 0;

    BiomolMetalContext& ctx = get_ctx();
    if (!ctx.ensure_init()) return 0;

    const HostBoxInfo box = parse_box_col9(box_col9_opt);
    const double rc = 0.5 * d_hh;
    const double rb_full = std::sqrt(std::max(0.0, d_oh * d_oh - rc * rc));
    const double mt = m_o + 2.0 * m_h;
    const double ra = rb_full * (2.0 * m_h) / mt;
    const double rb = rb_full - ra;

    std::lock_guard<std::mutex> lk(ctx.scratch_mtx);
    const size_t in_bytes = n_waters * sizeof(SettleWaterIn);
    const size_t out_bytes = n_waters * sizeof(SettleWaterOut);
    if (!ctx.settle_in_buf || ctx.settle_cap_bytes < std::max(in_bytes, out_bytes)) {
        if (ctx.settle_in_buf) [ctx.settle_in_buf release];
        if (ctx.settle_out_buf) [ctx.settle_out_buf release];
        ctx.settle_cap_bytes = std::max(in_bytes, out_bytes);
        ctx.settle_in_buf = alloc_shared(ctx.device, ctx.settle_cap_bytes);
        ctx.settle_out_buf = alloc_shared(ctx.device, ctx.settle_cap_bytes);
    }

    SettleWaterIn* win = static_cast<SettleWaterIn*>([ctx.settle_in_buf contents]);
    for (size_t w = 0; w < n_waters; ++w) {
        const size_t io = static_cast<size_t>(triples_int3[3 * w + 0]);
        const size_t ih1 = static_cast<size_t>(triples_int3[3 * w + 1]);
        const size_t ih2 = static_cast<size_t>(triples_int3[3 * w + 2]);
        double b0x, b0y, b0z, c0x, c0y, c0z;
        double x0x, x0y, x0z, x1x, x1y, x1z, x2x, x2y, x2z;
        mic_disp_host(pos_ref_xyz[3*ih1+0] - pos_ref_xyz[3*io+0],
                      pos_ref_xyz[3*ih1+1] - pos_ref_xyz[3*io+1],
                      pos_ref_xyz[3*ih1+2] - pos_ref_xyz[3*io+2], box, b0x, b0y, b0z);
        mic_disp_host(pos_ref_xyz[3*ih2+0] - pos_ref_xyz[3*io+0],
                      pos_ref_xyz[3*ih2+1] - pos_ref_xyz[3*io+1],
                      pos_ref_xyz[3*ih2+2] - pos_ref_xyz[3*io+2], box, c0x, c0y, c0z);
        mic_disp_host(pos_xyz[3*io+0]  - pos_ref_xyz[3*io+0],
                      pos_xyz[3*io+1]  - pos_ref_xyz[3*io+1],
                      pos_xyz[3*io+2]  - pos_ref_xyz[3*io+2], box, x0x, x0y, x0z);
        mic_disp_host(pos_xyz[3*ih1+0] - pos_ref_xyz[3*ih1+0],
                      pos_xyz[3*ih1+1] - pos_ref_xyz[3*ih1+1],
                      pos_xyz[3*ih1+2] - pos_ref_xyz[3*ih1+2], box, x1x, x1y, x1z);
        mic_disp_host(pos_xyz[3*ih2+0] - pos_ref_xyz[3*ih2+0],
                      pos_xyz[3*ih2+1] - pos_ref_xyz[3*ih2+1],
                      pos_xyz[3*ih2+2] - pos_ref_xyz[3*ih2+2], box, x2x, x2y, x2z);
        win[w].b0  = Float4{static_cast<float>(b0x), static_cast<float>(b0y), static_cast<float>(b0z), 0.0f};
        win[w].c0  = Float4{static_cast<float>(c0x), static_cast<float>(c0y), static_cast<float>(c0z), 0.0f};
        win[w].xp0 = Float4{static_cast<float>(x0x), static_cast<float>(x0y), static_cast<float>(x0z), 0.0f};
        win[w].xp1 = Float4{static_cast<float>(x1x), static_cast<float>(x1y), static_cast<float>(x1z), 0.0f};
        win[w].xp2 = Float4{static_cast<float>(x2x), static_cast<float>(x2y), static_cast<float>(x2z), 0.0f};
    }

    SettlePosUniforms u{};
    u.n_waters = static_cast<uint32_t>(n_waters);
    u.d_oh = static_cast<float>(d_oh);
    u.d_hh = static_cast<float>(d_hh);
    u.m_o = static_cast<float>(m_o);
    u.m_h = static_cast<float>(m_h);
    u.ra = static_cast<float>(ra);
    u.rb = static_cast<float>(rb);
    u.rc = static_cast<float>(rc);

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.pso_settle_pos];
        [enc setBuffer:ctx.settle_in_buf offset:0 atIndex:0];
        [enc setBuffer:ctx.settle_out_buf offset:0 atIndex:1];
        [enc setBytes:&u length:sizeof(u) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(num_groups_for(n_waters), 1, 1) threadsPerThreadgroup:MTLSizeMake(TG_SIZE, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    const SettleWaterOut* wout = static_cast<const SettleWaterOut*>([ctx.settle_out_buf contents]);
    for (size_t w = 0; w < n_waters; ++w) {
        const size_t io = static_cast<size_t>(triples_int3[3 * w + 0]);
        const size_t ih1 = static_cast<size_t>(triples_int3[3 * w + 1]);
        const size_t ih2 = static_cast<size_t>(triples_int3[3 * w + 2]);
        const double ax = pos_ref_xyz[3 * io + 0];
        const double ay = pos_ref_xyz[3 * io + 1];
        const double az = pos_ref_xyz[3 * io + 2];

        double b0x, b0y, b0z, c0x, c0y, c0z;
        mic_disp_host(pos_ref_xyz[3*ih1+0] - ax, pos_ref_xyz[3*ih1+1] - ay, pos_ref_xyz[3*ih1+2] - az, box, b0x, b0y, b0z);
        mic_disp_host(pos_ref_xyz[3*ih2+0] - ax, pos_ref_xyz[3*ih2+1] - ay, pos_ref_xyz[3*ih2+2] - az, box, c0x, c0y, c0z);
        const double sh1x = pos_ref_xyz[3*ih1+0] - (ax + b0x);
        const double sh1y = pos_ref_xyz[3*ih1+1] - (ay + b0y);
        const double sh1z = pos_ref_xyz[3*ih1+2] - (az + b0z);
        const double sh2x = pos_ref_xyz[3*ih2+0] - (ax + c0x);
        const double sh2y = pos_ref_xyz[3*ih2+1] - (ay + c0y);
        const double sh2z = pos_ref_xyz[3*ih2+2] - (az + c0z);

        pos_xyz[3 * io + 0]  = ax + static_cast<double>(wout[w].dA.x);
        pos_xyz[3 * io + 1]  = ay + static_cast<double>(wout[w].dA.y);
        pos_xyz[3 * io + 2]  = az + static_cast<double>(wout[w].dA.z);
        pos_xyz[3 * ih1 + 0] = ax + static_cast<double>(wout[w].dB.x) + sh1x;
        pos_xyz[3 * ih1 + 1] = ay + static_cast<double>(wout[w].dB.y) + sh1y;
        pos_xyz[3 * ih1 + 2] = az + static_cast<double>(wout[w].dB.z) + sh1z;
        pos_xyz[3 * ih2 + 0] = ax + static_cast<double>(wout[w].dC.x) + sh2x;
        pos_xyz[3 * ih2 + 1] = ay + static_cast<double>(wout[w].dC.y) + sh2y;
        pos_xyz[3 * ih2 + 2] = az + static_cast<double>(wout[w].dC.z) + sh2z;
    }
    return 1;
}

XBT_GPU_EXPORT int32_t xbt_gpu_biomol_settle_velocities(
    size_t n_waters,
    const int32_t* triples_int3,
    double m_o,
    double m_h,
    const double* pos_xyz,
    double* vel_xyz,
    const double* box_col9_opt
) {
    if (n_waters == 0) return 1;
    if (!triples_int3 || !pos_xyz || !vel_xyz || m_o <= 0.0 || m_h <= 0.0) return 0;

    BiomolMetalContext& ctx = get_ctx();
    if (!ctx.ensure_init()) return 0;
    const HostBoxInfo box = parse_box_col9(box_col9_opt);

    std::lock_guard<std::mutex> lk(ctx.scratch_mtx);
    const size_t in_bytes = n_waters * sizeof(SettleVelIn);
    const size_t out_bytes = n_waters * sizeof(SettleVelOut);
    if (!ctx.settle_in_buf || ctx.settle_cap_bytes < std::max(in_bytes, out_bytes)) {
        if (ctx.settle_in_buf) [ctx.settle_in_buf release];
        if (ctx.settle_out_buf) [ctx.settle_out_buf release];
        ctx.settle_cap_bytes = std::max(in_bytes, out_bytes);
        ctx.settle_in_buf = alloc_shared(ctx.device, ctx.settle_cap_bytes);
        ctx.settle_out_buf = alloc_shared(ctx.device, ctx.settle_cap_bytes);
    }

    SettleVelIn* win = static_cast<SettleVelIn*>([ctx.settle_in_buf contents]);
    for (size_t w = 0; w < n_waters; ++w) {
        const size_t io = static_cast<size_t>(triples_int3[3 * w + 0]);
        const size_t ih1 = static_cast<size_t>(triples_int3[3 * w + 1]);
        const size_t ih2 = static_cast<size_t>(triples_int3[3 * w + 2]);
        double r1x, r1y, r1z, r2x, r2y, r2z;
        mic_disp_host(pos_xyz[3*ih1+0] - pos_xyz[3*io+0],
                      pos_xyz[3*ih1+1] - pos_xyz[3*io+1],
                      pos_xyz[3*ih1+2] - pos_xyz[3*io+2], box, r1x, r1y, r1z);
        mic_disp_host(pos_xyz[3*ih2+0] - pos_xyz[3*io+0],
                      pos_xyz[3*ih2+1] - pos_xyz[3*io+1],
                      pos_xyz[3*ih2+2] - pos_xyz[3*io+2], box, r2x, r2y, r2z);
        win[w].r1 = Float4{static_cast<float>(r1x), static_cast<float>(r1y), static_cast<float>(r1z), 0.0f};
        win[w].r2 = Float4{static_cast<float>(r2x), static_cast<float>(r2y), static_cast<float>(r2z), 0.0f};
        win[w].v0 = Float4{static_cast<float>(vel_xyz[3*io+0]), static_cast<float>(vel_xyz[3*io+1]), static_cast<float>(vel_xyz[3*io+2]), 0.0f};
        win[w].v1 = Float4{static_cast<float>(vel_xyz[3*ih1+0]), static_cast<float>(vel_xyz[3*ih1+1]), static_cast<float>(vel_xyz[3*ih1+2]), 0.0f};
        win[w].v2 = Float4{static_cast<float>(vel_xyz[3*ih2+0]), static_cast<float>(vel_xyz[3*ih2+1]), static_cast<float>(vel_xyz[3*ih2+2]), 0.0f};
    }

    SettleVelUniforms u{};
    u.n_waters = static_cast<uint32_t>(n_waters);
    u.inv_mo = static_cast<float>(1.0 / m_o);
    u.inv_mh = static_cast<float>(1.0 / m_h);

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.pso_settle_vel];
        [enc setBuffer:ctx.settle_in_buf offset:0 atIndex:0];
        [enc setBuffer:ctx.settle_out_buf offset:0 atIndex:1];
        [enc setBytes:&u length:sizeof(u) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(num_groups_for(n_waters), 1, 1) threadsPerThreadgroup:MTLSizeMake(TG_SIZE, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    const SettleVelOut* wout = static_cast<const SettleVelOut*>([ctx.settle_out_buf contents]);
    for (size_t w = 0; w < n_waters; ++w) {
        const size_t io = static_cast<size_t>(triples_int3[3 * w + 0]);
        const size_t ih1 = static_cast<size_t>(triples_int3[3 * w + 1]);
        const size_t ih2 = static_cast<size_t>(triples_int3[3 * w + 2]);
        vel_xyz[3 * io + 0]  = static_cast<double>(wout[w].v0.x);
        vel_xyz[3 * io + 1]  = static_cast<double>(wout[w].v0.y);
        vel_xyz[3 * io + 2]  = static_cast<double>(wout[w].v0.z);
        vel_xyz[3 * ih1 + 0] = static_cast<double>(wout[w].v1.x);
        vel_xyz[3 * ih1 + 1] = static_cast<double>(wout[w].v1.y);
        vel_xyz[3 * ih1 + 2] = static_cast<double>(wout[w].v1.z);
        vel_xyz[3 * ih2 + 0] = static_cast<double>(wout[w].v2.x);
        vel_xyz[3 * ih2 + 1] = static_cast<double>(wout[w].v2.y);
        vel_xyz[3 * ih2 + 2] = static_cast<double>(wout[w].v2.z);
    }
    return 1;
}

static void ensure_lincs_buffers(BiomolMetalContext& ctx, size_t n_atoms, size_t n_constraints) {
    if (!ctx.lincs_pos_ref || ctx.lincs_atom_cap < n_atoms) {
        if (ctx.lincs_pos_ref) [ctx.lincs_pos_ref release];
        if (ctx.lincs_pos) [ctx.lincs_pos release];
        if (ctx.lincs_vel) [ctx.lincs_vel release];
        if (ctx.lincs_invm) [ctx.lincs_invm release];
        if (ctx.lincs_atom_tmp) [ctx.lincs_atom_tmp release];
        ctx.lincs_atom_cap = n_atoms;
        ctx.lincs_pos_ref  = alloc_shared(ctx.device, n_atoms * sizeof(Float4));
        ctx.lincs_pos      = alloc_shared(ctx.device, n_atoms * sizeof(Float4));
        ctx.lincs_vel      = alloc_shared(ctx.device, n_atoms * sizeof(Float4));
        ctx.lincs_invm     = alloc_shared(ctx.device, n_atoms * sizeof(float));
        ctx.lincs_atom_tmp = alloc_shared(ctx.device, 3 * n_atoms * sizeof(float));
    }
    if (!ctx.lincs_cons || ctx.lincs_cons_cap < n_constraints) {
        if (ctx.lincs_cons) [ctx.lincs_cons release];
        if (ctx.lincs_bdir) [ctx.lincs_bdir release];
        if (ctx.lincs_rhs) [ctx.lincs_rhs release];
        if (ctx.lincs_w) [ctx.lincs_w release];
        if (ctx.lincs_v) [ctx.lincs_v release];
        ctx.lincs_cons_cap = n_constraints;
        ctx.lincs_cons = alloc_shared(ctx.device, n_constraints * sizeof(LincsConstraint));
        ctx.lincs_bdir = alloc_shared(ctx.device, n_constraints * sizeof(Float4));
        ctx.lincs_rhs  = alloc_shared(ctx.device, n_constraints * sizeof(float));
        ctx.lincs_w    = alloc_shared(ctx.device, n_constraints * sizeof(float));
        ctx.lincs_v    = alloc_shared(ctx.device, n_constraints * sizeof(float));
    }
}

static void encode_lincs_solve(
    id<MTLComputeCommandEncoder> enc,
    BiomolMetalContext& ctx,
    id<MTLBuffer> pos_ref_buf,
    id<MTLBuffer> pos_buf,
    id<MTLBuffer> vel_buf,
    id<MTLBuffer> invm_buf,
    id<MTLBuffer> atom_tmp_buf,
    id<MTLBuffer> cons_buf,
    id<MTLBuffer> bdir_buf,
    id<MTLBuffer> rhs_buf,
    id<MTLBuffer> w_buf,
    id<MTLBuffer> v_buf,
    id<MTLBuffer> vec_buf,
    const LincsUniforms& u_base,
    uint32_t mode,
    int32_t lincs_order
) {
    LincsUniforms u = u_base;
    u.mode = mode;
    const size_t ng_c = num_groups_for(u.n_constraints);
    const size_t ng_a = num_groups_for(u.n_atoms);
    const MTLSize tg = MTLSizeMake(TG_SIZE, 1, 1);

    [enc setComputePipelineState:ctx.pso_lincs_setup];
    [enc setBuffer:pos_ref_buf offset:0 atIndex:0];
    [enc setBuffer:pos_buf offset:0 atIndex:1];
    [enc setBuffer:vel_buf offset:0 atIndex:2];
    [enc setBuffer:cons_buf offset:0 atIndex:3];
    [enc setBuffer:bdir_buf offset:0 atIndex:4];
    [enc setBuffer:rhs_buf offset:0 atIndex:5];
    [enc setBuffer:w_buf offset:0 atIndex:6];
    [enc setBuffer:v_buf offset:0 atIndex:7];
    [enc setBytes:&u length:sizeof(u) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(ng_c, 1, 1) threadsPerThreadgroup:tg];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    for (int32_t ord = 0; ord < lincs_order; ++ord) {
        [enc setComputePipelineState:ctx.pso_lincs_clear];
        [enc setBuffer:atom_tmp_buf offset:0 atIndex:0];
        [enc setBytes:&u length:sizeof(u) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(ng_a, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:ctx.pso_lincs_scatter];
        [enc setBuffer:cons_buf offset:0 atIndex:0];
        [enc setBuffer:bdir_buf offset:0 atIndex:1];
        [enc setBuffer:v_buf offset:0 atIndex:2];
        [enc setBuffer:invm_buf offset:0 atIndex:3];
        [enc setBuffer:atom_tmp_buf offset:0 atIndex:4];
        [enc setBytes:&u length:sizeof(u) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ng_c, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:ctx.pso_lincs_gather];
        [enc setBuffer:cons_buf offset:0 atIndex:0];
        [enc setBuffer:bdir_buf offset:0 atIndex:1];
        [enc setBuffer:atom_tmp_buf offset:0 atIndex:2];
        [enc setBuffer:v_buf offset:0 atIndex:3];
        [enc setBuffer:w_buf offset:0 atIndex:4];
        [enc setBytes:&u length:sizeof(u) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ng_c, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    [enc setComputePipelineState:ctx.pso_lincs_clear];
    [enc setBuffer:atom_tmp_buf offset:0 atIndex:0];
    [enc setBytes:&u length:sizeof(u) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(ng_a, 1, 1) threadsPerThreadgroup:tg];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:ctx.pso_lincs_scatter];
    [enc setBuffer:cons_buf offset:0 atIndex:0];
    [enc setBuffer:bdir_buf offset:0 atIndex:1];
    [enc setBuffer:w_buf offset:0 atIndex:2];
    [enc setBuffer:invm_buf offset:0 atIndex:3];
    [enc setBuffer:atom_tmp_buf offset:0 atIndex:4];
    [enc setBytes:&u length:sizeof(u) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ng_c, 1, 1) threadsPerThreadgroup:tg];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:ctx.pso_lincs_apply];
    [enc setBuffer:vec_buf offset:0 atIndex:0];
    [enc setBuffer:atom_tmp_buf offset:0 atIndex:1];
    [enc setBytes:&u length:sizeof(u) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(ng_a, 1, 1) threadsPerThreadgroup:tg];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

XBT_GPU_EXPORT int32_t xbt_gpu_biomol_lincs_positions(
    size_t n_atoms,
    size_t n_constraints,
    const int32_t* cons_ij,
    const double* cons_d0,
    const double* inv_mass,
    double* pos_xyz,
    const double* pos_ref_xyz,
    const double* box_col9_opt,
    int32_t n_iter,
    int32_t lincs_order
) {
    if (n_constraints == 0) return 1;
    if (n_atoms == 0 || !cons_ij || !cons_d0 || !inv_mass || !pos_xyz || !pos_ref_xyz) return 0;

    BiomolMetalContext& ctx = get_ctx();
    if (!ctx.ensure_init()) return 0;

    const int32_t eff_iter = (n_iter > 0) ? n_iter : 2;
    const int32_t eff_ord  = (lincs_order > 0) ? lincs_order : 4;
    const HostBoxInfo box = parse_box_col9(box_col9_opt);

    std::lock_guard<std::mutex> lk(ctx.scratch_mtx);
    ensure_lincs_buffers(ctx, n_atoms, n_constraints);

    Float4* pr = static_cast<Float4*>([ctx.lincs_pos_ref contents]);
    Float4* pp = static_cast<Float4*>([ctx.lincs_pos contents]);
    float* im  = static_cast<float*>([ctx.lincs_invm contents]);
    for (size_t a = 0; a < n_atoms; ++a) {
        pr[a] = Float4{static_cast<float>(pos_ref_xyz[3*a]), static_cast<float>(pos_ref_xyz[3*a+1]), static_cast<float>(pos_ref_xyz[3*a+2]), 0.0f};
        pp[a] = Float4{static_cast<float>(pos_xyz[3*a]), static_cast<float>(pos_xyz[3*a+1]), static_cast<float>(pos_xyz[3*a+2]), 0.0f};
        im[a] = static_cast<float>(inv_mass[a]);
    }

    LincsConstraint* lc = static_cast<LincsConstraint*>([ctx.lincs_cons contents]);
    for (size_t k = 0; k < n_constraints; ++k) {
        const uint32_t i = static_cast<uint32_t>(cons_ij[2 * k + 0]);
        const uint32_t j = static_cast<uint32_t>(cons_ij[2 * k + 1]);
        const double wi = inv_mass[i];
        const double wj = inv_mass[j];
        const double sk = (wi + wj > 0.0) ? (1.0 / std::sqrt(wi + wj)) : 0.0;
        lc[k] = LincsConstraint{i, j, static_cast<float>(cons_d0[k]), static_cast<float>(sk)};
    }

    LincsUniforms u{};
    u.n_atoms = static_cast<uint32_t>(n_atoms);
    u.n_constraints = static_cast<uint32_t>(n_constraints);
    u.box = box.gpu;

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        encode_lincs_solve(enc, ctx, ctx.lincs_pos_ref, ctx.lincs_pos, ctx.lincs_vel, ctx.lincs_invm,
                           ctx.lincs_atom_tmp, ctx.lincs_cons, ctx.lincs_bdir, ctx.lincs_rhs, ctx.lincs_w, ctx.lincs_v,
                           ctx.lincs_pos, u, 0u, eff_ord);
        for (int32_t it = 0; it < eff_iter; ++it) {
            encode_lincs_solve(enc, ctx, ctx.lincs_pos_ref, ctx.lincs_pos, ctx.lincs_vel, ctx.lincs_invm,
                               ctx.lincs_atom_tmp, ctx.lincs_cons, ctx.lincs_bdir, ctx.lincs_rhs, ctx.lincs_w, ctx.lincs_v,
                               ctx.lincs_pos, u, 1u, eff_ord);
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    const Float4* po = static_cast<const Float4*>([ctx.lincs_pos contents]);
    for (size_t a = 0; a < n_atoms; ++a) {
        pos_xyz[3 * a + 0] = static_cast<double>(po[a].x);
        pos_xyz[3 * a + 1] = static_cast<double>(po[a].y);
        pos_xyz[3 * a + 2] = static_cast<double>(po[a].z);
    }
    return 1;
}

XBT_GPU_EXPORT int32_t xbt_gpu_biomol_lincs_velocities(
    size_t n_atoms,
    size_t n_constraints,
    const int32_t* cons_ij,
    const double* inv_mass,
    const double* pos_xyz,
    double* vel_xyz,
    const double* box_col9_opt,
    int32_t lincs_order
) {
    if (n_constraints == 0) return 1;
    if (n_atoms == 0 || !cons_ij || !inv_mass || !pos_xyz || !vel_xyz) return 0;

    BiomolMetalContext& ctx = get_ctx();
    if (!ctx.ensure_init()) return 0;

    const int32_t eff_ord = (lincs_order > 0) ? lincs_order : 4;
    const HostBoxInfo box = parse_box_col9(box_col9_opt);

    std::lock_guard<std::mutex> lk(ctx.scratch_mtx);
    ensure_lincs_buffers(ctx, n_atoms, n_constraints);

    Float4* pp = static_cast<Float4*>([ctx.lincs_pos contents]);
    Float4* pv = static_cast<Float4*>([ctx.lincs_vel contents]);
    float* im  = static_cast<float*>([ctx.lincs_invm contents]);
    for (size_t a = 0; a < n_atoms; ++a) {
        pp[a] = Float4{static_cast<float>(pos_xyz[3*a]), static_cast<float>(pos_xyz[3*a+1]), static_cast<float>(pos_xyz[3*a+2]), 0.0f};
        pv[a] = Float4{static_cast<float>(vel_xyz[3*a]), static_cast<float>(vel_xyz[3*a+1]), static_cast<float>(vel_xyz[3*a+2]), 0.0f};
        im[a] = static_cast<float>(inv_mass[a]);
    }

    LincsConstraint* lc = static_cast<LincsConstraint*>([ctx.lincs_cons contents]);
    for (size_t k = 0; k < n_constraints; ++k) {
        const uint32_t i = static_cast<uint32_t>(cons_ij[2 * k + 0]);
        const uint32_t j = static_cast<uint32_t>(cons_ij[2 * k + 1]);
        const double wi = inv_mass[i];
        const double wj = inv_mass[j];
        const double sk = (wi + wj > 0.0) ? (1.0 / std::sqrt(wi + wj)) : 0.0;
        lc[k] = LincsConstraint{i, j, 0.0f, static_cast<float>(sk)};
    }

    LincsUniforms u{};
    u.n_atoms = static_cast<uint32_t>(n_atoms);
    u.n_constraints = static_cast<uint32_t>(n_constraints);
    u.box = box.gpu;

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        encode_lincs_solve(enc, ctx, ctx.lincs_pos_ref, ctx.lincs_pos, ctx.lincs_vel, ctx.lincs_invm,
                           ctx.lincs_atom_tmp, ctx.lincs_cons, ctx.lincs_bdir, ctx.lincs_rhs, ctx.lincs_w, ctx.lincs_v,
                           ctx.lincs_vel, u, 2u, eff_ord);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    const Float4* vo = static_cast<const Float4*>([ctx.lincs_vel contents]);
    for (size_t a = 0; a < n_atoms; ++a) {
        vel_xyz[3 * a + 0] = static_cast<double>(vo[a].x);
        vel_xyz[3 * a + 1] = static_cast<double>(vo[a].y);
        vel_xyz[3 * a + 2] = static_cast<double>(vo[a].z);
    }
    return 1;
}

// -----------------------------------------------------------------------------
// 3. PME Electrostatics Exports
// -----------------------------------------------------------------------------

XBT_GPU_EXPORT void* xbt_gpu_biomol_pme_create(
    size_t n_atoms,
    const double* charges,
    const double* sigma,
    const double* epsilon,
    double rcut,
    double alpha,
    int32_t nx,
    int32_t ny,
    int32_t nz,
    size_t n_excl,
    const uint64_t* excl_keys,
    const double* w_lj_opt,
    const double* w_coul_opt
) {
    if (n_atoms == 0 || !charges || !sigma || !epsilon || rcut <= 0.0 || alpha <= 0.0) return nullptr;
    BiomolMetalContext& ctx = get_ctx();
    if (!ctx.ensure_init()) return nullptr;

    auto plan = std::make_unique<BiomolPmePlan>();
    plan->n_atoms = n_atoms;
    plan->rcut = rcut;
    plan->alpha = alpha;
    plan->nx = next_pow2_min4(nx);
    plan->ny = next_pow2_min4(ny);
    plan->nz = next_pow2_min4(nz);
    plan->log2_nx = ilog2_pow2(plan->nx);
    plan->log2_ny = ilog2_pow2(plan->ny);
    plan->log2_nz = ilog2_pow2(plan->nz);
    plan->ngrid = static_cast<size_t>(plan->nx) * static_cast<size_t>(plan->ny) * static_cast<size_t>(plan->nz);

    const uint32_t max_log2 = std::max({plan->log2_nx, plan->log2_ny, plan->log2_nz});
    plan->fft_setup = vDSP_create_fftsetup(max_log2, kFFTRadix2);
    if (!plan->fft_setup) return nullptr;

    plan->charges.assign(charges, charges + n_atoms);
    plan->sigma.assign(sigma, sigma + n_atoms);
    plan->epsilon.assign(epsilon, epsilon + n_atoms);
    plan->ref_pos.resize(3 * n_atoms, 0.0);

    // Parse sorted excl_keys: (lo1 << 32) | hi1 (1-based indices)
    plan->excl_ptr.assign(n_atoms + 1, 0u);
    if (n_excl > 0 && excl_keys) {
        plan->excl_records.reserve(n_excl);
        for (size_t k = 0; k < n_excl; ++k) {
            const uint64_t key = excl_keys[k];
            const uint32_t lo1 = static_cast<uint32_t>(key >> 32);
            const uint32_t hi1 = static_cast<uint32_t>(key & 0xFFFFFFFFu);
            if (lo1 == 0 || hi1 == 0 || lo1 > n_atoms || hi1 > n_atoms || lo1 == hi1) continue;
            const uint32_t i = std::min(lo1, hi1) - 1u;
            const uint32_t j = std::max(lo1, hi1) - 1u;
            const float wl = w_lj_opt   ? static_cast<float>(w_lj_opt[k])   : 0.0f;
            const float wc = w_coul_opt ? static_cast<float>(w_coul_opt[k]) : 0.0f;
            plan->excl_records.push_back(ExclPairRecord{i, j, wl, wc});
            plan->excl_ptr[i + 1]++;
        }
        for (size_t i = 0; i < n_atoms; ++i) {
            plan->excl_ptr[i + 1] += plan->excl_ptr[i];
        }
        plan->excl_adj_j.resize(plan->excl_records.size());
        std::vector<uint32_t> cursors = plan->excl_ptr;
        for (const auto& r : plan->excl_records) {
            plan->excl_adj_j[cursors[r.i]++] = r.j;
        }
        for (size_t i = 0; i < n_atoms; ++i) {
            std::sort(plan->excl_adj_j.begin() + plan->excl_ptr[i],
                      plan->excl_adj_j.begin() + plan->excl_ptr[i + 1]);
        }
    }

    const size_t ng_atoms = num_groups_for(n_atoms);
    const size_t ng_grid  = num_groups_for(plan->ngrid);
    const size_t ng_excl  = plan->excl_records.empty() ? 1 : num_groups_for(plan->excl_records.size());

    plan->do_coul_default = false;
    plan->do_lj_default = false;
    for (size_t i = 0; i < n_atoms; ++i) {
        if (charges[i] != 0.0) plan->do_coul_default = true;
        if (epsilon[i] > 0.0) plan->do_lj_default = true;
    }

    @autoreleasepool {
        plan->buf_pos_q = alloc_shared(ctx.device, n_atoms * sizeof(Float4));
        plan->buf_sig_eps = alloc_shared(ctx.device, n_atoms * sizeof(Float2));
        plan->buf_forces = alloc_shared(ctx.device, 3 * n_atoms * sizeof(float));
        plan->buf_chg_grad = alloc_shared(ctx.device, n_atoms * sizeof(float));
        plan->buf_grid_re = alloc_shared(ctx.device, plan->ngrid * sizeof(float));
        plan->buf_grid_im = alloc_shared(ctx.device, plan->ngrid * sizeof(float));
        plan->buf_row_ptr = alloc_shared(ctx.device, (n_atoms + 1) * sizeof(uint32_t));
        plan->col_idx_elems = std::max<size_t>(n_atoms * 384, 4096);
        plan->col_idx_cap = plan->col_idx_elems * sizeof(uint32_t);
        plan->buf_col_idx = alloc_shared(ctx.device, plan->col_idx_cap);
        plan->buf_u_kspace = alloc_shared(ctx.device, ng_grid * sizeof(float));
        plan->buf_u_lj = alloc_shared(ctx.device, ng_atoms * sizeof(float));
        plan->buf_u_coul = alloc_shared(ctx.device, ng_atoms * sizeof(float));
        plan->buf_u_excl_lj = alloc_shared(ctx.device, ng_excl * sizeof(float));
        plan->buf_u_excl_coul = alloc_shared(ctx.device, ng_excl * sizeof(float));

        plan->buf_excl_ptr = alloc_shared(ctx.device, (n_atoms + 1) * sizeof(uint32_t));
        std::memcpy([plan->buf_excl_ptr contents], plan->excl_ptr.data(), (n_atoms + 1) * sizeof(uint32_t));
        plan->buf_excl_adj = alloc_shared(ctx.device, std::max<size_t>(plan->excl_adj_j.size(), 1) * sizeof(uint32_t));
        if (!plan->excl_adj_j.empty()) {
            std::memcpy([plan->buf_excl_adj contents], plan->excl_adj_j.data(), plan->excl_adj_j.size() * sizeof(uint32_t));
        }

        plan->buf_nl_state = alloc_shared(ctx.device, 4 * sizeof(uint32_t));
        uint32_t* nls = static_cast<uint32_t*>([plan->buf_nl_state contents]);
        nls[0] = 1u;
        nls[1] = 0u;
        nls[2] = 0u;
        nls[3] = static_cast<uint32_t>(plan->col_idx_elems);

        plan->buf_ref_pos = alloc_shared(ctx.device, n_atoms * sizeof(Float4));
        plan->buf_atom_cell = alloc_shared(ctx.device, n_atoms * sizeof(uint32_t));
        plan->buf_deg = alloc_shared(ctx.device, n_atoms * sizeof(uint32_t));
        plan->buf_scan_spine = alloc_shared(ctx.device, 257 * sizeof(uint32_t));
        plan->buf_cell_atoms = alloc_shared(ctx.device, n_atoms * sizeof(uint32_t));
        plan->buf_cell_pos = alloc_shared(ctx.device, n_atoms * sizeof(Float4));
        plan->ensure_cell_buffers(ctx.device, 1024u);

        if (!plan->excl_records.empty()) {
            plan->buf_excl = alloc_shared(ctx.device, plan->excl_records.size() * sizeof(ExclPairRecord));
            std::memcpy([plan->buf_excl contents], plan->excl_records.data(), plan->excl_records.size() * sizeof(ExclPairRecord));
        }

        Float2* se = static_cast<Float2*>([plan->buf_sig_eps contents]);
        for (size_t i = 0; i < n_atoms; ++i) {
            se[i] = Float2{static_cast<float>(sigma[i]), static_cast<float>(epsilon[i])};
        }
    }

    return plan.release();
}

XBT_GPU_EXPORT double xbt_gpu_biomol_pme_eval(
    void* plan_ptr,
    const double* pos_xyz,
    const double* box_col9,
    double* out_forces_xyz,
    double* out_terms5_opt
) {
    if (!plan_ptr || !pos_xyz || !box_col9) return 0.0;
    BiomolPmePlan& plan = *static_cast<BiomolPmePlan*>(plan_ptr);
    std::lock_guard<std::mutex> lk(plan.eval_mtx);

    const HostBoxInfo box = parse_box_col9(box_col9);
    const PmeEvalResult r = run_pme_internal(plan, pos_xyz, plan.charges.data(), box, true, true, false, nullptr, nullptr);

    if (out_forces_xyz) {
        const float* f = static_cast<const float*>([plan.buf_forces contents]);
        for (size_t i = 0; i < 3 * plan.n_atoms; ++i) {
            out_forces_xyz[i] = static_cast<double>(f[i]);
        }
    }
    if (out_terms5_opt) {
        out_terms5_opt[0] = r.u_lj + r.u_excl_lj;
        out_terms5_opt[1] = r.u_direct_coul;
        out_terms5_opt[2] = r.u_recip;
        out_terms5_opt[3] = r.u_self_bg;
        out_terms5_opt[4] = r.u_excl_coul;
    }
    return r.total();
}

XBT_GPU_EXPORT void xbt_gpu_biomol_pme_destroy(void* plan_ptr) {
    if (plan_ptr) delete static_cast<BiomolPmePlan*>(plan_ptr);
}

// -----------------------------------------------------------------------------
// 4. Alchemical Beutler Soft-Core LJ + Quadratic Two-PME Export
//    Convention: c = lam_elec in [0, 1] (1 = coupled, 0 = decoupled)
//                lam_lj in [0, 1] (1 = coupled, 0 = decoupled)
//    Exact PMEIdentity.lean split:
//      U_elec(c) = U_PME(q_env + c * q_lig) + (1 - c^2) * U_PME(q_lig)
//      dU_elec/dc = sum_{i in lig} q_i * phi_i(q_env + c * q_lig) - 2*c * U_PME(q_lig)
// -----------------------------------------------------------------------------

XBT_GPU_EXPORT double xbt_gpu_biomol_alchemical_eval(
    void* pme_plan_ptr,
    const double* pos_xyz,
    const double* box_col9,
    const int32_t* lig_mask,
    double lam_lj,
    double lam_elec,
    double alpha_sc,
    double* out_forces_xyz,
    double* out_terms5_opt
) {
    if (!pme_plan_ptr || !pos_xyz || !box_col9 || !lig_mask) return 0.0;
    BiomolPmePlan& plan = *static_cast<BiomolPmePlan*>(pme_plan_ptr);
    std::lock_guard<std::mutex> lk(plan.eval_mtx);

    BiomolMetalContext& ctx = get_ctx();
    if (!ctx.ensure_init()) return 0.0;

    const HostBoxInfo box = parse_box_col9(box_col9);
    if (!box.has_box || box.volume <= 1e-30) return 0.0;

    const size_t n = plan.n_atoms;
    const double eff_alpha_sc = (alpha_sc > 0.0) ? alpha_sc : 0.5;
    const double c = lam_elec;
    const double one_minus_c2 = 1.0 - c * c;

    std::vector<double> q1(n), q_lig(n);
    for (size_t i = 0; i < n; ++i) {
        const double qi = plan.charges[i];
        if (lig_mask[i] != 0) {
            q1[i] = c * qi;
            q_lig[i] = qi;
        } else {
            q1[i] = qi;
            q_lig[i] = 0.0;
        }
    }

    plan.tmp_forces_f.resize(3 * n);
    plan.tmp_forces2_f.resize(3 * n);
    plan.tmp_phi_f.resize(n);

    // 1. PME(q_env + c*q_lig) with charge potential phi_1
    const PmeEvalResult r1 = run_pme_internal(plan, pos_xyz, q1.data(), box, false, true, true, plan.tmp_forces_f.data(), plan.tmp_phi_f.data());

    // 2. PME(q_lig) (homogeneous degree 2 -> exact (1 - c^2) * U_PME(q_lig), singularity-free at c=1!)
    const PmeEvalResult r2 = run_pme_internal(plan, pos_xyz, q_lig.data(), box, false, true, false, plan.tmp_forces2_f.data(), nullptr);

    const double u_elec1 = r1.total();
    const double u_elec2 = r2.total();
    const double u_elec = u_elec1 + one_minus_c2 * u_elec2;

    double sum_q_phi = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (lig_mask[i] != 0) {
            sum_q_phi += plan.charges[i] * static_cast<double>(plan.tmp_phi_f[i]);
        }
    }
    const double du_elec = sum_q_phi - 2.0 * c * u_elec2;

    // 3. Soft-core cross-LJ + unscaled intra-group LJ on GPU (reusing plan CSR + exclusions)
    const size_t ng_atoms = num_groups_for(n);
    const size_t ng_excl  = plan.excl_records.empty() ? 0 : num_groups_for(plan.excl_records.size());
    @autoreleasepool {
        if (!plan.buf_lig_mask) {
            plan.buf_lig_mask       = alloc_shared(ctx.device, n * sizeof(int32_t));
            plan.buf_alch_ulj       = alloc_shared(ctx.device, ng_atoms * sizeof(float));
            plan.buf_alch_dulj      = alloc_shared(ctx.device, ng_atoms * sizeof(float));
            plan.buf_alch_excl_ulj  = alloc_shared(ctx.device, std::max<size_t>(ng_excl, 1) * sizeof(float));
            plan.buf_alch_excl_dulj = alloc_shared(ctx.device, std::max<size_t>(ng_excl, 1) * sizeof(float));
        }
        std::memcpy([plan.buf_lig_mask contents], lig_mask, n * sizeof(int32_t));
        std::memset([plan.buf_forces contents], 0, 3 * n * sizeof(float));

        AlchemUniforms au{};
        au.n_atoms = static_cast<uint32_t>(n);
        au.n_excl = static_cast<uint32_t>(plan.excl_records.size());
        au.rcut = static_cast<float>(plan.rcut);
        au.rc2 = static_cast<float>(plan.rcut * plan.rcut);
        au.lam_lj = static_cast<float>(lam_lj);
        au.one_minus_lam = static_cast<float>(1.0 - lam_lj);
        au.alpha_sc = static_cast<float>(eff_alpha_sc);
        au.box = box.gpu;

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:ctx.pso_alchem_lj_csr];
        [enc setBuffer:plan.buf_pos_q offset:0 atIndex:0];
        [enc setBuffer:plan.buf_sig_eps offset:0 atIndex:1];
        [enc setBuffer:plan.buf_lig_mask offset:0 atIndex:2];
        [enc setBuffer:plan.buf_row_ptr offset:0 atIndex:3];
        [enc setBuffer:plan.buf_col_idx offset:0 atIndex:4];
        [enc setBuffer:plan.buf_forces offset:0 atIndex:5];
        [enc setBuffer:plan.buf_alch_ulj offset:0 atIndex:6];
        [enc setBuffer:plan.buf_alch_dulj offset:0 atIndex:7];
        [enc setBytes:&au length:sizeof(au) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG_SIZE, 1, 1)];

        if (ng_excl > 0) {
            [enc setComputePipelineState:ctx.pso_alchem_lj_excl];
            [enc setBuffer:plan.buf_pos_q offset:0 atIndex:0];
            [enc setBuffer:plan.buf_sig_eps offset:0 atIndex:1];
            [enc setBuffer:plan.buf_lig_mask offset:0 atIndex:2];
            [enc setBuffer:plan.buf_excl offset:0 atIndex:3];
            [enc setBuffer:plan.buf_forces offset:0 atIndex:4];
            [enc setBuffer:plan.buf_alch_excl_ulj offset:0 atIndex:5];
            [enc setBuffer:plan.buf_alch_excl_dulj offset:0 atIndex:6];
            [enc setBytes:&au length:sizeof(au) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(ng_excl, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG_SIZE, 1, 1)];
        }

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    const double u_lj  = sum_partials_fp64(plan.buf_alch_ulj, ng_atoms) + (ng_excl > 0 ? sum_partials_fp64(plan.buf_alch_excl_ulj, ng_excl) : 0.0);
    const double du_lj = sum_partials_fp64(plan.buf_alch_dulj, ng_atoms) + (ng_excl > 0 ? sum_partials_fp64(plan.buf_alch_excl_dulj, ng_excl) : 0.0);
    const double u_tot = u_lj + u_elec;

    if (out_forces_xyz) {
        const float* flj = static_cast<const float*>([plan.buf_forces contents]);
        for (size_t i = 0; i < 3 * n; ++i) {
            out_forces_xyz[i] = static_cast<double>(flj[i])
                              + static_cast<double>(plan.tmp_forces_f[i])
                              + one_minus_c2 * static_cast<double>(plan.tmp_forces2_f[i]);
        }
    }
    if (out_terms5_opt) {
        out_terms5_opt[0] = u_tot;
        out_terms5_opt[1] = u_lj;
        out_terms5_opt[2] = u_elec;
        out_terms5_opt[3] = du_lj;
        out_terms5_opt[4] = du_elec;
    }
    return u_tot;
}

// -----------------------------------------------------------------------------
// 5. Verlet Kick-Drift Helper Export
// -----------------------------------------------------------------------------

XBT_GPU_EXPORT int32_t xbt_gpu_biomol_verlet_kick_drift(
    size_t n_atoms,
    double* pos_xyz,
    double* vel_xyz,
    const double* force_xyz,
    const double* inv_mass,
    double kick_dt,
    double drift_dt
) {
    if (n_atoms == 0) return 1;
    if (!pos_xyz || !vel_xyz || !inv_mass) return 0;
    if (kick_dt != 0.0 && !force_xyz) return 0;

    BiomolMetalContext& ctx = get_ctx();
    if (!ctx.ensure_init()) return 0;

    std::lock_guard<std::mutex> lk(ctx.scratch_mtx);
    if (!ctx.kd_pos || ctx.kd_atom_cap < n_atoms) {
        if (ctx.kd_pos) [ctx.kd_pos release];
        if (ctx.kd_vel) [ctx.kd_vel release];
        if (ctx.kd_f) [ctx.kd_f release];
        if (ctx.kd_invm) [ctx.kd_invm release];
        ctx.kd_atom_cap = n_atoms;
        ctx.kd_pos  = alloc_shared(ctx.device, 3 * n_atoms * sizeof(float));
        ctx.kd_vel  = alloc_shared(ctx.device, 3 * n_atoms * sizeof(float));
        ctx.kd_f    = alloc_shared(ctx.device, 3 * n_atoms * sizeof(float));
        ctx.kd_invm = alloc_shared(ctx.device, n_atoms * sizeof(float));
    }

    float* gp = static_cast<float*>([ctx.kd_pos contents]);
    float* gv = static_cast<float*>([ctx.kd_vel contents]);
    float* gf = static_cast<float*>([ctx.kd_f contents]);
    float* gm = static_cast<float*>([ctx.kd_invm contents]);
    for (size_t i = 0; i < 3 * n_atoms; ++i) {
        gp[i] = static_cast<float>(pos_xyz[i]);
        gv[i] = static_cast<float>(vel_xyz[i]);
        gf[i] = force_xyz ? static_cast<float>(force_xyz[i]) : 0.0f;
    }
    for (size_t i = 0; i < n_atoms; ++i) {
        gm[i] = static_cast<float>(inv_mass[i]);
    }

    VerletKdUniforms u{};
    u.n_atoms = static_cast<uint32_t>(n_atoms);
    u.kick_dt = static_cast<float>(kick_dt);
    u.drift_dt = static_cast<float>(drift_dt);

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx.pso_verlet_kd];
        [enc setBuffer:ctx.kd_pos offset:0 atIndex:0];
        [enc setBuffer:ctx.kd_vel offset:0 atIndex:1];
        [enc setBuffer:ctx.kd_f offset:0 atIndex:2];
        [enc setBuffer:ctx.kd_invm offset:0 atIndex:3];
        [enc setBytes:&u length:sizeof(u) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(num_groups_for(n_atoms), 1, 1) threadsPerThreadgroup:MTLSizeMake(TG_SIZE, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    for (size_t i = 0; i < 3 * n_atoms; ++i) {
        vel_xyz[i] = static_cast<double>(gv[i]);
        if (drift_dt != 0.0) pos_xyz[i] = static_cast<double>(gp[i]);
    }
    return 1;
}

// -----------------------------------------------------------------------------
// 6. Resident GPU Batched MD Runner
// -----------------------------------------------------------------------------

XBT_GPU_EXPORT int32_t xbt_gpu_biomol_md_batch_run(
    void* pme_plan_ptr,
    void* bonded_plan_ptr_opt,
    size_t n_atoms,
    double* io_pos_xyz,
    double* io_vel_xyz,
    const double* inv_mass,
    const double* box_col9,
    double dt_ps,
    size_t n_steps,
    size_t n_waters, const int32_t* settle_triples_opt, double d_oh, double d_hh, double m_o, double m_h,
    size_t n_lincs, const int32_t* lincs_ij_opt, const double* lincs_d0_opt, int32_t lincs_iter, int32_t lincs_order,
    double* out_last_energy,
    double* out_last_forces_xyz
) {
    if (!pme_plan_ptr || n_atoms == 0 || !io_pos_xyz || !io_vel_xyz || !inv_mass || !box_col9 || dt_ps <= 0.0) {
        return 0;
    }
    if (n_waters > 0 && (!settle_triples_opt || d_oh <= 0.0 || d_hh <= 0.0 || m_o <= 0.0 || m_h <= 0.0)) {
        return 0;
    }
    if (n_lincs > 0 && (!lincs_ij_opt || !lincs_d0_opt)) {
        return 0;
    }

    BiomolPmePlan& plan = *static_cast<BiomolPmePlan*>(pme_plan_ptr);
    if (n_atoms != plan.n_atoms) return 0;

    BiomolBondedPlan* bplan = bonded_plan_ptr_opt ? static_cast<BiomolBondedPlan*>(bonded_plan_ptr_opt) : nullptr;
    if (bplan && bplan->n_atoms != n_atoms) return 0;

    std::lock_guard<std::mutex> lk(plan.eval_mtx);
    std::unique_lock<std::mutex> blk = bplan ? std::unique_lock<std::mutex>(bplan->eval_mtx) : std::unique_lock<std::mutex>();

    BiomolMetalContext& ctx = get_ctx();
    if (!ctx.ensure_init()) return 0;

    const HostBoxInfo box = parse_box_col9(box_col9);
    if (!box.has_box || box.volume <= 1e-30) return 0;

    const bool has_constraints = (n_waters > 0) || (n_lincs > 0);
    const bool use_gpu_nl = (n_atoms >= 2 && n_atoms <= 65536);
    const bool use_gpu_fft = (std::max({plan.nx, plan.ny, plan.nz}) <= 256);
    const bool do_coul = plan.do_coul_default;
    const bool do_lj = plan.do_lj_default;

    // Ensure resident MD buffers on plan
    @autoreleasepool {
        if (!plan.buf_vel_invm) {
            plan.buf_vel_invm = alloc_shared(ctx.device, n_atoms * sizeof(Float4));
            plan.buf_pos_ref_step = alloc_shared(ctx.device, n_atoms * sizeof(Float4));
            plan.buf_pos_uncons = alloc_shared(ctx.device, n_atoms * sizeof(Float4));
            plan.buf_md_invm = alloc_shared(ctx.device, n_atoms * sizeof(float));
        }
        if (n_waters > 0 && (!plan.buf_settle_triples || plan.md_waters_cap < n_waters)) {
            if (plan.buf_settle_triples) [plan.buf_settle_triples release];
            plan.md_waters_cap = n_waters;
            plan.buf_settle_triples = alloc_shared(ctx.device, 3 * n_waters * sizeof(int32_t));
        }
        if (n_lincs > 0) {
            if (!plan.buf_md_lincs_atom_tmp) {
                plan.buf_md_lincs_atom_tmp = alloc_shared(ctx.device, 3 * n_atoms * sizeof(float));
            }
            if (!plan.buf_md_lincs_cons || plan.md_lincs_cap < n_lincs) {
                if (plan.buf_md_lincs_cons) [plan.buf_md_lincs_cons release];
                if (plan.buf_md_lincs_bdir) [plan.buf_md_lincs_bdir release];
                if (plan.buf_md_lincs_rhs) [plan.buf_md_lincs_rhs release];
                if (plan.buf_md_lincs_w) [plan.buf_md_lincs_w release];
                if (plan.buf_md_lincs_v) [plan.buf_md_lincs_v release];
                plan.md_lincs_cap = n_lincs;
                plan.buf_md_lincs_cons = alloc_shared(ctx.device, n_lincs * sizeof(LincsConstraint));
                plan.buf_md_lincs_bdir = alloc_shared(ctx.device, n_lincs * sizeof(Float4));
                plan.buf_md_lincs_rhs = alloc_shared(ctx.device, n_lincs * sizeof(float));
                plan.buf_md_lincs_w = alloc_shared(ctx.device, n_lincs * sizeof(float));
                plan.buf_md_lincs_v = alloc_shared(ctx.device, n_lincs * sizeof(float));
            }
        }
    }

    // Upload initial coordinates, charges, velocities, inverse masses, constraints once
    Float4* pq = static_cast<Float4*>([plan.buf_pos_q contents]);
    Float4* vi = static_cast<Float4*>([plan.buf_vel_invm contents]);
    float* im_buf = static_cast<float*>([plan.buf_md_invm contents]);
    double sum_q = 0.0, sum_q2 = 0.0;
    for (size_t i = 0; i < n_atoms; ++i) {
        const double qi = plan.charges[i];
        sum_q += qi;
        sum_q2 += qi * qi;
        pq[i] = Float4{
            static_cast<float>(io_pos_xyz[3 * i + 0]),
            static_cast<float>(io_pos_xyz[3 * i + 1]),
            static_cast<float>(io_pos_xyz[3 * i + 2]),
            static_cast<float>(qi)
        };
        vi[i] = Float4{
            static_cast<float>(io_vel_xyz[3 * i + 0]),
            static_cast<float>(io_vel_xyz[3 * i + 1]),
            static_cast<float>(io_vel_xyz[3 * i + 2]),
            static_cast<float>(inv_mass[i])
        };
        im_buf[i] = static_cast<float>(inv_mass[i]);
    }

    SettleResUniforms settle_u{};
    if (n_waters > 0) {
        std::memcpy([plan.buf_settle_triples contents], settle_triples_opt, 3 * n_waters * sizeof(int32_t));
        const double rc = 0.5 * d_hh;
        const double rb_full = std::sqrt(std::max(0.0, d_oh * d_oh - rc * rc));
        const double mt = m_o + 2.0 * m_h;
        const double ra = rb_full * (2.0 * m_h) / mt;
        const double rb = rb_full - ra;
        settle_u.n_waters = static_cast<uint32_t>(n_waters);
        settle_u.d_oh = static_cast<float>(d_oh);
        settle_u.d_hh = static_cast<float>(d_hh);
        settle_u.m_o = static_cast<float>(m_o);
        settle_u.m_h = static_cast<float>(m_h);
        settle_u.ra = static_cast<float>(ra);
        settle_u.rb = static_cast<float>(rb);
        settle_u.rc = static_cast<float>(rc);
        settle_u.inv_mo = static_cast<float>(1.0 / m_o);
        settle_u.inv_mh = static_cast<float>(1.0 / m_h);
        settle_u.box = box.gpu;
    }

    const int32_t eff_lincs_iter = (lincs_iter > 0) ? lincs_iter : 2;
    const int32_t eff_lincs_ord  = (lincs_order > 0) ? lincs_order : 4;
    LincsUniforms lincs_u{};
    if (n_lincs > 0) {
        LincsConstraint* lc = static_cast<LincsConstraint*>([plan.buf_md_lincs_cons contents]);
        for (size_t k = 0; k < n_lincs; ++k) {
            const uint32_t ia = static_cast<uint32_t>(lincs_ij_opt[2 * k + 0]);
            const uint32_t ja = static_cast<uint32_t>(lincs_ij_opt[2 * k + 1]);
            const double wi = inv_mass[ia];
            const double wj = inv_mass[ja];
            const double sk = (wi + wj > 0.0) ? (1.0 / std::sqrt(wi + wj)) : 0.0;
            lc[k] = LincsConstraint{ia, ja, static_cast<float>(lincs_d0_opt[k]), static_cast<float>(sk)};
        }
        lincs_u.n_atoms = static_cast<uint32_t>(n_atoms);
        lincs_u.n_constraints = static_cast<uint32_t>(n_lincs);
        lincs_u.box = box.gpu;
    }

    const size_t ng_atoms = num_groups_for(n_atoms);
    const size_t ng_grid  = num_groups_for(plan.ngrid);
    const size_t ng_excl  = plan.excl_records.empty() ? 0 : num_groups_for(plan.excl_records.size());
    const size_t ng_3n    = num_groups_for(3 * n_atoms);
    const size_t ng_wat   = num_groups_for(n_waters);
    const MTLSize tg      = MTLSizeMake(TG_SIZE, 1, 1);

    PmeGridUniforms gu{};
    gu.n_atoms = static_cast<uint32_t>(n_atoms);
    gu.nx = plan.nx;
    gu.ny = plan.ny;
    gu.nz = plan.nz;
    gu.k_coul = static_cast<float>(K_COUL_VAL);
    gu.four_pi_over_v = static_cast<float>(4.0 * PI_VAL / box.volume);
    gu.inv_4a2 = static_cast<float>(1.0 / (4.0 * plan.alpha * plan.alpha));
    gu.inv_ngrid = static_cast<float>(1.0 / static_cast<double>(plan.ngrid));
    for (int k = 0; k < 9; ++k) gu.Hinv[k] = box.gpu.Hinv[k];

    PmeDirectUniforms du{};
    du.n_atoms = static_cast<uint32_t>(n_atoms);
    du.n_excl = static_cast<uint32_t>(plan.excl_records.size());
    du.do_lj = do_lj ? 1u : 0u;
    du.do_coul = do_coul ? 1u : 0u;
    du.rcut = static_cast<float>(plan.rcut);
    du.rc2 = static_cast<float>(plan.rcut * plan.rcut);
    du.alpha = static_cast<float>(plan.alpha);
    du.k_coul = static_cast<float>(K_COUL_VAL);
    du.two_a_over_sqrtpi = static_cast<float>(2.0 * plan.alpha / SQRT_PI_VAL);
    du.box = box.gpu;

    double eff_skin = 0.0;
    bool can_use_cells = false;
    NlUniforms nlu{};
    if (use_gpu_nl) {
        prepare_nl_params(ctx, plan, box, eff_skin, can_use_cells, nlu);
    } else {
        plan.ensure_neighbor_list(ctx.device, io_pos_xyz, box);
    }

    auto encode_step_forces = [&](id<MTLComputeCommandEncoder> enc, const NlUniforms& step_nlu) {
        const uint32_t nf = static_cast<uint32_t>(3 * n_atoms);
        [enc setComputePipelineState:ctx.pso_zero_forces];
        [enc setBuffer:plan.buf_forces offset:0 atIndex:0];
        [enc setBytes:&nf length:sizeof(nf) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(ng_3n, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (use_gpu_nl) {
            encode_gpu_nl_build(enc, ctx, plan, step_nlu, can_use_cells);
        }

        if (do_lj || do_coul) {
            encode_pme_gpu_forces(enc, ctx, plan, gu, du, do_coul, false);
        }
        if (bplan) {
            encode_bonded_into_forces(enc, ctx, *bplan, plan.buf_pos_q, plan.buf_forces, box.gpu);
        }
    };

    auto run_step_forces_with_vdsp_fallback = [&](const NlUniforms& step_nlu) {
        @autoreleasepool {
            if (use_gpu_nl) {
                id<MTLCommandBuffer> cmd0 = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc0 = [cmd0 computeCommandEncoder];
                encode_gpu_nl_build(enc0, ctx, plan, step_nlu, can_use_cells);
                [enc0 endEncoding];
                [cmd0 commit];
                [cmd0 waitUntilCompleted];
            }
            if (do_coul) {
                id<MTLCommandBuffer> cmd1 = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 = [cmd1 computeCommandEncoder];
                [enc1 setComputePipelineState:ctx.pso_pme_clear];
                [enc1 setBuffer:plan.buf_grid_re offset:0 atIndex:0];
                [enc1 setBuffer:plan.buf_grid_im offset:0 atIndex:1];
                [enc1 setBytes:&gu length:sizeof(gu) atIndex:2];
                [enc1 dispatchThreadgroups:MTLSizeMake(ng_grid, 1, 1) threadsPerThreadgroup:tg];
                [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc1 setComputePipelineState:ctx.pso_pme_spread];
                [enc1 setBuffer:plan.buf_pos_q offset:0 atIndex:0];
                [enc1 setBuffer:plan.buf_grid_re offset:0 atIndex:1];
                [enc1 setBytes:&gu length:sizeof(gu) atIndex:2];
                [enc1 dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
                [enc1 endEncoding];
                [cmd1 commit];
                [cmd1 waitUntilCompleted];

                plan.vdsp_fft3d(kFFTDirection_Forward);

                id<MTLCommandBuffer> cmd2 = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = [cmd2 computeCommandEncoder];
                [enc2 setComputePipelineState:ctx.pso_pme_kspace];
                [enc2 setBuffer:plan.buf_grid_re offset:0 atIndex:0];
                [enc2 setBuffer:plan.buf_grid_im offset:0 atIndex:1];
                [enc2 setBuffer:plan.buf_u_kspace offset:0 atIndex:2];
                [enc2 setBytes:&gu length:sizeof(gu) atIndex:3];
                [enc2 dispatchThreadgroups:MTLSizeMake(ng_grid, 1, 1) threadsPerThreadgroup:tg];
                [enc2 endEncoding];
                [cmd2 commit];
                [cmd2 waitUntilCompleted];

                plan.vdsp_fft3d(kFFTDirection_Inverse);
            }
            id<MTLCommandBuffer> cmd3 = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc3 = [cmd3 computeCommandEncoder];
            const uint32_t nf = static_cast<uint32_t>(3 * n_atoms);
            [enc3 setComputePipelineState:ctx.pso_zero_forces];
            [enc3 setBuffer:plan.buf_forces offset:0 atIndex:0];
            [enc3 setBytes:&nf length:sizeof(nf) atIndex:1];
            [enc3 dispatchThreadgroups:MTLSizeMake(ng_3n, 1, 1) threadsPerThreadgroup:tg];
            [enc3 memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (do_coul) {
                [enc3 setComputePipelineState:ctx.pso_pme_gather];
                [enc3 setBuffer:plan.buf_pos_q offset:0 atIndex:0];
                [enc3 setBuffer:plan.buf_grid_re offset:0 atIndex:1];
                [enc3 setBuffer:plan.buf_forces offset:0 atIndex:2];
                [enc3 setBuffer:nil offset:0 atIndex:3];
                [enc3 setBytes:&gu length:sizeof(gu) atIndex:4];
                [enc3 dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
            }
            if (do_lj || do_coul) {
                [enc3 setComputePipelineState:ctx.pso_pme_direct];
                [enc3 setBuffer:plan.buf_pos_q offset:0 atIndex:0];
                [enc3 setBuffer:plan.buf_sig_eps offset:0 atIndex:1];
                [enc3 setBuffer:plan.buf_row_ptr offset:0 atIndex:2];
                [enc3 setBuffer:plan.buf_col_idx offset:0 atIndex:3];
                [enc3 setBuffer:plan.buf_forces offset:0 atIndex:4];
                [enc3 setBuffer:nil offset:0 atIndex:5];
                [enc3 setBuffer:plan.buf_u_lj offset:0 atIndex:6];
                [enc3 setBuffer:plan.buf_u_coul offset:0 atIndex:7];
                [enc3 setBytes:&du length:sizeof(du) atIndex:8];
                [enc3 dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
                if (ng_excl > 0) {
                    [enc3 setComputePipelineState:ctx.pso_pme_excl];
                    [enc3 setBuffer:plan.buf_pos_q offset:0 atIndex:0];
                    [enc3 setBuffer:plan.buf_sig_eps offset:0 atIndex:1];
                    [enc3 setBuffer:plan.buf_excl offset:0 atIndex:2];
                    [enc3 setBuffer:plan.buf_forces offset:0 atIndex:3];
                    [enc3 setBuffer:nil offset:0 atIndex:4];
                    [enc3 setBuffer:plan.buf_u_excl_lj offset:0 atIndex:5];
                    [enc3 setBuffer:plan.buf_u_excl_coul offset:0 atIndex:6];
                    [enc3 setBytes:&du length:sizeof(du) atIndex:7];
                    [enc3 dispatchThreadgroups:MTLSizeMake(ng_excl, 1, 1) threadsPerThreadgroup:tg];
                }
            }
            if (bplan) {
                encode_bonded_into_forces(enc3, ctx, *bplan, plan.buf_pos_q, plan.buf_forces, box.gpu);
            }
            [enc3 endEncoding];
            [cmd3 commit];
            [cmd3 waitUntilCompleted];
        }
    };

    // Step 0: initial force evaluation (ensures NL & col_cap are valid before batch chunks)
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (use_gpu_nl) {
            uint32_t* nls = static_cast<uint32_t*>([plan.buf_nl_state contents]);
            if (attempt > 0 || nlu.force_rebuild != 0u) {
                nls[0] = 1u;
                nlu.force_rebuild = 1u;
            }
            nls[1] = 0u;
            nls[3] = static_cast<uint32_t>(plan.col_idx_elems);
        }
        if (use_gpu_fft) {
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                encode_step_forces(enc, nlu);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
            }
        } else {
            run_step_forces_with_vdsp_fallback(nlu);
        }
        if (use_gpu_nl && handle_nl_overflow_if_needed(ctx, plan)) {
            continue;
        }
        break;
    }

    if (use_gpu_nl) {
        plan.list_valid = true;
        plan.cached_box = box;
        plan.skin = eff_skin;
    }

    // MD integration loop in chunks of up to 20 steps per Metal command buffer
    const float half_dt = static_cast<float>(0.5 * dt_ps);
    const float full_dt = static_cast<float>(dt_ps);
    const float inv_dt  = static_cast<float>(1.0 / dt_ps);
    const VerletKdResUniforms kd_u1{static_cast<uint32_t>(n_atoms), half_dt, full_dt, has_constraints ? 1u : 0u};
    const VerletKdResUniforms kd_u2{static_cast<uint32_t>(n_atoms), half_dt, 0.0f, 0u};
    const VerletKdResUniforms rattle_u{static_cast<uint32_t>(n_atoms), inv_dt, 0.0f, 0u};

    NlUniforms step_nlu = nlu;
    step_nlu.force_rebuild = (eff_skin == 0.0) ? 1u : 0u;

    const size_t chunk_size = use_gpu_fft ? 20 : 1;

    auto encode_half_kick_drift_cons = [&](id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:ctx.pso_verlet_kd_posq];
        [enc setBuffer:plan.buf_pos_q offset:0 atIndex:0];
        [enc setBuffer:plan.buf_vel_invm offset:0 atIndex:1];
        [enc setBuffer:plan.buf_forces offset:0 atIndex:2];
        [enc setBuffer:plan.buf_pos_ref_step offset:0 atIndex:3];
        [enc setBuffer:plan.buf_pos_uncons offset:0 atIndex:4];
        [enc setBytes:&kd_u1 length:sizeof(kd_u1) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (has_constraints) {
            if (n_waters > 0) {
                [enc setComputePipelineState:ctx.pso_settle_pos_res];
                [enc setBuffer:plan.buf_pos_q offset:0 atIndex:0];
                [enc setBuffer:plan.buf_pos_ref_step offset:0 atIndex:1];
                [enc setBuffer:plan.buf_settle_triples offset:0 atIndex:2];
                [enc setBytes:&settle_u length:sizeof(settle_u) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(ng_wat, 1, 1) threadsPerThreadgroup:tg];
                if (n_lincs > 0) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
            if (n_lincs > 0) {
                encode_lincs_solve(
                    enc, ctx, plan.buf_pos_ref_step, plan.buf_pos_q, plan.buf_vel_invm,
                    plan.buf_md_invm, plan.buf_md_lincs_atom_tmp, plan.buf_md_lincs_cons,
                    plan.buf_md_lincs_bdir, plan.buf_md_lincs_rhs, plan.buf_md_lincs_w,
                    plan.buf_md_lincs_v, plan.buf_pos_q, lincs_u, 0u, eff_lincs_ord
                );
                for (int32_t it = 0; it < eff_lincs_iter; ++it) {
                    encode_lincs_solve(
                        enc, ctx, plan.buf_pos_ref_step, plan.buf_pos_q, plan.buf_vel_invm,
                        plan.buf_md_invm, plan.buf_md_lincs_atom_tmp, plan.buf_md_lincs_cons,
                        plan.buf_md_lincs_bdir, plan.buf_md_lincs_rhs, plan.buf_md_lincs_w,
                        plan.buf_md_lincs_v, plan.buf_pos_q, lincs_u, 1u, eff_lincs_ord
                    );
                }
            } else {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            [enc setComputePipelineState:ctx.pso_rattle_vel_fix];
            [enc setBuffer:plan.buf_pos_q offset:0 atIndex:0];
            [enc setBuffer:plan.buf_pos_uncons offset:0 atIndex:1];
            [enc setBuffer:plan.buf_vel_invm offset:0 atIndex:2];
            [enc setBytes:&rattle_u length:sizeof(rattle_u) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    };

    auto encode_second_half_kick_cons = [&](id<MTLComputeCommandEncoder> enc) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:ctx.pso_verlet_kd_posq];
        [enc setBuffer:plan.buf_pos_q offset:0 atIndex:0];
        [enc setBuffer:plan.buf_vel_invm offset:0 atIndex:1];
        [enc setBuffer:plan.buf_forces offset:0 atIndex:2];
        [enc setBuffer:plan.buf_pos_ref_step offset:0 atIndex:3];
        [enc setBuffer:plan.buf_pos_uncons offset:0 atIndex:4];
        [enc setBytes:&kd_u2 length:sizeof(kd_u2) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ng_atoms, 1, 1) threadsPerThreadgroup:tg];

        if (has_constraints) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (n_waters > 0) {
                [enc setComputePipelineState:ctx.pso_settle_vel_res];
                [enc setBuffer:plan.buf_pos_q offset:0 atIndex:0];
                [enc setBuffer:plan.buf_vel_invm offset:0 atIndex:1];
                [enc setBuffer:plan.buf_settle_triples offset:0 atIndex:2];
                [enc setBytes:&settle_u length:sizeof(settle_u) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(ng_wat, 1, 1) threadsPerThreadgroup:tg];
                if (n_lincs > 0) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
            if (n_lincs > 0) {
                encode_lincs_solve(
                    enc, ctx, plan.buf_pos_ref_step, plan.buf_pos_q, plan.buf_vel_invm,
                    plan.buf_md_invm, plan.buf_md_lincs_atom_tmp, plan.buf_md_lincs_cons,
                    plan.buf_md_lincs_bdir, plan.buf_md_lincs_rhs, plan.buf_md_lincs_w,
                    plan.buf_md_lincs_v, plan.buf_vel_invm, lincs_u, 2u, eff_lincs_ord
                );
            }
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };

    for (size_t step_base = 0; step_base < n_steps; step_base += chunk_size) {
        const size_t chunk_end = std::min(n_steps, step_base + chunk_size);
        if (use_gpu_fft) {
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                for (size_t s = step_base; s < chunk_end; ++s) {
                    encode_half_kick_drift_cons(enc);
                    encode_step_forces(enc, step_nlu);
                    encode_second_half_kick_cons(enc);
                }
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
            }
        } else {
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                encode_half_kick_drift_cons(enc);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
            }
            run_step_forces_with_vdsp_fallback(step_nlu);
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                encode_second_half_kick_cons(enc);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
            }
        }

        if (use_gpu_nl) {
            handle_nl_overflow_if_needed(ctx, plan);
        }
    }

    // Read final positions, velocities, forces, and energy back to host
    const Float4* pq_out = static_cast<const Float4*>([plan.buf_pos_q contents]);
    const Float4* vi_out = static_cast<const Float4*>([plan.buf_vel_invm contents]);
    const Float4* rp_out = static_cast<const Float4*>([plan.buf_ref_pos contents]);
    for (size_t i = 0; i < n_atoms; ++i) {
        io_pos_xyz[3 * i + 0] = static_cast<double>(pq_out[i].x);
        io_pos_xyz[3 * i + 1] = static_cast<double>(pq_out[i].y);
        io_pos_xyz[3 * i + 2] = static_cast<double>(pq_out[i].z);
        io_vel_xyz[3 * i + 0] = static_cast<double>(vi_out[i].x);
        io_vel_xyz[3 * i + 1] = static_cast<double>(vi_out[i].y);
        io_vel_xyz[3 * i + 2] = static_cast<double>(vi_out[i].z);
        plan.ref_pos[3 * i + 0] = static_cast<double>(rp_out[i].x);
        plan.ref_pos[3 * i + 1] = static_cast<double>(rp_out[i].y);
        plan.ref_pos[3 * i + 2] = static_cast<double>(rp_out[i].z);
    }

    if (out_last_forces_xyz) {
        const float* f_out = static_cast<const float*>([plan.buf_forces contents]);
        for (size_t i = 0; i < 3 * n_atoms; ++i) {
            out_last_forces_xyz[i] = static_cast<double>(f_out[i]);
        }
    }

    if (out_last_energy) {
        double e_tot = 0.0;
        if (do_coul) {
            const double u_self = -K_COUL_VAL * (plan.alpha / SQRT_PI_VAL) * sum_q2;
            const double u_bg   = -K_COUL_VAL * (PI_VAL / (2.0 * plan.alpha * plan.alpha * box.volume)) * (sum_q * sum_q);
            e_tot += sum_partials_fp64(plan.buf_u_kspace, ng_grid);
            e_tot += sum_partials_fp64(plan.buf_u_coul, ng_atoms);
            if (ng_excl > 0) e_tot += sum_partials_fp64(plan.buf_u_excl_coul, ng_excl);
            e_tot += u_self + u_bg;
        }
        if (do_lj) {
            e_tot += sum_partials_fp64(plan.buf_u_lj, ng_atoms);
            if (ng_excl > 0) e_tot += sum_partials_fp64(plan.buf_u_excl_lj, ng_excl);
        }
        if (bplan) {
            e_tot += sum_partials_fp64(bplan->buf_u_bond, bplan->ng_bond);
            e_tot += sum_partials_fp64(bplan->buf_u_ang, bplan->ng_ang);
            e_tot += sum_partials_fp64(bplan->buf_u_tor, bplan->ng_tor);
            e_tot += sum_partials_fp64(bplan->buf_u_p14, bplan->ng_p14);
        }
        *out_last_energy = e_tot;
    }

    return 1;
}
