/**
 * @file trium_gpu_metal.mm
 * @brief Native Apple Metal GPU Backend for Trium-XBT & Biology MM
 *
 * Implements Zero-Copy Unified Memory (MTLResourceStorageModeShared) compute
 * pipelines compiled at runtime via Metal Shading Language:
 *   1. xbt_gpu_probe_device
 *   2. xbt_gpu_verlet_plan_create
 *   3. xbt_gpu_verlet_plan_eval
 *   4. xbt_gpu_verlet_plan_destroy
 *   5. xbt_gpu_verlet_plan_num_pairs
 *   6. xbt_gpu_ternary_matvec_dualrail
 *   7. xbt_gpu_msm_stencil27
 *   8. xbt_gpu_md_batch_run
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <chrono>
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

constexpr double SQRT_PI = 1.77245385090551602729816748334114518;
constexpr int DSF_N_TAB = 512;

struct alignas(4) VerletUniforms {
    uint32_t n_atoms;
    uint32_t do_lj;
    uint32_t do_coul;
    uint32_t use_lfs;
    uint32_t has_scaled;
    uint32_t has_box;
    uint32_t is_triclinic;
    uint32_t compute_virial;
    float rcut;
    float rc2;
    float inv_rc;
    float inv_rc2;
    float coulomb_prefactor;
    float Arc;
    float Brc;
    float du;
    float inv_du;
    float L0;
    float L1;
    float L2;
    float inv_L0;
    float inv_L1;
    float inv_L2;
    float _pad0;
    float H[9];
    float Hinv[9];
};

struct alignas(4) MatvecUniforms {
    uint32_t M;
    uint32_t K_words;
    uint32_t has_WP;
    uint32_t has_WN;
    uint32_t has_xP;
    uint32_t has_xN;
};

struct alignas(4) ReduceUniforms {
    uint32_t n_atoms;
    uint32_t n_nb_energies;
    uint32_t compute_virial;
    uint32_t has_bonded;
    uint32_t compute_ke;
};

struct alignas(4) IntegratorUniforms {
    uint32_t n_atoms;
    float kick_dt;
    float drift_dt;
    uint32_t _pad0;
};

struct Float4 {
    float x, y, z, w;
};

struct Float2 {
    float x, y;
};

static_assert(sizeof(Float4) == 16, "Float4 must be 16 bytes");
static_assert(sizeof(Float2) == 8, "Float2 must be 8 bytes");
static_assert(sizeof(VerletUniforms) == 42 * 4, "VerletUniforms layout mismatch");
static_assert(sizeof(ReduceUniforms) == 20, "ReduceUniforms layout mismatch");
static_assert(sizeof(IntegratorUniforms) == 16, "IntegratorUniforms layout mismatch");

static const char* METAL_SHADER_SOURCE = R"(
#include <metal_stdlib>
using namespace metal;

struct VerletUniforms {
    uint n_atoms;
    uint do_lj;
    uint do_coul;
    uint use_lfs;
    uint has_scaled;
    uint has_box;
    uint is_triclinic;
    uint compute_virial;
    float rcut;
    float rc2;
    float inv_rc;
    float inv_rc2;
    float coulomb_prefactor;
    float Arc;
    float Brc;
    float du;
    float inv_du;
    float L0;
    float L1;
    float L2;
    float inv_L0;
    float inv_L1;
    float inv_L2;
    float _pad0;
    float H[9];
    float Hinv[9];
};

struct MatvecUniforms {
    uint M;
    uint K_words;
    uint has_WP;
    uint has_WN;
    uint has_xP;
    uint has_xN;
};

struct ReduceUniforms {
    uint n_atoms;
    uint n_nb_energies;
    uint compute_virial;
    uint has_bonded;
    uint compute_ke;
};

struct IntegratorUniforms {
    uint n_atoms;
    float kick_dt;
    float drift_dt;
    uint _pad0;
};

inline float3 mic_disp(float dx0, float dy0, float dz0, constant VerletUniforms& u) {
    float dx = dx0;
    float dy = dy0;
    float dz = dz0;
    if (u.has_box != 0u) {
        if (u.is_triclinic == 0u) {
            dx = dx0 - u.L0 * rint(dx0 * u.inv_L0);
            dy = dy0 - u.L1 * rint(dy0 * u.inv_L1);
            dz = dz0 - u.L2 * rint(dz0 * u.inv_L2);
        } else {
            const float f0 = u.Hinv[0] * dx0 + u.Hinv[3] * dy0 + u.Hinv[6] * dz0;
            const float f1 = u.Hinv[1] * dx0 + u.Hinv[4] * dy0 + u.Hinv[7] * dz0;
            const float f2 = u.Hinv[2] * dx0 + u.Hinv[5] * dy0 + u.Hinv[8] * dz0;

            const float n0 = rint(f0);
            const float n1 = rint(f1);
            const float n2 = rint(f2);

            float bx = dx0 - (u.H[0] * n0 + u.H[3] * n1 + u.H[6] * n2);
            float by = dy0 - (u.H[1] * n0 + u.H[4] * n1 + u.H[7] * n2);
            float bz = dz0 - (u.H[2] * n0 + u.H[5] * n1 + u.H[8] * n2);
            float b2 = bx * bx + by * by + bz * bz;

            for (int da = -1; da <= 1; ++da) {
                for (int db = -1; db <= 1; ++db) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (da == 0 && db == 0 && dc == 0) continue;
                        const float na = n0 + (float)da;
                        const float nb = n1 + (float)db;
                        const float nc = n2 + (float)dc;
                        const float rx = dx0 - (u.H[0] * na + u.H[3] * nb + u.H[6] * nc);
                        const float ry = dy0 - (u.H[1] * na + u.H[4] * nb + u.H[7] * nc);
                        const float rz = dz0 - (u.H[2] * na + u.H[5] * nb + u.H[8] * nc);
                        const float r2c = rx * rx + ry * ry + rz * rz;
                        if (r2c < b2) {
                            b2 = r2c;
                            bx = rx;
                            by = ry;
                            bz = rz;
                        }
                    }
                }
            }
            dx = bx;
            dy = by;
            dz = bz;
        }
    }
    return float3(dx, dy, dz);
}


inline bool is_pair_excluded(
    uint a, uint b,
    device const ulong* excl_keys,
    uint n_excl
) {
    if (n_excl == 0u || excl_keys == nullptr) return false;
    if (a == 0xFFFFFFFFu || b == 0xFFFFFFFFu || a == b) return true;
    ulong a1 = (ulong)(a + 1u);
    ulong b1 = (ulong)(b + 1u);
    ulong key = (a < b) ? ((a1 << 32) | b1) : ((b1 << 32) | a1);
    int low = 0;
    int high = (int)n_excl - 1;
    while (low <= high) {
        int mid = (low + high) >> 1;
        ulong val = excl_keys[mid];
        if (val < key) low = mid + 1;
        else if (val > key) high = mid - 1;
        else return true;
    }
    return false;
}

inline float2 lj_energy_force(float sigma, float epsilon, float r, float inv_r,
                              float inv_r2, constant VerletUniforms& u) {
    const float sigma2 = sigma * sigma;
    const float s2 = sigma2 * inv_r2;
    const float s6 = s2 * s2 * s2;
    const float s12 = s6 * s6;
    const float s2c = sigma2 * u.inv_rc2;
    const float s6c = s2c * s2c * s2c;
    const float s12c = s6c * s6c;

    float energy = 4.0f * epsilon * ((s12 - s6) - (s12c - s6c));
    float force_coeff = 24.0f * epsilon * (2.0f * s12 - s6) * inv_r2;
    if (u.use_lfs != 0u) {
        const float dcut = 24.0f * epsilon * (s6c - 2.0f * s12c) * u.inv_rc;
        energy -= dcut * (r - u.rcut);
        force_coeff += dcut * inv_r;
    }
    return float2(energy, force_coeff);
}

inline float3 fractional_displacement(float3 dr, constant VerletUniforms& u) {
    if (u.is_triclinic == 0u) {
        return dr * float3(u.inv_L0, u.inv_L1, u.inv_L2);
    }
    return float3(u.Hinv[0] * dr.x + u.Hinv[3] * dr.y + u.Hinv[6] * dr.z,
                  u.Hinv[1] * dr.x + u.Hinv[4] * dr.y + u.Hinv[7] * dr.z,
                  u.Hinv[2] * dr.x + u.Hinv[5] * dr.y + u.Hinv[8] * dr.z);
}

inline void eval_pair_force_tile(
    float4 pos_a, float2 se_a, uint orig_a,
    float4 pos_b, float2 se_b, uint orig_b,
    constant VerletUniforms& u,
    device const float4* dsf_table,
    device const ulong* excl_keys,
    uint n_excl,
    thread float3& force_a,
    thread float& u_accum,
    thread float3* cell_gradient
) {
    if (orig_a == orig_b) return;
    if (is_pair_excluded(orig_a, orig_b, excl_keys, n_excl)) return;

    float3 dr0 = pos_a.xyz - pos_b.xyz;
    float3 dr = mic_disp(dr0.x, dr0.y, dr0.z, u);
    const float r2 = dr.x * dr.x + dr.y * dr.y + dr.z * dr.z;
    if (r2 >= u.rc2 || r2 < 1e-24f) return;

    const float inv_r = rsqrt(r2);
    const float r = r2 * inv_r;
    const float inv_r2 = inv_r * inv_r;
    float f_scalar = 0.0f;

    // Lennard-Jones 12-6
    if (u.do_lj != 0u) {
        float sigma_ij = se_a.x + se_b.x;
        float eps_ij = se_a.y * se_b.y;
        if (eps_ij > 0.0f && sigma_ij > 0.0f) {
            const float2 lj = lj_energy_force(sigma_ij, eps_ij, r, inv_r, inv_r2, u);
            u_accum += lj.x;
            f_scalar += lj.y;
        }
    }

    // Damped Shifted Force Coulomb
    if (u.do_coul != 0u) {
        const float qq = (u.coulomb_prefactor * pos_a.w) * pos_b.w;
        if (qq != 0.0f) {
            const int tidx = clamp((int)(r2 * u.inv_du), 0, 511);
            const float dt = r2 - ((float)tidx + 0.5f) * u.du;
            const float4 c = dsf_table[tidx];
            const float phi0  = fma(dt, fma(dt, fma(dt, c.w, c.z), c.y), c.x);
            const float dphi0 = fma(dt, fma(dt, 3.0f * c.w, 2.0f * c.z), c.y);
            const float erfc_over_r = inv_r - phi0;
            const float inv_r3 = inv_r2 * inv_r;
            u_accum += qq * ((erfc_over_r - u.Brc) + u.Arc * r);
            f_scalar += qq * (inv_r3 + 2.0f * dphi0 - u.Arc * inv_r);
        }
    }

    const float3 force = dr * f_scalar;
    force_a += force;
    if (u.compute_virial != 0u) {
        const float3 frac = fractional_displacement(dr, u);
        cell_gradient[0] -= force * frac.x;
        cell_gradient[1] -= force * frac.y;
        cell_gradient[2] -= force * frac.z;
    }
}

kernel void lj_dsf_tile_kernel(
    device const float4*      q_f4         [[buffer(0)]],
    device const float2*      sig_eps      [[buffer(1)]],
    device const int2*        tile_pairs   [[buffer(2)]],
    device const int*         tile_starts  [[buffer(3)]],
    device const int*         tile_ends    [[buffer(4)]],
    device const float4*      dsf_table    [[buffer(5)]],
    constant VerletUniforms&  u            [[buffer(6)]],
    device atomic_float*      f_atomic     [[buffer(7)]],
    device float*             tile_energy  [[buffer(8)]],
    device float*             tile_virial  [[buffer(9)]],
    device const int*         m2a          [[buffer(10)]],
    device const ulong*       excl_keys    [[buffer(11)]],
    constant uint&            n_excl       [[buffer(12)]],
    constant uint&            n_tiles      [[buffer(13)]],
    uint2                     tile_group   [[threadgroup_position_in_grid]],
    uint                      tid          [[thread_index_in_threadgroup]],
    uint                      simd_lane    [[thread_index_in_simdgroup]],
    uint                      simd_id      [[simdgroup_index_in_threadgroup]],
    uint                      num_simds    [[simdgroups_per_threadgroup]]
) {
    // Large lists exceed a portable one-dimensional dispatch width.
    const uint tp_idx = tile_group.x + 32768u * tile_group.y;
    if (tp_idx >= n_tiles) return;
    int2 tp = tile_pairs[tp_idx];
    int ti = tp.x;
    int tj = tp.y;

    int start_i = tile_starts[ti];
    int end_i   = tile_ends[ti];
    int count_i = end_i - start_i;

    int start_j = tile_starts[tj];
    int end_j   = tile_ends[tj];
    int count_j = end_j - start_j;

    threadgroup float4 sh_pos_i[32];
    threadgroup float2 sh_se_i[32];
    threadgroup uint   sh_orig_i[32];

    threadgroup float4 sh_pos_j[32];
    threadgroup float2 sh_se_j[32];
    threadgroup uint   sh_orig_j[32];

    if (tid < 32) {
        if ((int)tid < count_i) {
            int idx = start_i + tid;
            sh_pos_i[tid]  = q_f4[idx];
            sh_se_i[tid]   = sig_eps[idx];
            sh_orig_i[tid] = (m2a != nullptr) ? (uint)m2a[idx] : (uint)idx;
        } else {
            sh_pos_i[tid]  = float4(1e9f);
            sh_se_i[tid]   = float2(0.0f);
            sh_orig_i[tid] = 0xFFFFFFFFu;
        }
    } else {
        int lj = (int)tid - 32;
        if (lj < count_j) {
            int idx = start_j + lj;
            sh_pos_j[lj]  = q_f4[idx];
            sh_se_j[lj]   = sig_eps[idx];
            sh_orig_j[lj] = (m2a != nullptr) ? (uint)m2a[idx] : (uint)idx;
        } else {
            sh_pos_j[lj]  = float4(1e9f);
            sh_se_j[lj]   = float2(0.0f);
            sh_orig_j[lj] = 0xFFFFFFFFu;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 my_f = float3(0.0f);
    float my_u = 0.0f;
    float3 my_g[3] = {float3(0.0f), float3(0.0f), float3(0.0f)};

    if (ti == tj) {
        if ((int)tid < count_i) {
            float4 pos_a = sh_pos_i[tid];
            float2 se_a  = sh_se_i[tid];
            uint orig_a  = sh_orig_i[tid];
            for (int k = 0; k < count_i; ++k) {
                if (k != (int)tid) {
                    eval_pair_force_tile(pos_a, se_a, orig_a, sh_pos_i[k], sh_se_i[k], sh_orig_i[k], u, dsf_table, excl_keys, n_excl, my_f, my_u, my_g);
                }
            }
            int atom_a = start_i + tid;
            atomic_fetch_add_explicit(&f_atomic[3 * atom_a + 0], my_f.x, memory_order_relaxed);
            atomic_fetch_add_explicit(&f_atomic[3 * atom_a + 1], my_f.y, memory_order_relaxed);
            atomic_fetch_add_explicit(&f_atomic[3 * atom_a + 2], my_f.z, memory_order_relaxed);
        }
    } else {
        if (tid < 32) {
            if ((int)tid < count_i) {
                float4 pos_a = sh_pos_i[tid];
                float2 se_a  = sh_se_i[tid];
                uint orig_a  = sh_orig_i[tid];
                for (int k = 0; k < count_j; ++k) {
                    eval_pair_force_tile(pos_a, se_a, orig_a, sh_pos_j[k], sh_se_j[k], sh_orig_j[k], u, dsf_table, excl_keys, n_excl, my_f, my_u, my_g);
                }
                int atom_a = start_i + tid;
                atomic_fetch_add_explicit(&f_atomic[3 * atom_a + 0], my_f.x, memory_order_relaxed);
                atomic_fetch_add_explicit(&f_atomic[3 * atom_a + 1], my_f.y, memory_order_relaxed);
                atomic_fetch_add_explicit(&f_atomic[3 * atom_a + 2], my_f.z, memory_order_relaxed);
            }
        } else {
            int lj = (int)tid - 32;
            if (lj < count_j) {
                float4 pos_b = sh_pos_j[lj];
                float2 se_b  = sh_se_j[lj];
                uint orig_b  = sh_orig_j[lj];
                for (int k = 0; k < count_i; ++k) {
                    eval_pair_force_tile(pos_b, se_b, orig_b, sh_pos_i[k], sh_se_i[k], sh_orig_i[k], u, dsf_table, excl_keys, n_excl, my_f, my_u, my_g);
                }
                int atom_b = start_j + lj;
                atomic_fetch_add_explicit(&f_atomic[3 * atom_b + 0], my_f.x, memory_order_relaxed);
                atomic_fetch_add_explicit(&f_atomic[3 * atom_b + 1], my_f.y, memory_order_relaxed);
                atomic_fetch_add_explicit(&f_atomic[3 * atom_b + 2], my_f.z, memory_order_relaxed);
            }
        }
    }

    // Sum within each SIMD group, then combine their disjoint partials.
    // Both directions contribute forces; count energy and gradient once.
    threadgroup float partial[2][10];
    const float sum_u = simd_sum(my_u);
    if (simd_lane == 0u) partial[simd_id][0] = sum_u;
    if (u.compute_virial != 0u) {
        for (uint col = 0; col < 3; ++col) {
            for (uint row = 0; row < 3; ++row) {
                const float value = simd_sum(my_g[col][row]);
                if (simd_lane == 0u) partial[simd_id][1u + 3u * col + row] = value;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float energy = partial[0][0] + (num_simds > 1u ? partial[1][0] : 0.0f);
        tile_energy[tp_idx] = 0.5f * energy;
    }
    if (u.compute_virial != 0u && tid < 9u) {
        const uint component = tid + 1u;
        const float virial = partial[0][component] +
            (num_simds > 1u ? partial[1][component] : 0.0f);
        tile_virial[9u * tp_idx + tid] = 0.5f * virial;
    }
}

constant bool FC_COMPUTE_VIRIAL [[function_constant(0)]];

kernel void lj_dsf_csr_kernel(
    device const float4*   q_f4        [[buffer(0)]],
    device const float2*   sig_eps     [[buffer(1)]],
    device const uint*     sym_row_ptr [[buffer(2)]],
    device const int*      sym_col_idx [[buffer(3)]],
    device const float*    sym_wlj     [[buffer(4)]],
    device const float*    sym_wcoul   [[buffer(5)]],
    device const float4*   dsf_table   [[buffer(6)]],
    device float*          f_out       [[buffer(7)]],
    device float*          u_out       [[buffer(8)]],
    device float*          vir_out     [[buffer(9)]],
    constant VerletUniforms& u         [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    const uint i = gid >> 3u;
    const uint sub_lane = gid & 7u;
    const bool active = (i < u.n_atoms);

    uint k_begin = 0u, k_end = 0u;
    float4 qi = float4(0.0f);
    float2 sei = float2(0.0f);
    bool row_has_lj = false;
    bool row_has_coul = false;
    if (active) {
        k_begin = sym_row_ptr[i];
        k_end   = sym_row_ptr[i + 1u];
        qi  = q_f4[i];
        sei = sig_eps[i];
        row_has_lj   = (u.do_lj != 0u) && (sei.y > 0.0f);
        row_has_coul = (u.do_coul != 0u) && (qi.w != 0.0f);
    }

    float fxi = 0.0f, fyi = 0.0f, fzi = 0.0f;
    float ui = 0.0f;
    float v00 = 0.0f, v10 = 0.0f, v20 = 0.0f;
    float v01 = 0.0f, v11 = 0.0f, v21 = 0.0f;
    float v02 = 0.0f, v12 = 0.0f, v22 = 0.0f;

    if (active && k_begin < k_end && (row_has_lj || row_has_coul)) {
        const float k_chg_i = u.coulomb_prefactor * qi.w;

        for (uint k = k_begin + sub_lane; k < k_end; k += 8u) {
            const uint j = (uint)sym_col_idx[k];
            const float4 qj = q_f4[j];

            const float3 disp = mic_disp(qi.x - qj.x, qi.y - qj.y, qi.z - qj.z, u);
            const float dx = disp.x;
            const float dy = disp.y;
            const float dz = disp.z;

            const float r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= u.rc2 || r2 < 1e-24f) continue;

            const float w_lj   = (u.has_scaled != 0u) ? sym_wlj[k]   : 1.0f;
            const float w_coul = (u.has_scaled != 0u) ? sym_wcoul[k] : 1.0f;

            const float inv_r = rsqrt(r2);
            const float r = r2 * inv_r;
            const float inv_r2 = inv_r * inv_r;

            float u_pair = 0.0f;
            float c_total = 0.0f;

            if (row_has_lj && w_lj != 0.0f) {
                const float2 sej = sig_eps[j];
                const float eij = sei.y * sej.y;
                if (eij > 0.0f) {
                    const float sij = sei.x + sej.x;
                    if (sij > 0.0f) {
                        const float2 lj = lj_energy_force(sij, eij, r, inv_r, inv_r2, u);
                        u_pair += w_lj * lj.x;
                        c_total += w_lj * lj.y;
                    }
                }
            }

            if (row_has_coul && w_coul != 0.0f && qj.w != 0.0f) {
                const float kq = w_coul * k_chg_i * qj.w;
                const int tidx = clamp((int)(r2 * u.inv_du), 0, 511);
                const float dt = r2 - ((float)tidx + 0.5f) * u.du;
                const float4 c = dsf_table[tidx];
                const float phi0  = fma(dt, fma(dt, fma(dt, c.w, c.z), c.y), c.x);
                const float dphi0 = fma(dt, fma(dt, 3.0f * c.w, 2.0f * c.z), c.y);
                const float erfc_over_r = inv_r - phi0;
                const float inv_r3 = inv_r2 * inv_r;
                u_pair  += kq * ((erfc_over_r - u.Brc) + u.Arc * r);
                c_total += kq * (inv_r3 + 2.0f * dphi0 - u.Arc * inv_r);
            }

            ui += u_pair;
            const float fx = c_total * dx;
            const float fy = c_total * dy;
            const float fz = c_total * dz;
            fxi += fx;
            fyi += fy;
            fzi += fz;

            if (FC_COMPUTE_VIRIAL) {
                const float3 frac = fractional_displacement(disp, u);
                const float gx = -fx;
                const float gy = -fy;
                const float gz = -fz;
                v00 += gx * frac.x; v10 += gy * frac.x; v20 += gz * frac.x;
                v01 += gx * frac.y; v11 += gy * frac.y; v21 += gz * frac.y;
                v02 += gx * frac.z; v12 += gy * frac.z; v22 += gz * frac.z;
            }
        }
    }

    fxi += simd_shuffle_xor(fxi, 4u);
    fxi += simd_shuffle_xor(fxi, 2u);
    fxi += simd_shuffle_xor(fxi, 1u);

    fyi += simd_shuffle_xor(fyi, 4u);
    fyi += simd_shuffle_xor(fyi, 2u);
    fyi += simd_shuffle_xor(fyi, 1u);

    fzi += simd_shuffle_xor(fzi, 4u);
    fzi += simd_shuffle_xor(fzi, 2u);
    fzi += simd_shuffle_xor(fzi, 1u);

    ui += simd_shuffle_xor(ui, 4u);
    ui += simd_shuffle_xor(ui, 2u);
    ui += simd_shuffle_xor(ui, 1u);

    if (FC_COMPUTE_VIRIAL) {
        v00 += simd_shuffle_xor(v00, 4u); v00 += simd_shuffle_xor(v00, 2u); v00 += simd_shuffle_xor(v00, 1u);
        v10 += simd_shuffle_xor(v10, 4u); v10 += simd_shuffle_xor(v10, 2u); v10 += simd_shuffle_xor(v10, 1u);
        v20 += simd_shuffle_xor(v20, 4u); v20 += simd_shuffle_xor(v20, 2u); v20 += simd_shuffle_xor(v20, 1u);
        v01 += simd_shuffle_xor(v01, 4u); v01 += simd_shuffle_xor(v01, 2u); v01 += simd_shuffle_xor(v01, 1u);
        v11 += simd_shuffle_xor(v11, 4u); v11 += simd_shuffle_xor(v11, 2u); v11 += simd_shuffle_xor(v11, 1u);
        v21 += simd_shuffle_xor(v21, 4u); v21 += simd_shuffle_xor(v21, 2u); v21 += simd_shuffle_xor(v21, 1u);
        v02 += simd_shuffle_xor(v02, 4u); v02 += simd_shuffle_xor(v02, 2u); v02 += simd_shuffle_xor(v02, 1u);
        v12 += simd_shuffle_xor(v12, 4u); v12 += simd_shuffle_xor(v12, 2u); v12 += simd_shuffle_xor(v12, 1u);
        v22 += simd_shuffle_xor(v22, 4u); v22 += simd_shuffle_xor(v22, 2u); v22 += simd_shuffle_xor(v22, 1u);
    }

    if (active && sub_lane == 0u) {
        const uint fbase = 3u * i;
        f_out[fbase + 0u] = fxi;
        f_out[fbase + 1u] = fyi;
        f_out[fbase + 2u] = fzi;
        u_out[i] = ui;

        if (FC_COMPUTE_VIRIAL) {
            const uint vb = 9u * i;
            vir_out[vb + 0u] = v00; vir_out[vb + 1u] = v10; vir_out[vb + 2u] = v20;
            vir_out[vb + 3u] = v01; vir_out[vb + 4u] = v11; vir_out[vb + 5u] = v21;
            vir_out[vb + 6u] = v02; vir_out[vb + 7u] = v12; vir_out[vb + 8u] = v22;
        }
    }
}

kernel void ternary_matvec_dualrail_kernel(
    device const uint2*      W_P     [[buffer(0)]],
    device const uint2*      W_N     [[buffer(1)]],
    device const uint2*      x_P     [[buffer(2)]],
    device const uint2*      x_N     [[buffer(3)]],
    device long*             acc_out [[buffer(4)]],
    constant MatvecUniforms& u       [[buffer(5)]],
    uint m [[thread_position_in_grid]])
{
    if (m >= u.M) return;

    long acc = 0;
    const ulong stride = (ulong)u.M;
    ulong w_idx = (ulong)m;

    for (uint k = 0u; k < u.K_words; ++k) {
        const uint2 wp = (u.has_WP != 0u) ? W_P[w_idx] : uint2(0u, 0u);
        const uint2 wn = (u.has_WN != 0u) ? W_N[w_idx] : uint2(0u, 0u);
        const uint2 xp = (u.has_xP != 0u) ? x_P[k]     : uint2(0u, 0u);
        const uint2 xn = (u.has_xN != 0u) ? x_N[k]     : uint2(0u, 0u);

        const uint2 pos = (wp & xp) | (wn & xn);
        const uint2 neg = (wp & xn) | (wn & xp);
        const uint2 pc = popcount(pos);
        const uint2 nc = popcount(neg);
        acc += (long)(pc.x + pc.y) - (long)(nc.x + nc.y);

        w_idx += stride;
    }

    acc_out[m] = acc;
}

kernel void msm_stencil27_kernel(
    device const float* Q_grid   [[buffer(0)]],
    device const float* k27      [[buffer(1)]],
    device float*       Phi_grid [[buffer(2)]],
    constant uint&      Ml       [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= Ml || gid.y >= Ml || gid.z >= Ml) return;

    const int iMl = (int)Ml;
    const int x = (int)gid.x;
    const int y = (int)gid.y;
    const int z = (int)gid.z;
    const uint Ml2 = Ml * Ml;

    float acc = 0.0f;
    uint t = 0u;
    for (int dz = -1; dz <= 1; ++dz) {
        int mz = z + dz;
        if (mz < 0) mz += iMl; else if (mz >= iMl) mz -= iMl;
        const uint z_off = (uint)mz * Ml2;
        for (int dy = -1; dy <= 1; ++dy) {
            int my = y + dy;
            if (my < 0) my += iMl; else if (my >= iMl) my -= iMl;
            const uint yz_off = z_off + (uint)my * Ml;
            for (int dx = -1; dx <= 1; ++dx) {
                int mx = x + dx;
                if (mx < 0) mx += iMl; else if (mx >= iMl) mx -= iMl;
                acc = fma(k27[t++], Q_grid[yz_off + (uint)mx], acc);
            }
        }
    }

    Phi_grid[gid.x + Ml * gid.y + Ml2 * gid.z] = acc;
}

kernel void reduce_energy_virial_kernel(
    device const float*    u_nb        [[buffer(0)]],
    device const float*    vir_out     [[buffer(1)]],
    device const float*    u_bond      [[buffer(2)]],
    device const float4*   p_f4        [[buffer(3)]],
    device float*          partial_out [[buffer(4)]],
    constant ReduceUniforms& ru        [[buffer(5)]],
    uint gid         [[thread_position_in_grid]],
    uint tg_id       [[threadgroup_position_in_grid]],
    uint simd_lane   [[thread_index_in_simdgroup]],
    uint simd_id     [[simdgroup_index_in_threadgroup]],
    uint num_simds   [[simdgroups_per_threadgroup]],
    uint simd_size   [[threads_per_simdgroup]],
    uint total_threads [[threads_per_grid]])
{
    float su = 0.0f;
    float sb = 0.0f;
    float ske = 0.0f;
    float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f;
    float sv3 = 0.0f, sv4 = 0.0f, sv5 = 0.0f;
    float sv6 = 0.0f, sv7 = 0.0f, sv8 = 0.0f;

    for (uint i = gid; i < ru.n_nb_energies; i += total_threads) {
        su += u_nb[i];
        if (ru.compute_virial != 0u) {
            const uint vb = 9u * i;
            sv0 += vir_out[vb + 0u]; sv1 += vir_out[vb + 1u]; sv2 += vir_out[vb + 2u];
            sv3 += vir_out[vb + 3u]; sv4 += vir_out[vb + 4u]; sv5 += vir_out[vb + 5u];
            sv6 += vir_out[vb + 6u]; sv7 += vir_out[vb + 7u]; sv8 += vir_out[vb + 8u];
        }
    }
    if (ru.has_bonded != 0u || ru.compute_ke != 0u) {
        for (uint i = gid; i < ru.n_atoms; i += total_threads) {
            if (ru.has_bonded != 0u) sb += u_bond[i];
            if (ru.compute_ke != 0u) {
                const float4 pv = p_f4[i];
                ske += 0.5f * (pv.x * pv.x + pv.y * pv.y + pv.z * pv.z) * pv.w;
            }
        }
    }

    su = simd_sum(su);
    if (ru.has_bonded != 0u) sb = simd_sum(sb);
    if (ru.compute_ke != 0u) ske = simd_sum(ske);
    if (ru.compute_virial != 0u) {
        sv0 = simd_sum(sv0); sv1 = simd_sum(sv1); sv2 = simd_sum(sv2);
        sv3 = simd_sum(sv3); sv4 = simd_sum(sv4); sv5 = simd_sum(sv5);
        sv6 = simd_sum(sv6); sv7 = simd_sum(sv7); sv8 = simd_sum(sv8);
    }

    threadgroup float tg_sums[32 * 12];
    if (simd_lane == 0u) {
        const uint base = simd_id * 12u;
        tg_sums[base + 0u] = su;
        tg_sums[base + 1u] = sb;
        tg_sums[base + 2u] = ske;
        if (ru.compute_virial != 0u) {
            tg_sums[base + 3u]  = sv0; tg_sums[base + 4u]  = sv1; tg_sums[base + 5u]  = sv2;
            tg_sums[base + 6u]  = sv3; tg_sums[base + 7u]  = sv4; tg_sums[base + 8u]  = sv5;
            tg_sums[base + 9u]  = sv6; tg_sums[base + 10u] = sv7; tg_sums[base + 11u] = sv8;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float fu = 0.0f, fb = 0.0f, fke = 0.0f;
        float fv0 = 0.0f, fv1 = 0.0f, fv2 = 0.0f;
        float fv3 = 0.0f, fv4 = 0.0f, fv5 = 0.0f;
        float fv6 = 0.0f, fv7 = 0.0f, fv8 = 0.0f;

        for (uint s = simd_lane; s < num_simds; s += simd_size) {
            const uint base = s * 12u;
            fu += tg_sums[base + 0u];
            if (ru.has_bonded != 0u) fb += tg_sums[base + 1u];
            if (ru.compute_ke != 0u) fke += tg_sums[base + 2u];
            if (ru.compute_virial != 0u) {
                fv0 += tg_sums[base + 3u];  fv1 += tg_sums[base + 4u];  fv2 += tg_sums[base + 5u];
                fv3 += tg_sums[base + 6u];  fv4 += tg_sums[base + 7u];  fv5 += tg_sums[base + 8u];
                fv6 += tg_sums[base + 9u];  fv7 += tg_sums[base + 10u]; fv8 += tg_sums[base + 11u];
            }
        }

        fu = simd_sum(fu);
        if (ru.has_bonded != 0u) fb = simd_sum(fb);
        if (ru.compute_ke != 0u) fke = simd_sum(fke);
        if (ru.compute_virial != 0u) {
            fv0 = simd_sum(fv0); fv1 = simd_sum(fv1); fv2 = simd_sum(fv2);
            fv3 = simd_sum(fv3); fv4 = simd_sum(fv4); fv5 = simd_sum(fv5);
            fv6 = simd_sum(fv6); fv7 = simd_sum(fv7); fv8 = simd_sum(fv8);
        }

        if (simd_lane == 0u) {
            const uint out_base = tg_id * 12u;
            partial_out[out_base + 0u] = fu;
            partial_out[out_base + 1u] = fb;
            partial_out[out_base + 2u] = fke;
            if (ru.compute_virial != 0u) {
                partial_out[out_base + 3u]  = fv0;
                partial_out[out_base + 4u]  = fv1;
                partial_out[out_base + 5u]  = fv2;
                partial_out[out_base + 6u]  = fv3;
                partial_out[out_base + 7u]  = fv4;
                partial_out[out_base + 8u]  = fv5;
                partial_out[out_base + 9u]  = fv6;
                partial_out[out_base + 10u] = fv7;
                partial_out[out_base + 11u] = fv8;
            }
        }
    }
}

kernel void bonded_csr_kernel(
    device const float4*   q_f4          [[buffer(0)]],
    device const uint*     atom_bond_ptr [[buffer(1)]],
    device const uint*     atom_bond_idx [[buffer(2)]],
    device const uint2*    bond_atoms    [[buffer(3)]],
    device const float2*   bond_kr0      [[buffer(4)]],
    device const uint*     atom_ang_ptr  [[buffer(5)]],
    device const uint*     atom_ang_idx  [[buffer(6)]],
    device const uint4*    ang_atoms     [[buffer(7)]],
    device const float2*   ang_kt0       [[buffer(8)]],
    device float*          f_out         [[buffer(9)]],
    device float*          u_bond_out    [[buffer(10)]],
    constant VerletUniforms& u           [[buffer(11)]],
    uint r [[thread_position_in_grid]])
{
    if (r >= u.n_atoms) return;

    const uint b_begin = atom_bond_ptr[r];
    const uint b_end   = atom_bond_ptr[r + 1u];
    const uint a_begin = atom_ang_ptr[r];
    const uint a_end   = atom_ang_ptr[r + 1u];

    if (b_begin == b_end && a_begin == a_end) {
        u_bond_out[r] = 0.0f;
        return;
    }

    float fxi = 0.0f, fyi = 0.0f, fzi = 0.0f;
    float ui = 0.0f;

    for (uint kb = b_begin; kb < b_end; ++kb) {
        const uint entry = atom_bond_idx[kb];
        const uint b = entry >> 1u;
        const uint role = entry & 1u;
        const uint2 ba = bond_atoms[b];
        const float3 qi = q_f4[ba.x].xyz;
        const float3 qj = q_f4[ba.y].xyz;
        const float3 d = mic_disp(qi.x - qj.x, qi.y - qj.y, qi.z - qj.z, u);
        const float r2 = dot(d, d);
        if (r2 >= 1e-24f) {
            const float dist = sqrt(r2);
            const float2 kr0 = bond_kr0[b];
            const float dr = dist - kr0.y;
            const float c = -kr0.x * dr / dist;
            const float sgn = (role == 0u) ? 1.0f : -1.0f;
            const float sc = sgn * c;
            fxi = fma(sc, d.x, fxi);
            fyi = fma(sc, d.y, fyi);
            fzi = fma(sc, d.z, fzi);
            ui += 0.25f * kr0.x * dr * dr;
        }
    }

    for (uint ka = a_begin; ka < a_end; ++ka) {
        const uint entry = atom_ang_idx[ka];
        const uint a = entry >> 2u;
        const uint role = entry & 3u;
        const uint4 aa = ang_atoms[a];
        const float3 qi = q_f4[aa.x].xyz;
        const float3 qj = q_f4[aa.y].xyz;
        const float3 qk = q_f4[aa.z].xyz;
        const float3 u1 = mic_disp(qi.x - qj.x, qi.y - qj.y, qi.z - qj.z, u);
        const float3 u2 = mic_disp(qk.x - qj.x, qk.y - qj.y, qk.z - qj.z, u);
        const float r1_sq = dot(u1, u1);
        const float r2_sq = dot(u2, u2);
        if (r1_sq >= 1e-24f && r2_sq >= 1e-24f) {
            const float r1 = sqrt(r1_sq);
            const float r2 = sqrt(r2_sq);
            const float inv_r1 = 1.0f / r1;
            const float inv_r2 = 1.0f / r2;
            const float ct = clamp(dot(u1, u2) * (inv_r1 * inv_r2), -1.0f, 1.0f);
            const float th = acos(ct);
            const float st = sin(th);
            if (abs(st) >= 1e-7f) {
                const float2 kt0 = ang_kt0[a];
                const float dth = th - kt0.y;
                const float dU = kt0.x * dth;
                const float fac = dU / (r1 * r2 * st);
                if (role == 0u) {
                    const float3 e1 = u2 - (ct * r2 * inv_r1) * u1;
                    fxi = fma(fac, e1.x, fxi);
                    fyi = fma(fac, e1.y, fyi);
                    fzi = fma(fac, e1.z, fzi);
                } else if (role == 2u) {
                    const float3 e2 = u1 - (ct * r1 * inv_r2) * u2;
                    fxi = fma(fac, e2.x, fxi);
                    fyi = fma(fac, e2.y, fyi);
                    fzi = fma(fac, e2.z, fzi);
                } else {
                    const float3 e1 = u2 - (ct * r2 * inv_r1) * u1;
                    const float3 e2 = u1 - (ct * r1 * inv_r2) * u2;
                    fxi = fma(-fac, e1.x + e2.x, fxi);
                    fyi = fma(-fac, e1.y + e2.y, fyi);
                    fzi = fma(-fac, e1.z + e2.z, fzi);
                    ui += 0.5f * kt0.x * dth * dth;
                }
            }
        }
    }

    const uint fbase = 3u * r;
    f_out[fbase + 0u] += fxi;
    f_out[fbase + 1u] += fyi;
    f_out[fbase + 2u] += fzi;
    u_bond_out[r] = ui;
}

kernel void verlet_kick_drift_kernel(
    device float4*               q_f4 [[buffer(0)]],
    device float4*               p_f4 [[buffer(1)]],
    device const float*          f_in [[buffer(2)]],
    constant IntegratorUniforms& iu   [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= iu.n_atoms) return;
    const uint fbase = 3u * i;
    float4 pv = p_f4[i];
    pv.x = fma(iu.kick_dt, f_in[fbase + 0u], pv.x);
    pv.y = fma(iu.kick_dt, f_in[fbase + 1u], pv.y);
    pv.z = fma(iu.kick_dt, f_in[fbase + 2u], pv.z);
    p_f4[i] = pv;

    if (iu.drift_dt != 0.0f) {
        const float dt_invm = iu.drift_dt * pv.w;
        float4 qv = q_f4[i];
        qv.x = fma(dt_invm, pv.x, qv.x);
        qv.y = fma(dt_invm, pv.y, qv.y);
        qv.z = fma(dt_invm, pv.z, qv.z);
        q_f4[i] = qv;
    }
}
)";

// Keep the standard force kernels' math flags unchanged. Compensated position
// and momentum updates require the order of operations in two_sum to survive.
static const char* METAL_RESIDENT_SOURCE = R"(
#include <metal_stdlib>
using namespace metal;

struct ResidentUniforms {
    uint n;
    float dt, limit2, lx, ly, lz;
    float lx_lo, ly_lo, lz_lo;
};

struct ResidentState {
    float4 q_hi, q_lo, p_hi, p_lo;
};

inline void add_split(thread float3& high, thread float3& low, float3 amount) {
    float3 sum = high + amount;
    float3 part = sum - high;
    low += (high - (sum - part)) + (amount - part);
    high = sum + low;
    low -= high - sum;
}

inline ResidentState kicked(ResidentState state, float3 force, float half_dt) {
    float3 high = state.p_hi.xyz;
    float3 low = state.p_lo.xyz;
    float3 kick = half_dt * force;
    low += fma(float3(half_dt), force, -kick);
    add_split(high, low, kick);
    state.p_hi.xyz = high;
    state.p_lo.xyz = low;
    return state;
}

kernel void resident_propose(
    device const ResidentState* current [[buffer(0)]],
    device ResidentState* candidate [[buffer(1)]],
    device const float* force [[buffer(2)]],
    device const float4* reference [[buffer(3)]],
    device atomic_uint* invalid [[buffer(4)]],
    constant ResidentUniforms& u [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= u.n) return;
    const float3 box(u.lx, u.ly, u.lz);
    ResidentState updated = kicked(current[i], float3(force[3*i], force[3*i+1], force[3*i+2]), 0.5f*u.dt);
    const float dt_inv_mass = u.dt * updated.p_hi.w;
    const float3 drift = dt_inv_mass * updated.p_hi.xyz;
    float3 high = updated.q_hi.xyz;
    float3 low = updated.q_lo.xyz + dt_inv_mass * updated.p_lo.xyz
        + fma(float3(dt_inv_mass), updated.p_hi.xyz, -drift);
    add_split(high, low, drift);
    const float3 box_low(u.lx_lo, u.ly_lo, u.lz_lo);
    float3 shift = select(float3(0.0f), box, (high > box) | ((high == box) & (low >= box_low)));
    shift = select(shift, -box, (high < 0.0f) | ((high == 0.0f) & (low < 0.0f)));
    low -= sign(shift) * box_low;
    add_split(high, low, -shift);
    float3 d = high - reference[i].xyz;
    d -= box * rint(d / box);
    // host subtracts a safety margin for float32 reference and box conversion.
    if (!all(isfinite(high)) || !all(abs(drift) < 0.5f * box) || !(dot(d,d) <= u.limit2)) {
        atomic_store_explicit(invalid, 1u, memory_order_relaxed);
    }
    updated.q_hi.xyz = high;
    updated.q_lo.xyz = low;
    candidate[i] = updated;
}

kernel void resident_commit(
    device const ResidentState* candidate [[buffer(0)]],
    device float4* q [[buffer(1)]],
    device float* force [[buffer(2)]],
    device const atomic_uint* invalid [[buffer(3)]],
    constant ResidentUniforms& u [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= u.n) return;
    if (atomic_load_explicit(invalid, memory_order_relaxed) == 0u) q[i] = candidate[i].q_hi;
    // On an invalid proposal, forces and energy are re-evaluated only at the
    // previous committed coordinates. The host can then return that prefix.
    force[3*i] = force[3*i+1] = force[3*i+2] = 0.0f;
}

kernel void resident_finish(
    device ResidentState* candidate [[buffer(0)]],
    device const float* force [[buffer(1)]],
    device const atomic_uint* invalid [[buffer(2)]],
    constant ResidentUniforms& u [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= u.n || atomic_load_explicit(invalid, memory_order_relaxed) != 0u) return;
    candidate[i] = kicked(candidate[i], float3(force[3*i], force[3*i+1], force[3*i+2]), 0.5f*u.dt);
}
)";

struct ResidentUniforms {
    uint32_t n;
    float dt, limit2, lx, ly, lz;
    float lx_lo, ly_lo, lz_lo;
};

struct ResidentState {
    Float4 q_hi, q_lo, p_hi, p_lo;
};

static_assert(sizeof(ResidentState) == 64);
static_assert(sizeof(ResidentUniforms) == 36);

struct MetalContext {
    std::mutex init_mtx;
    bool initialized = false;
    bool available = false;

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_verlet = nil;
    id<MTLComputePipelineState> pso_verlet_novir = nil;
    id<MTLComputePipelineState> pso_matvec = nil;
    id<MTLComputePipelineState> pso_stencil27 = nil;
    id<MTLComputePipelineState> pso_reduce = nil;
    id<MTLComputePipelineState> pso_bonded = nil;
    id<MTLComputePipelineState> pso_verlet_kd = nil;
    std::once_flag resident_once;
    id<MTLComputePipelineState> pso_resident_propose = nil;
    id<MTLComputePipelineState> pso_resident_commit = nil;
    id<MTLComputePipelineState> pso_resident_finish = nil;

    bool ensure_resident() {
        std::call_once(resident_once, [&]() {
            @autoreleasepool {
                MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
                if (@available(macOS 15.0, *)) {
                    [options setMathMode:MTLMathModeSafe];
                } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                    [options setFastMathEnabled:NO];
#pragma clang diagnostic pop
                }
                NSError* error = nil;
                id<MTLLibrary> resident = [device newLibraryWithSource:
                    [NSString stringWithUTF8String:METAL_RESIDENT_SOURCE] options:options error:&error];
                [options release];
                if (!resident) {
                    NSLog(@"trium_gpu_metal: Resident shader compile failed: %@", error);
                    return;
                }
                auto pipeline = [&](NSString* name) -> id<MTLComputePipelineState> {
                    id<MTLFunction> fn = [resident newFunctionWithName:name];
                    if (!fn) return nil;
                    NSError* pso_error = nil;
                    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&pso_error];
                    [fn release];
                    if (!pso) NSLog(@"trium_gpu_metal: Resident pipeline creation failed: %@", pso_error);
                    return pso;
                };
                pso_resident_propose = pipeline(@"resident_propose");
                pso_resident_commit = pipeline(@"resident_commit");
                pso_resident_finish = pipeline(@"resident_finish");
                [resident release];
            }
        });
        return pso_resident_propose && pso_resident_commit && pso_resident_finish;
    }
    id<MTLComputePipelineState> pso_verlet_tile = nil;
    id<MTLBuffer> dummy_buf = nil;

    // Reusable shared scratch buffers for matvec & stencil27
    std::mutex scratch_mtx;
    id<MTLBuffer> mv_WP = nil, mv_WN = nil, mv_xP = nil, mv_xN = nil, mv_acc = nil;
    size_t mv_W_cap = 0, mv_x_cap = 0, mv_acc_cap = 0;

    id<MTLBuffer> st_Q = nil, st_k27 = nil, st_Phi = nil;
    size_t st_grid_cap = 0;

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

            NSError* error = nil;
            NSString* src = [NSString stringWithUTF8String:METAL_SHADER_SOURCE];
            MTLCompileOptions* lib_opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 13.0, *)) {
                [lib_opts setLanguageVersion:MTLLanguageVersion3_0];
            }
            library = [device newLibraryWithSource:src options:lib_opts error:&error];
            [lib_opts release];
            if (!library) {
                NSLog(@"trium_gpu_metal: Metal shader compile failed: %@", error);
                available = false;
                return false;
            }

            auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
                id<MTLFunction> fn = [library newFunctionWithName:name];
                if (!fn) return nil;
                NSError* pso_err = nil;
                id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&pso_err];
                [fn release];
                if (!pso) {
                    NSLog(@"trium_gpu_metal: Pipeline creation failed for %@: %@", name, pso_err);
                }
                return pso;
            };

            auto make_pso_verlet = [&](bool with_virial) -> id<MTLComputePipelineState> {
                MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
                [fcv setConstantValue:&with_virial type:MTLDataTypeBool atIndex:0];
                NSError* fn_err = nil;
                id<MTLFunction> fn = [library newFunctionWithName:@"lj_dsf_csr_kernel" constantValues:fcv error:&fn_err];
                [fcv release];
                if (!fn) {
                    NSLog(@"trium_gpu_metal: Function creation failed for lj_dsf_csr_kernel: %@", fn_err);
                    return nil;
                }
                NSError* pso_err = nil;
                id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&pso_err];
                [fn release];
                if (!pso) {
                    NSLog(@"trium_gpu_metal: Pipeline creation failed for lj_dsf_csr_kernel: %@", pso_err);
                }
                return pso;
            };

            pso_verlet = make_pso_verlet(true);
            pso_verlet_novir = make_pso_verlet(false);
            pso_matvec = make_pso(@"ternary_matvec_dualrail_kernel");
            pso_stencil27 = make_pso(@"msm_stencil27_kernel");
            pso_reduce = make_pso(@"reduce_energy_virial_kernel");
            pso_bonded = make_pso(@"bonded_csr_kernel");
            pso_verlet_kd = make_pso(@"verlet_kick_drift_kernel");
            pso_verlet_tile = make_pso(@"lj_dsf_tile_kernel");
            dummy_buf = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
            if (dummy_buf) {
                std::memset([dummy_buf contents], 0, 64);
            }

            available = (pso_verlet != nil && pso_verlet_novir != nil &&
                         pso_matvec != nil && pso_stencil27 != nil &&
                         pso_reduce != nil && pso_bonded != nil && pso_verlet_kd != nil && pso_verlet_tile != nil &&
                         dummy_buf != nil);
            return available;
        }
    }

    static id<MTLBuffer> ensure_shared_buf(id<MTLDevice> dev, id<MTLBuffer>& buf, size_t& cap, size_t needed_bytes) {
        const size_t aligned = std::max<size_t>(64, needed_bytes);
        if (buf == nil || static_cast<size_t>([buf length]) < aligned) {
            if (buf != nil) {
                [buf release];
                buf = nil;
            }
            buf = [dev newBufferWithLength:aligned options:MTLResourceStorageModeShared];
            cap = (buf != nil) ? static_cast<size_t>([buf length]) : 0;
        }
        return buf;
    }
};

MetalContext& get_metal_context() {
    static MetalContext ctx;
    return ctx;
}

void build_dsf_table_float4(double rcut, double alpha, Float4* out_bins) {
    const double rc2 = rcut * rcut;
    const double du = rc2 / static_cast<double>(DSF_N_TAB);
    const double two_a_sqrtpi = 2.0 * alpha / SQRT_PI;
    const double a2 = alpha * alpha;
    const double a4 = a2 * a2;

    for (int k = 0; k < DSF_N_TAB; ++k) {
        const double u = (static_cast<double>(k) + 0.5) * du;
        const double z2 = a2 * u;

        double f0, f1, f2, f3;
        if (u < 1e-14 || z2 < 0.05) {
            auto deriv_series = [&](int m) -> double {
                double s = 0.0;
                double term = 1.0;
                for (int n = 0; n < 22; ++n) {
                    s += term / static_cast<double>(2 * n + 2 * m + 1);
                    term *= -z2 / static_cast<double>(n + 1);
                }
                double sign_pow = 1.0;
                for (int p = 0; p < m; ++p) sign_pow *= -a2;
                return two_a_sqrtpi * sign_pow * s;
            };
            f0 = deriv_series(0);
            f1 = deriv_series(1);
            f2 = deriv_series(2);
            f3 = deriv_series(3);
        } else {
            const double r = std::sqrt(u);
            const double g = two_a_sqrtpi * std::exp(-z2);
            const double inv_2u = 0.5 / u;
            f0 = std::erf(alpha * r) / r;
            f1 = (g - f0) * inv_2u;
            f2 = (-a2 * g - 3.0 * f1) * inv_2u;
            f3 = (a4 * g - 5.0 * f2) * inv_2u;
        }

        out_bins[k] = Float4{
            static_cast<float>(f0),
            static_cast<float>(f1),
            static_cast<float>(f2 * 0.5),
            static_cast<float>(f3 * (1.0 / 6.0))
        };
    }
}

inline void cpu_apply_mic(
    bool has_box,
    bool is_triclinic,
    double L0, double L1, double L2,
    double inv_L0, double inv_L1, double inv_L2,
    const double* H,
    const double* Hinv,
    double dx0, double dy0, double dz0,
    double& dx, double& dy, double& dz
) noexcept {
    dx = dx0;
    dy = dy0;
    dz = dz0;
    if (!has_box) return;

    if (!is_triclinic) {
        dx = dx0 - L0 * std::nearbyint(dx0 * inv_L0);
        dy = dy0 - L1 * std::nearbyint(dy0 * inv_L1);
        dz = dz0 - L2 * std::nearbyint(dz0 * inv_L2);
    } else if (H && Hinv) {
        const double f0 = Hinv[0] * dx0 + Hinv[3] * dy0 + Hinv[6] * dz0;
        const double f1 = Hinv[1] * dx0 + Hinv[4] * dy0 + Hinv[7] * dz0;
        const double f2 = Hinv[2] * dx0 + Hinv[5] * dy0 + Hinv[8] * dz0;

        const double n0_0 = std::nearbyint(f0);
        const double n0_1 = std::nearbyint(f1);
        const double n0_2 = std::nearbyint(f2);

        double best_x = dx0 - (H[0] * n0_0 + H[3] * n0_1 + H[6] * n0_2);
        double best_y = dy0 - (H[1] * n0_0 + H[4] * n0_1 + H[7] * n0_2);
        double best_z = dz0 - (H[2] * n0_0 + H[5] * n0_1 + H[8] * n0_2);
        double best2 = best_x * best_x + best_y * best_y + best_z * best_z;

        for (int da = -1; da <= 1; ++da) {
            for (int db = -1; db <= 1; ++db) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (da == 0 && db == 0 && dc == 0) continue;
                    const double na = n0_0 + da;
                    const double nb = n0_1 + db;
                    const double nc = n0_2 + dc;
                    const double rx = dx0 - (H[0] * na + H[3] * nb + H[6] * nc);
                    const double ry = dy0 - (H[1] * na + H[4] * nb + H[7] * nc);
                    const double rz = dz0 - (H[2] * na + H[5] * nb + H[8] * nc);
                    const double r2_cand = rx * rx + ry * ry + rz * rz;
                    if (r2_cand < best2) {
                        best2 = r2_cand;
                        best_x = rx;
                        best_y = ry;
                        best_z = rz;
                    }
                }
            }
        }
        dx = best_x;
        dy = best_y;
        dz = best_z;
    }
}

constexpr size_t REDUCE_MAX_GROUPS = 64;
constexpr size_t REDUCE_STRIDE = 12;

struct UInt2 {
    uint32_t x, y;
};

struct UInt4 {
    uint32_t x, y, z, w;
};

static_assert(sizeof(UInt2) == 8, "UInt2 must be 8 bytes");
static_assert(sizeof(UInt4) == 16, "UInt4 must be 16 bytes");

struct XbtGpuVerletPlan {
    size_t n_atoms = 0;
    size_t nnz = 0;
    size_t unique_undirected_pairs = 0;

    bool do_lj = false;
    bool do_coul = false;
    bool use_lfs = false;
    bool has_scaled = false;
    bool order_is_perm = false;

    double rcut = 0.0;
    double rc2 = 0.0;
    double inv_rc = 0.0;
    double inv_rc2 = 0.0;
    double alpha_dsf = 0.0;
    double coulomb_prefactor = 0.0;
    double Arc = 0.0;
    double Brc = 0.0;
    double du = 0.0;
    double inv_du = 0.0;

    std::vector<int32_t> morton_to_atom;
    std::vector<int32_t> atom_to_morton;
    std::vector<float> chg_f;

    id<MTLBuffer> buf_q_f4 = nil;
    id<MTLBuffer> buf_sig_eps = nil;
    id<MTLBuffer> buf_row_ptr = nil;
    id<MTLBuffer> buf_col_idx = nil;
    id<MTLBuffer> buf_wlj = nil;
    id<MTLBuffer> buf_wcoul = nil;
    id<MTLBuffer> buf_dsf_table = nil;
    id<MTLBuffer> buf_f_out = nil;
    id<MTLBuffer> buf_u_out = nil;
    id<MTLBuffer> buf_vir_out = nil;
    id<MTLBuffer> buf_reduce_out = nil;

    // Lazy cached buffers for GPU-resident batched MD + bonded terms
    id<MTLBuffer> buf_p_f4 = nil;
    id<MTLBuffer> buf_u_bond = nil;
    id<MTLBuffer> buf_atom_bond_ptr = nil;
    id<MTLBuffer> buf_atom_bond_idx = nil;
    id<MTLBuffer> buf_bond_atoms = nil;
    id<MTLBuffer> buf_bond_kr0 = nil;
    size_t bond_idx_cap = 0;
    size_t bond_cap = 0;

    id<MTLBuffer> buf_atom_ang_ptr = nil;
    id<MTLBuffer> buf_atom_ang_idx = nil;
    id<MTLBuffer> buf_ang_atoms = nil;
    id<MTLBuffer> buf_ang_kt0 = nil;
    size_t ang_idx_cap = 0;
    size_t ang_cap = 0;

    bool bonded_cached = false;
    size_t cached_n_bonds = 0;
    size_t cached_n_angles = 0;
    uint64_t cached_topo_hash = 0;
    bool use_tile_stream = false;
    bool explicit_compact_stream = false;
    std::array<double, 3> compact_box{};
    double compact_skin = 0.0;
    size_t n_tile_pairs = 0;
    id<MTLBuffer> buf_tile_pairs = nil;
    id<MTLBuffer> buf_tile_starts = nil;
    id<MTLBuffer> buf_tile_ends = nil;
    id<MTLBuffer> buf_m2a = nil;
    id<MTLBuffer> buf_excl_keys = nil;
    uint32_t n_gpu_excl = 0;

    std::mutex eval_mtx;
    int profiling_mode = 0;
    std::array<double, 7> phase_seconds{};

    ~XbtGpuVerletPlan() {
        auto rel = [](id<MTLBuffer>& b) {
            if (b != nil) {
                [b release];
                b = nil;
            }
        };
        rel(buf_tile_pairs);
        rel(buf_tile_starts);
        rel(buf_tile_ends);
        rel(buf_m2a);
        rel(buf_excl_keys);
        rel(buf_q_f4);
        rel(buf_sig_eps);
        rel(buf_row_ptr);
        rel(buf_col_idx);
        rel(buf_wlj);
        rel(buf_wcoul);
        rel(buf_dsf_table);
        rel(buf_f_out);
        rel(buf_u_out);
        rel(buf_vir_out);
        rel(buf_reduce_out);
        rel(buf_p_f4);
        rel(buf_u_bond);
        rel(buf_atom_bond_ptr);
        rel(buf_atom_bond_idx);
        rel(buf_bond_atoms);
        rel(buf_bond_kr0);
        rel(buf_atom_ang_ptr);
        rel(buf_atom_ang_idx);
        rel(buf_ang_atoms);
        rel(buf_ang_kt0);
    }
};

inline VerletUniforms build_verlet_uniforms(
    const XbtGpuVerletPlan& plan,
    const double* box_H,
    const double* box_Hinv,
    int is_triclinic,
    bool need_vir
) {
    const bool has_box = (box_H != nullptr);
    const bool tri = (is_triclinic != 0) && has_box && (box_Hinv != nullptr);

    VerletUniforms u{};
    u.n_atoms = static_cast<uint32_t>(plan.n_atoms);
    u.do_lj = plan.do_lj ? 1u : 0u;
    u.do_coul = plan.do_coul ? 1u : 0u;
    u.use_lfs = plan.use_lfs ? 1u : 0u;
    u.has_scaled = plan.has_scaled ? 1u : 0u;
    u.has_box = has_box ? 1u : 0u;
    u.is_triclinic = tri ? 1u : 0u;
    u.compute_virial = (need_vir && has_box) ? 1u : 0u;
    u.rcut = static_cast<float>(plan.rcut);
    u.rc2 = static_cast<float>(plan.rc2);
    u.inv_rc = static_cast<float>(plan.inv_rc);
    u.inv_rc2 = static_cast<float>(plan.inv_rc2);
    u.coulomb_prefactor = static_cast<float>(plan.coulomb_prefactor);
    u.Arc = static_cast<float>(plan.Arc);
    u.Brc = static_cast<float>(plan.Brc);
    u.du = static_cast<float>(plan.du);
    u.inv_du = static_cast<float>(plan.inv_du);

    if (has_box && !tri) {
        const double L0 = box_H[0];
        const double L1 = box_H[4];
        const double L2 = box_H[8];
        u.L0 = static_cast<float>(L0);
        u.L1 = static_cast<float>(L1);
        u.L2 = static_cast<float>(L2);
        u.inv_L0 = (L0 != 0.0) ? static_cast<float>(1.0 / L0) : 0.0f;
        u.inv_L1 = (L1 != 0.0) ? static_cast<float>(1.0 / L1) : 0.0f;
        u.inv_L2 = (L2 != 0.0) ? static_cast<float>(1.0 / L2) : 0.0f;
    } else if (tri) {
        for (int k = 0; k < 9; ++k) {
            u.H[k] = static_cast<float>(box_H[k]);
            u.Hinv[k] = static_cast<float>(box_Hinv[k]);
        }
    }
    return u;
}

inline uint64_t hash_bonded_topology(
    size_t n_bonds, const int32_t* bond_i, const int32_t* bond_j,
    const double* bond_k, const double* bond_r0,
    size_t n_angles, const int32_t* ang_i, const int32_t* ang_j, const int32_t* ang_k,
    const double* ang_ktheta, const double* ang_theta0
) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    auto d2u = [](double d) -> uint64_t {
        uint64_t u = 0;
        std::memcpy(&u, &d, sizeof(uint64_t));
        return u;
    };
    mix(static_cast<uint64_t>(n_bonds));
    mix(static_cast<uint64_t>(n_angles));
    for (size_t b = 0; b < n_bonds; ++b) {
        mix(static_cast<uint64_t>(static_cast<uint32_t>(bond_i[b])));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(bond_j[b])));
        mix(d2u(bond_k[b]));
        mix(d2u(bond_r0[b]));
    }
    for (size_t a = 0; a < n_angles; ++a) {
        mix(static_cast<uint64_t>(static_cast<uint32_t>(ang_i[a])));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(ang_j[a])));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(ang_k[a])));
        mix(d2u(ang_ktheta[a]));
        mix(d2u(ang_theta0[a]));
    }
    return h;
}

} // anonymous namespace

XBT_GPU_EXPORT int32_t xbt_gpu_probe_device(
    char* name_buf,
    int32_t name_cap,
    int32_t* out_backend_id,
    int32_t* out_unified_mem,
    int32_t* out_max_threads_per_tg,
    int32_t* out_simd_width,
    uint64_t* out_vram_bytes
) {
    @autoreleasepool {
        MetalContext& ctx = get_metal_context();
        if (!ctx.ensure_init() || ctx.device == nil) {
            return 0;
        }

        if (name_buf && name_cap > 0) {
            const char* cname = [[ctx.device name] UTF8String];
            if (!cname) cname = "Apple Metal GPU";
            std::strncpy(name_buf, cname, static_cast<size_t>(name_cap - 1));
            name_buf[name_cap - 1] = '\0';
        }
        if (out_backend_id) {
            *out_backend_id = 1; // Metal
        }
        if (out_unified_mem) {
            *out_unified_mem = [ctx.device hasUnifiedMemory] ? 1 : 0;
        }
        if (out_max_threads_per_tg) {
            const NSUInteger max_tg = ctx.pso_verlet
                ? [ctx.pso_verlet maxTotalThreadsPerThreadgroup]
                : [ctx.device maxThreadsPerThreadgroup].width;
            *out_max_threads_per_tg = static_cast<int32_t>(max_tg);
        }
        if (out_simd_width) {
            const NSUInteger simd_w = ctx.pso_verlet
                ? [ctx.pso_verlet threadExecutionWidth]
                : 32;
            *out_simd_width = static_cast<int32_t>(simd_w);
        }
        if (out_vram_bytes) {
            *out_vram_bytes = static_cast<uint64_t>([ctx.device recommendedMaxWorkingSetSize]);
        }
        return 1;
    }
}

static void* create_verlet_plan(
    size_t n_atoms,
    const double* q,
    const double* sigma,
    const double* epsilon,
    const double* charge,
    const double* box_H,
    const double* box_Hinv,
    int is_triclinic,
    size_t n_tile_pairs,
    const int32_t* tile_i,
    const int32_t* tile_j,
    const int32_t* order,
    const int32_t* tile_starts,
    const int32_t* tile_ends,
    size_t n_excl,
    const uint64_t* excl_keys,
    size_t n_scaled,
    const uint64_t* scaled_keys,
    const double* scaled_weights,
    double lj14_scale,
    double coul14_scale,
    double rcut,
    double skin,
    double alpha_dsf,
    double coulomb_prefactor,
    int use_lfs,
    bool force_stream
) {
    if (!q || n_atoms == 0 || n_atoms > INT32_MAX / 3 || rcut <= 0.0) {
        return nullptr;
    }

    const bool have_tiles = n_tile_pairs > 0 && tile_i && tile_j && tile_starts && tile_ends;
    const bool use_stream = have_tiles && n_scaled == 0 &&
        (force_stream || (use_lfs == 0 && n_atoms > 4096));
    if (force_stream && (!use_stream || !order || (n_excl > 0 && !excl_keys))) {
        return nullptr;
    }
    if (use_stream && (n_tile_pairs > UINT32_MAX / 9u || n_excl > UINT32_MAX)) {
        return nullptr;
    }

    MetalContext& ctx = get_metal_context();
    if (!ctx.ensure_init() || ctx.device == nil) {
        return nullptr;
    }
    if (use_stream && ([ctx.pso_verlet_tile threadExecutionWidth] < 32 ||
                       [ctx.pso_verlet_tile maxTotalThreadsPerThreadgroup] < 64)) {
        return nullptr;
    }

    auto plan = std::make_unique<XbtGpuVerletPlan>();
    if (force_stream && box_H && box_H[1] == 0.0 && box_H[2] == 0.0 && box_H[3] == 0.0
        && box_H[5] == 0.0 && box_H[6] == 0.0 && box_H[7] == 0.0) {
        plan->explicit_compact_stream = true;
        plan->compact_box = {box_H[0], box_H[4], box_H[8]};
        plan->compact_skin = skin;
    }
    plan->n_atoms = n_atoms;
    plan->do_lj = (sigma != nullptr && epsilon != nullptr);
    plan->do_coul = (charge != nullptr && coulomb_prefactor != 0.0 && alpha_dsf > 0.0);
    plan->use_lfs = (use_lfs != 0);
    plan->rcut = rcut;
    plan->rc2 = rcut * rcut;
    plan->inv_rc = 1.0 / rcut;
    plan->inv_rc2 = 1.0 / plan->rc2;
    plan->alpha_dsf = alpha_dsf;
    plan->coulomb_prefactor = coulomb_prefactor;

    if (plan->do_coul) {
        const double two_a_sqrtpi = 2.0 * alpha_dsf / SQRT_PI;
        const double z_rc = alpha_dsf * rcut;
        const double erfc_rc = std::erfc(z_rc);
        const double exp_rc = std::exp(-alpha_dsf * alpha_dsf * plan->rc2);
        plan->Arc = erfc_rc * plan->inv_rc2 + two_a_sqrtpi * exp_rc * plan->inv_rc;
        plan->Brc = erfc_rc * plan->inv_rc + plan->Arc * rcut;
        plan->du = plan->rc2 / static_cast<double>(DSF_N_TAB);
        plan->inv_du = static_cast<double>(DSF_N_TAB) / plan->rc2;
    }

    plan->morton_to_atom.resize(n_atoms, -1);
    plan->atom_to_morton.resize(n_atoms, -1);
    plan->chg_f.resize(n_atoms, 0.0f);

    std::vector<double> morton_q(use_stream ? 0 : 3 * n_atoms, 0.0);
    std::vector<Float2> sig_eps_host(n_atoms, Float2{0.0f, 0.0f});
    std::vector<uint8_t> seen_atom(n_atoms, 0);
    bool is_perm = (order != nullptr);

    for (size_t r = 0; r < n_atoms; ++r) {
        const int32_t atom1 = order ? order[r] : static_cast<int32_t>(r + 1);
        if (atom1 < 1 || static_cast<size_t>(atom1) > n_atoms) {
            is_perm = false;
            continue;
        }
        const int32_t atom0 = atom1 - 1;
        if (seen_atom[static_cast<size_t>(atom0)]) {
            is_perm = false;
        } else {
            seen_atom[static_cast<size_t>(atom0)] = 1;
        }
        plan->morton_to_atom[r] = atom0;
        plan->atom_to_morton[static_cast<size_t>(atom0)] = static_cast<int32_t>(r);
        const size_t ua = static_cast<size_t>(atom0);

        if (!use_stream) {
            morton_q[3 * r + 0] = q[3 * ua + 0];
            morton_q[3 * r + 1] = q[3 * ua + 1];
            morton_q[3 * r + 2] = q[3 * ua + 2];
        }

        if (plan->do_lj) {
            const float hs = static_cast<float>(0.5 * sigma[ua]);
            const double eps_val = epsilon[ua];
            const float se = (eps_val > 0.0) ? static_cast<float>(std::sqrt(eps_val)) : 0.0f;
            sig_eps_host[r] = Float2{hs, se};
        }
        if (plan->do_coul) {
            plan->chg_f[r] = static_cast<float>(charge[ua]);
        }
    }
    plan->order_is_perm = is_perm;

    if (use_stream) {
        if (force_stream && !is_perm) return nullptr;
        plan->use_tile_stream = true;
        plan->n_tile_pairs = n_tile_pairs;

        struct Int2 { int32_t x, y; };
        if (n_tile_pairs > [ctx.device maxBufferLength] / sizeof(Int2)) return nullptr;
        std::vector<Int2> pairs_0based(n_tile_pairs);
        int32_t max_t = 0;
        for (size_t p = 0; p < n_tile_pairs; ++p) {
            if (tile_i[p] < 1 || tile_j[p] < 1 ||
                static_cast<size_t>(std::max(tile_i[p], tile_j[p])) > n_atoms ||
                (force_stream && tile_i[p] > tile_j[p])) {
                return nullptr;
            }
            pairs_0based[p] = Int2{tile_i[p] - 1, tile_j[p] - 1};
            if (tile_i[p] > max_t) max_t = tile_i[p];
            if (tile_j[p] > max_t) max_t = tile_j[p];
        }
        const size_t n_tiles = static_cast<size_t>(max_t);
        std::vector<int32_t> t_starts_0based(n_tiles);
        std::vector<int32_t> t_ends_0based(n_tiles);
        for (size_t t = 0; t < n_tiles; ++t) {
            if (tile_starts[t] < 1 || tile_ends[t] < tile_starts[t] ||
                static_cast<size_t>(tile_ends[t]) > n_atoms ||
                tile_ends[t] - tile_starts[t] >= 32 ||
                (force_stream && tile_starts[t] != (t > 0 ? tile_ends[t - 1] + 1 : 1))) {
                return nullptr;
            }
            t_starts_0based[t] = tile_starts[t] - 1;
            t_ends_0based[t]   = tile_ends[t];
        }
        if (force_stream && static_cast<size_t>(t_ends_0based.back()) != n_atoms) return nullptr;

        @autoreleasepool {
            plan->buf_q_f4 = [ctx.device newBufferWithLength:n_atoms * sizeof(Float4) options:MTLResourceStorageModeShared];
            plan->buf_sig_eps = [ctx.device newBufferWithLength:n_atoms * sizeof(Float2) options:MTLResourceStorageModeShared];
            plan->buf_f_out = [ctx.device newBufferWithLength:3 * n_atoms * sizeof(float) options:MTLResourceStorageModeShared];
            plan->buf_u_out = [ctx.device newBufferWithLength:n_tile_pairs * sizeof(float) options:MTLResourceStorageModePrivate];
            plan->buf_reduce_out = [ctx.device newBufferWithLength:REDUCE_MAX_GROUPS * REDUCE_STRIDE * sizeof(float) options:MTLResourceStorageModeShared];
            plan->buf_dsf_table = [ctx.device newBufferWithLength:DSF_N_TAB * sizeof(Float4) options:MTLResourceStorageModeShared];

            plan->buf_tile_pairs = [ctx.device newBufferWithBytes:pairs_0based.data() length:n_tile_pairs * sizeof(Int2) options:MTLResourceStorageModeShared];
            plan->buf_tile_starts = [ctx.device newBufferWithBytes:t_starts_0based.data() length:n_tiles * sizeof(int32_t) options:MTLResourceStorageModeShared];
            plan->buf_tile_ends = [ctx.device newBufferWithBytes:t_ends_0based.data() length:n_tiles * sizeof(int32_t) options:MTLResourceStorageModeShared];
            plan->buf_m2a = [ctx.device newBufferWithBytes:plan->morton_to_atom.data() length:n_atoms * sizeof(int32_t) options:MTLResourceStorageModeShared];

            if (n_excl > 0 && excl_keys != nullptr) {
                plan->buf_excl_keys = [ctx.device newBufferWithBytes:excl_keys length:n_excl * sizeof(uint64_t) options:MTLResourceStorageModeShared];
                plan->n_gpu_excl = static_cast<uint32_t>(n_excl);
            } else {
                plan->buf_excl_keys = [ctx.device newBufferWithLength:64 options:MTLResourceStorageModeShared];
                plan->n_gpu_excl = 0;
            }
        }

        if (!plan->buf_q_f4 || !plan->buf_sig_eps || !plan->buf_f_out || !plan->buf_u_out ||
            !plan->buf_reduce_out || !plan->buf_dsf_table || !plan->buf_excl_keys ||
            !plan->buf_tile_pairs || !plan->buf_tile_starts || !plan->buf_tile_ends || !plan->buf_m2a) {
            return nullptr;
        }

        std::memcpy([plan->buf_sig_eps contents], sig_eps_host.data(), n_atoms * sizeof(Float2));

        if (plan->do_coul) {
            build_dsf_table_float4(rcut, alpha_dsf, static_cast<Float4*>([plan->buf_dsf_table contents]));
        } else {
            std::memset([plan->buf_dsf_table contents], 0, DSF_N_TAB * sizeof(Float4));
        }

        return plan.release();
    }

    struct AcceptedPair {
        int32_t r;
        int32_t c;
        float w_lj;
        float w_coul;
    };
    std::vector<AcceptedPair> accepted;
    std::vector<uint32_t> row_counts(n_atoms, 0);
    bool any_scaled = false;

    if (n_tile_pairs > 0 && tile_i && tile_j && order && tile_starts && tile_ends) {
        const double eff_skin = std::max(skin, 0.02);
        const double r_list = rcut + eff_skin;
        const double r_list2 = r_list * r_list;

        const bool has_box = (box_H != nullptr);
        const bool tri = (is_triclinic != 0);
        double L0 = 0.0, L1 = 0.0, L2 = 0.0;
        double inv_L0 = 0.0, inv_L1 = 0.0, inv_L2 = 0.0;
        if (has_box && !tri) {
            L0 = box_H[0];
            L1 = box_H[4];
            L2 = box_H[8];
            inv_L0 = (L0 != 0.0) ? (1.0 / L0) : 0.0;
            inv_L1 = (L1 != 0.0) ? (1.0 / L1) : 0.0;
            inv_L2 = (L2 != 0.0) ? (1.0 / L2) : 0.0;
        }

        const bool has_excl = (n_excl > 0 && excl_keys != nullptr);
        const bool has_scaled = (n_scaled > 0 && scaled_keys != nullptr);
        const bool check_topo = (has_excl || has_scaled);

        accepted.reserve(std::min<size_t>(n_atoms * 64, 40000000ULL));

        auto test_pair = [&](int32_t a_pos0, int32_t b_pos0, int32_t i1, double qxi, double qyi, double qzi) {
            const int32_t j1 = order[b_pos0];
            if (j1 < 1 || static_cast<size_t>(j1) > n_atoms || b_pos0 == a_pos0) return;

            const size_t ub = static_cast<size_t>(b_pos0);
            const double dx0 = qxi - morton_q[3 * ub + 0];
            const double dy0 = qyi - morton_q[3 * ub + 1];
            const double dz0 = qzi - morton_q[3 * ub + 2];

            double dx, dy, dz;
            cpu_apply_mic(
                has_box, tri,
                L0, L1, L2, inv_L0, inv_L1, inv_L2,
                box_H, box_Hinv,
                dx0, dy0, dz0,
                dx, dy, dz
            );
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= r_list2) return;

            const int32_t lo_pos = (a_pos0 < b_pos0) ? a_pos0 : b_pos0;
            const int32_t hi_pos = (a_pos0 < b_pos0) ? b_pos0 : a_pos0;
            float w_lj = 1.0f;
            float w_coul = 1.0f;

            if (check_topo) {
                const uint64_t lo1 = static_cast<uint64_t>(i1 < j1 ? i1 : j1);
                const uint64_t hi1 = static_cast<uint64_t>(i1 < j1 ? j1 : i1);
                const uint64_t key = (lo1 << 32) | hi1;
                if (has_excl && std::binary_search(excl_keys, excl_keys + n_excl, key)) {
                    return;
                }
                if (has_scaled) {
                    const uint64_t* it = std::lower_bound(scaled_keys, scaled_keys + n_scaled, key);
                    if (it != scaled_keys + n_scaled && *it == key) {
                        const size_t pos = static_cast<size_t>(it - scaled_keys);
                        const double w = scaled_weights ? scaled_weights[pos] : lj14_scale;
                        const double w_lj_d = (w != 1.0) ? w : lj14_scale;
                        const double w_coul_d = coul14_scale;
                        if (w_lj_d == 0.0 && w_coul_d == 0.0) return;
                        w_lj = static_cast<float>(w_lj_d);
                        w_coul = static_cast<float>(w_coul_d);
                        any_scaled = true;
                    }
                }
            }

            accepted.push_back(AcceptedPair{lo_pos, hi_pos, w_lj, w_coul});
            row_counts[static_cast<size_t>(lo_pos)]++;
            row_counts[static_cast<size_t>(hi_pos)]++;
        };

        for (size_t k = 0; k < n_tile_pairs; ++k) {
            const int32_t ti1 = tile_i[k];
            const int32_t tj1 = tile_j[k];
            const int32_t si1 = tile_starts[ti1 - 1];
            const int32_t ei1 = tile_ends[ti1 - 1];

            if (ti1 == tj1) {
                for (int32_t a = si1; a < ei1; ++a) {
                    const int32_t a_pos0 = a - 1;
                    const int32_t i1 = order[a_pos0];
                    if (i1 < 1 || static_cast<size_t>(i1) > n_atoms) continue;
                    const size_t ua = static_cast<size_t>(a_pos0);
                    const double qxi = morton_q[3 * ua + 0];
                    const double qyi = morton_q[3 * ua + 1];
                    const double qzi = morton_q[3 * ua + 2];
                    for (int32_t b = a + 1; b <= ei1; ++b) {
                        test_pair(a_pos0, b - 1, i1, qxi, qyi, qzi);
                    }
                }
            } else {
                const int32_t sj1 = tile_starts[tj1 - 1];
                const int32_t ej1 = tile_ends[tj1 - 1];
                for (int32_t a = si1; a <= ei1; ++a) {
                    const int32_t a_pos0 = a - 1;
                    const int32_t i1 = order[a_pos0];
                    if (i1 < 1 || static_cast<size_t>(i1) > n_atoms) continue;
                    const size_t ua = static_cast<size_t>(a_pos0);
                    const double qxi = morton_q[3 * ua + 0];
                    const double qyi = morton_q[3 * ua + 1];
                    const double qzi = morton_q[3 * ua + 2];
                    for (int32_t b = sj1; b <= ej1; ++b) {
                        test_pair(a_pos0, b - 1, i1, qxi, qyi, qzi);
                    }
                }
            }
        }
    }

    plan->unique_undirected_pairs = accepted.size();
    plan->nnz = accepted.size() * 2;
    plan->has_scaled = any_scaled;

    @autoreleasepool {
        id<MTLDevice> dev = ctx.device;
        plan->buf_q_f4      = [dev newBufferWithLength:n_atoms * sizeof(Float4) options:MTLResourceStorageModeShared];
        plan->buf_sig_eps   = [dev newBufferWithLength:n_atoms * sizeof(Float2) options:MTLResourceStorageModeShared];
        plan->buf_row_ptr   = [dev newBufferWithLength:(n_atoms + 1) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        plan->buf_dsf_table = [dev newBufferWithLength:DSF_N_TAB * sizeof(Float4) options:MTLResourceStorageModeShared];
        plan->buf_f_out      = [dev newBufferWithLength:3 * n_atoms * sizeof(float) options:MTLResourceStorageModeShared];
        plan->buf_u_out      = [dev newBufferWithLength:n_atoms * sizeof(float) options:MTLResourceStorageModeShared];
        plan->buf_vir_out    = [dev newBufferWithLength:9 * n_atoms * sizeof(float) options:MTLResourceStorageModeShared];
        plan->buf_reduce_out = [dev newBufferWithLength:REDUCE_MAX_GROUPS * REDUCE_STRIDE * sizeof(float) options:MTLResourceStorageModeShared];

        const size_t nnz_alloc = std::max<size_t>(1, plan->nnz);
        plan->buf_col_idx = [dev newBufferWithLength:nnz_alloc * sizeof(int32_t) options:MTLResourceStorageModeShared];
        if (plan->has_scaled) {
            plan->buf_wlj   = [dev newBufferWithLength:nnz_alloc * sizeof(float) options:MTLResourceStorageModeShared];
            plan->buf_wcoul = [dev newBufferWithLength:nnz_alloc * sizeof(float) options:MTLResourceStorageModeShared];
        } else {
            plan->buf_wlj   = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
            plan->buf_wcoul = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        }

        if (!plan->buf_q_f4 || !plan->buf_sig_eps || !plan->buf_row_ptr || !plan->buf_dsf_table ||
            !plan->buf_f_out || !plan->buf_u_out || !plan->buf_vir_out || !plan->buf_reduce_out ||
            !plan->buf_col_idx || !plan->buf_wlj || !plan->buf_wcoul) {
            return nullptr;
        }

        std::memcpy([plan->buf_sig_eps contents], sig_eps_host.data(), n_atoms * sizeof(Float2));

        if (plan->do_coul) {
            build_dsf_table_float4(rcut, alpha_dsf, static_cast<Float4*>([plan->buf_dsf_table contents]));
        } else {
            std::memset([plan->buf_dsf_table contents], 0, DSF_N_TAB * sizeof(Float4));
        }

        uint32_t* sym_row_ptr = static_cast<uint32_t*>([plan->buf_row_ptr contents]);
        sym_row_ptr[0] = 0;
        for (size_t r = 0; r < n_atoms; ++r) {
            sym_row_ptr[r + 1] = sym_row_ptr[r] + row_counts[r];
        }

        if (plan->nnz > 0) {
            int32_t* sym_col_idx = static_cast<int32_t*>([plan->buf_col_idx contents]);
            float* sym_wlj = plan->has_scaled ? static_cast<float*>([plan->buf_wlj contents]) : nullptr;
            float* sym_wcoul = plan->has_scaled ? static_cast<float*>([plan->buf_wcoul contents]) : nullptr;

            std::vector<uint32_t> write_pos(sym_row_ptr, sym_row_ptr + n_atoms);
            for (const AcceptedPair& ap : accepted) {
                const uint32_t p1 = write_pos[static_cast<size_t>(ap.r)]++;
                const uint32_t p2 = write_pos[static_cast<size_t>(ap.c)]++;
                sym_col_idx[p1] = ap.c;
                sym_col_idx[p2] = ap.r;
                if (plan->has_scaled) {
                    sym_wlj[p1] = ap.w_lj;
                    sym_wlj[p2] = ap.w_lj;
                    sym_wcoul[p1] = ap.w_coul;
                    sym_wcoul[p2] = ap.w_coul;
                }
            }

            // Sort each row's neighbors in ascending column index for coalesced reads
            if (!plan->has_scaled) {
                for (size_t r = 0; r < n_atoms; ++r) {
                    const uint32_t b = sym_row_ptr[r];
                    const uint32_t e = sym_row_ptr[r + 1];
                    if (e - b > 1) {
                        std::sort(sym_col_idx + b, sym_col_idx + e);
                    }
                }
            } else {
                struct NeighborEntry {
                    int32_t col;
                    float wlj;
                    float wcoul;
                };
                std::vector<NeighborEntry> row_tmp;
                for (size_t r = 0; r < n_atoms; ++r) {
                    const uint32_t b = sym_row_ptr[r];
                    const uint32_t e = sym_row_ptr[r + 1];
                    const uint32_t deg = e - b;
                    if (deg > 1) {
                        row_tmp.resize(deg);
                        for (uint32_t t = 0; t < deg; ++t) {
                            row_tmp[t] = NeighborEntry{sym_col_idx[b + t], sym_wlj[b + t], sym_wcoul[b + t]};
                        }
                        std::sort(row_tmp.begin(), row_tmp.end(), [](const NeighborEntry& a, const NeighborEntry& b) {
                            return a.col < b.col;
                        });
                        for (uint32_t t = 0; t < deg; ++t) {
                            sym_col_idx[b + t] = row_tmp[t].col;
                            sym_wlj[b + t] = row_tmp[t].wlj;
                            sym_wcoul[b + t] = row_tmp[t].wcoul;
                        }
                    }
                }
            }
        }
    }

    return plan.release();
}

XBT_GPU_EXPORT void* xbt_gpu_verlet_plan_create(
    size_t n_atoms,
    const double* q,
    const double* sigma,
    const double* epsilon,
    const double* charge,
    const double* box_H,
    const double* box_Hinv,
    int is_triclinic,
    size_t n_tile_pairs,
    const int32_t* tile_i,
    const int32_t* tile_j,
    const int32_t* order,
    const int32_t* tile_starts,
    const int32_t* tile_ends,
    size_t n_excl,
    const uint64_t* excl_keys,
    size_t n_scaled,
    const uint64_t* scaled_keys,
    const double* scaled_weights,
    double lj14_scale,
    double coul14_scale,
    double rcut,
    double skin,
    double alpha_dsf,
    double coulomb_prefactor,
    int use_lfs
) {
    return create_verlet_plan(
        n_atoms, q, sigma, epsilon, charge, box_H, box_Hinv, is_triclinic,
        n_tile_pairs, tile_i, tile_j, order, tile_starts, tile_ends, n_excl, excl_keys,
        n_scaled, scaled_keys, scaled_weights, lj14_scale, coul14_scale, rcut, skin,
        alpha_dsf, coulomb_prefactor, use_lfs, false);
}

XBT_GPU_EXPORT void* xbt_gpu_verlet_plan_create_streaming(
    size_t n_atoms,
    const double* q,
    const double* sigma,
    const double* epsilon,
    const double* charge,
    const double* box_H,
    const double* box_Hinv,
    int is_triclinic,
    size_t n_tile_pairs,
    const int32_t* tile_i,
    const int32_t* tile_j,
    const int32_t* order,
    const int32_t* tile_starts,
    const int32_t* tile_ends,
    size_t n_excl,
    const uint64_t* excl_keys,
    size_t n_scaled,
    const uint64_t* scaled_keys,
    const double* scaled_weights,
    double lj14_scale,
    double coul14_scale,
    double rcut,
    double skin,
    double alpha_dsf,
    double coulomb_prefactor,
    int use_lfs
) {
    return create_verlet_plan(
        n_atoms, q, sigma, epsilon, charge, box_H, box_Hinv, is_triclinic,
        n_tile_pairs, tile_i, tile_j, order, tile_starts, tile_ends, n_excl, excl_keys,
        n_scaled, scaled_keys, scaled_weights, lj14_scale, coul14_scale, rcut, skin,
        alpha_dsf, coulomb_prefactor, use_lfs, true);
}

static void encode_tile_forces(id<MTLComputeCommandEncoder> enc, const MetalContext& ctx,
                               const XbtGpuVerletPlan& plan, const VerletUniforms& u) {
    [enc setComputePipelineState:ctx.pso_verlet_tile];
    [enc setBuffer:plan.buf_q_f4 offset:0 atIndex:0];
    [enc setBuffer:plan.buf_sig_eps offset:0 atIndex:1];
    [enc setBuffer:plan.buf_tile_pairs offset:0 atIndex:2];
    [enc setBuffer:plan.buf_tile_starts offset:0 atIndex:3];
    [enc setBuffer:plan.buf_tile_ends offset:0 atIndex:4];
    [enc setBuffer:plan.buf_dsf_table offset:0 atIndex:5];
    [enc setBytes:&u length:sizeof(VerletUniforms) atIndex:6];
    [enc setBuffer:plan.buf_f_out offset:0 atIndex:7];
    [enc setBuffer:plan.buf_u_out offset:0 atIndex:8];
    [enc setBuffer:u.compute_virial ? plan.buf_vir_out : ctx.dummy_buf offset:0 atIndex:9];
    [enc setBuffer:plan.buf_m2a offset:0 atIndex:10];
    [enc setBuffer:plan.buf_excl_keys offset:0 atIndex:11];
    [enc setBytes:&plan.n_gpu_excl length:sizeof(uint32_t) atIndex:12];
    const uint32_t pair_count = static_cast<uint32_t>(plan.n_tile_pairs);
    [enc setBytes:&pair_count length:sizeof(pair_count) atIndex:13];

    constexpr NSUInteger width = 32768;
    [enc dispatchThreadgroups:MTLSizeMake(std::min<NSUInteger>(pair_count, width),
                (pair_count + width - 1) / width, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

static void clear_tile_forces(id<MTLCommandBuffer> cmdBuf, const XbtGpuVerletPlan& plan) {
    id<MTLBlitCommandEncoder> blit = [cmdBuf blitCommandEncoder];
    [blit fillBuffer:plan.buf_f_out range:NSMakeRange(0, 3 * plan.n_atoms * sizeof(float)) value:0];
    [blit endEncoding];
}

enum class NativePhase : size_t { Pack, Encode, GPU, Reduce, Wait, Readback, Setup };

struct NativeTiming {
    using Clock = std::chrono::steady_clock;
    using Point = Clock::time_point;
    XbtGpuVerletPlan& plan;

    explicit NativeTiming(XbtGpuVerletPlan& p) : plan(p) {
        if (plan.profiling_mode) plan.phase_seconds.fill(0.0);
    }
    Point now() const { return plan.profiling_mode ? Clock::now() : Point{}; }
    void add(NativePhase phase, Point start) {
        if (plan.profiling_mode) {
            plan.phase_seconds[static_cast<size_t>(phase)] += std::chrono::duration<double>(Clock::now() - start).count();
        }
    }
    bool submit(id<MTLCommandBuffer> cb, NativePhase phase) {
        const Point start = now();
        [cb commit];
        [cb waitUntilCompleted];
        add(NativePhase::Wait, start);
        if ([cb status] != MTLCommandBufferStatusCompleted) return false;
        if (plan.profiling_mode) {
            const double end = [cb GPUEndTime], begin = [cb GPUStartTime];
            plan.phase_seconds[static_cast<size_t>(phase)] += end > begin && begin > 0.0
                ? end - begin : std::numeric_limits<double>::quiet_NaN();
        }
        return true;
    }
};

XBT_GPU_EXPORT void xbt_gpu_verlet_plan_set_profiling(void* ptr, int mode) {
    if (!ptr) return;
    auto& plan = *static_cast<XbtGpuVerletPlan*>(ptr);
    std::lock_guard<std::mutex> lock(plan.eval_mtx);
    plan.profiling_mode = std::max(0, std::min(2, mode));
    plan.phase_seconds.fill(0.0);
}

XBT_GPU_EXPORT int xbt_gpu_verlet_plan_read_phase_times(void* ptr, double* out, size_t n) {
    if (!ptr || !out || n < 7) return 0;
    auto& plan = *static_cast<XbtGpuVerletPlan*>(ptr);
    std::lock_guard<std::mutex> lock(plan.eval_mtx);
    if (!plan.profiling_mode) return 0;
    std::copy(plan.phase_seconds.begin(), plan.phase_seconds.end(), out);
    return 1;
}

XBT_GPU_EXPORT double xbt_gpu_verlet_plan_eval(
    void* gpu_plan_ptr,
    const double* q,
    const double* box_H,
    const double* box_Hinv,
    int is_triclinic,
    int compute_virial,
    double* out_forces,
    double* out_virial9
) {
    if (!gpu_plan_ptr) return 0.0;
    XbtGpuVerletPlan& plan = *static_cast<XbtGpuVerletPlan*>(gpu_plan_ptr);
    const size_t n_atoms = plan.n_atoms;
    std::lock_guard<std::mutex> lock(plan.eval_mtx);
    NativeTiming timing(plan);
    const auto setup_start = timing.now();

    if (out_forces && n_atoms > 0) {
        std::memset(out_forces, 0, 3 * n_atoms * sizeof(double));
    }
    if (out_virial9) {
        std::memset(out_virial9, 0, 9 * sizeof(double));
    }

    if (!q || n_atoms == 0 || (plan.nnz == 0 && !plan.use_tile_stream)) {
        return 0.0;
    }

    MetalContext& ctx = get_metal_context();
    if (!ctx.ensure_init()) return 0.0;

    timing.add(NativePhase::Setup, setup_start);
    const auto pack_start = timing.now();
    // Pack q + charge into unified shared float4 buffer in Morton order
    Float4* q_f4 = static_cast<Float4*>([plan.buf_q_f4 contents]);
    const int32_t* m2a = plan.morton_to_atom.data();
    const float* chg_f = plan.chg_f.data();
    for (size_t r = 0; r < n_atoms; ++r) {
        const int32_t atom = m2a[r];
        if (atom >= 0 && static_cast<size_t>(atom) < n_atoms) {
            const size_t ua = static_cast<size_t>(atom);
            q_f4[r] = Float4{
                static_cast<float>(q[3 * ua + 0]),
                static_cast<float>(q[3 * ua + 1]),
                static_cast<float>(q[3 * ua + 2]),
                chg_f[r]
            };
        } else {
            q_f4[r] = Float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const bool has_box = (box_H != nullptr);
    timing.add(NativePhase::Pack, pack_start);
    const bool need_vir = (compute_virial != 0) && (out_virial9 != nullptr) && has_box;
    const VerletUniforms u = build_verlet_uniforms(plan, box_H, box_Hinv, is_triclinic, need_vir);

    id<MTLComputePipelineState> pso_nb = need_vir ? ctx.pso_verlet : ctx.pso_verlet_novir;
    const NSUInteger max_tg = [pso_nb maxTotalThreadsPerThreadgroup];
    const NSUInteger tg_w = std::min<NSUInteger>(max_tg, 256);
    const NSUInteger red_max_tg = [ctx.pso_reduce maxTotalThreadsPerThreadgroup];
    const NSUInteger red_tg_w = std::min<NSUInteger>(red_max_tg, 256);
    const NSUInteger num_groups = std::min<NSUInteger>(REDUCE_MAX_GROUPS, std::max<NSUInteger>(1, (n_atoms + red_tg_w - 1) / red_tg_w));

    ReduceUniforms ru{};
    ru.n_atoms = static_cast<uint32_t>(n_atoms);
    ru.n_nb_energies = plan.use_tile_stream ? static_cast<uint32_t>(plan.n_tile_pairs) : ru.n_atoms;
    ru.compute_virial = need_vir ? 1u : 0u;
    ru.has_bonded = 0u;
    ru.compute_ke = 0u;
    if (plan.use_tile_stream && need_vir && !plan.buf_vir_out) {
        const size_t bytes = plan.n_tile_pairs * 9 * sizeof(float);
        if (bytes > [ctx.device maxBufferLength]) return std::numeric_limits<double>::quiet_NaN();
        plan.buf_vir_out = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!plan.buf_vir_out) return std::numeric_limits<double>::quiet_NaN();
    }

    @autoreleasepool {
        auto encode_start = timing.now();
        id<MTLCommandBuffer> cmdBuf = [ctx.queue commandBuffer];
        if (plan.use_tile_stream) clear_tile_forces(cmdBuf, plan);
        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];

        if (plan.use_tile_stream) {
            encode_tile_forces(enc, ctx, plan, u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            [enc setComputePipelineState:pso_nb];
            [enc setBuffer:plan.buf_q_f4      offset:0 atIndex:0];
            [enc setBuffer:plan.buf_sig_eps   offset:0 atIndex:1];
            [enc setBuffer:plan.buf_row_ptr   offset:0 atIndex:2];
            [enc setBuffer:plan.buf_col_idx   offset:0 atIndex:3];
            [enc setBuffer:plan.buf_wlj       offset:0 atIndex:4];
            [enc setBuffer:plan.buf_wcoul     offset:0 atIndex:5];
            [enc setBuffer:plan.buf_dsf_table offset:0 atIndex:6];
            [enc setBuffer:plan.buf_f_out     offset:0 atIndex:7];
            [enc setBuffer:plan.buf_u_out     offset:0 atIndex:8];
            [enc setBuffer:plan.buf_vir_out   offset:0 atIndex:9];
            [enc setBytes:&u length:sizeof(VerletUniforms) atIndex:10];

            const MTLSize tgSize = MTLSizeMake(tg_w, 1, 1);
            const MTLSize gridSize = MTLSizeMake(static_cast<NSUInteger>(n_atoms) * 8u, 1, 1);
            [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];

        }

        const bool split = plan.profiling_mode == 2;
        if (split) {
            [enc endEncoding];
            timing.add(NativePhase::Encode, encode_start);
            if (!timing.submit(cmdBuf, NativePhase::GPU)) return std::numeric_limits<double>::quiet_NaN();
            encode_start = timing.now();
            cmdBuf = [ctx.queue commandBuffer];
            enc = [cmdBuf computeCommandEncoder];
        }
        [enc setComputePipelineState:ctx.pso_reduce];
        [enc setBuffer:plan.buf_u_out      offset:0 atIndex:0];
        [enc setBuffer:need_vir ? plan.buf_vir_out : ctx.dummy_buf offset:0 atIndex:1];
        [enc setBuffer:ctx.dummy_buf       offset:0 atIndex:2];
        [enc setBuffer:ctx.dummy_buf       offset:0 atIndex:3];
        [enc setBuffer:plan.buf_reduce_out offset:0 atIndex:4];
        [enc setBytes:&ru length:sizeof(ReduceUniforms) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(num_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(red_tg_w, 1, 1)];

        [enc endEncoding];

        timing.add(NativePhase::Encode, encode_start);
        if (!timing.submit(cmdBuf, split ? NativePhase::Reduce : NativePhase::GPU)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
    }

    const auto readback_start = timing.now();
    const float* f_out = static_cast<const float*>([plan.buf_f_out contents]);
    if (out_forces) {
        for (size_t r = 0; r < n_atoms; ++r) {
            const size_t atom = plan.use_tile_stream && !plan.order_is_perm ? r : m2a[r];
            if (atom < n_atoms) {
                out_forces[3 * atom + 0] += static_cast<double>(f_out[3 * r + 0]);
                out_forces[3 * atom + 1] += static_cast<double>(f_out[3 * r + 1]);
                out_forces[3 * atom + 2] += static_cast<double>(f_out[3 * r + 2]);
            }
        }
    }

    const float* partial = static_cast<const float*>([plan.buf_reduce_out contents]);
    double sum_u = 0.0;
    for (NSUInteger g = 0; g < num_groups; ++g) {
        sum_u += static_cast<double>(partial[g * REDUCE_STRIDE + 0]);
    }

    const double pair_weight = plan.use_tile_stream ? 1.0 : 0.5;
    if (need_vir) {
        double v_acc[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (NSUInteger g = 0; g < num_groups; ++g) {
            const size_t base = g * REDUCE_STRIDE + 3;
            for (int v = 0; v < 9; ++v) {
                v_acc[v] += static_cast<double>(partial[base + v]);
            }
        }
        for (int v = 0; v < 9; ++v) {
            out_virial9[v] = pair_weight * v_acc[v];
        }
    }

    timing.add(NativePhase::Readback, readback_start);
    return pair_weight * sum_u;
}

// reference_q is the exact host coordinate array used to build the supplied
// candidates. Only orthorhombic explicit streaming plans are eligible.
// On success, q/p/f/energies describe the last complete kick-drift-kick step.
// On failure, all host output arrays remain untouched.
XBT_GPU_EXPORT int xbt_gpu_md_spatial_batch_run(
    void* gpu_plan_ptr, double* q, double* p, const double* inv_mass,
    const double* reference_q, const double* box_H, const double* box_Hinv,
    double skin, double dt, int n_steps, double* out_f, double* out_pe,
    double* out_ke, int* out_completed
) {
    if (!gpu_plan_ptr || !q || !p || !inv_mass || !reference_q || !box_H
        || !out_completed || n_steps < 1 || !(skin > 0.0) || !std::isfinite(skin)
        || !std::isfinite(dt) || !std::isfinite(static_cast<float>(dt))) return 0;
    auto& plan = *static_cast<XbtGpuVerletPlan*>(gpu_plan_ptr);
    if (!plan.explicit_compact_stream || !plan.order_is_perm || plan.n_atoms > UINT32_MAX / 3u) return 0;

    const std::array<double, 3> box = {box_H[0], box_H[4], box_H[8]};
    if (box != plan.compact_box || skin != plan.compact_skin) return 0;
    for (int k = 0; k < 9; ++k) {
        if (k % 4 == 0) {
            if (!(box_H[k] > 0.0) || !std::isfinite(box_H[k])
                || !std::isfinite(static_cast<float>(box_H[k]))
                || (box_Hinv && (!std::isfinite(box_Hinv[k]) || std::abs(box_H[k] * box_Hinv[k] - 1.0) > 1e-12))) return 0;
        } else if (box_H[k] != 0.0 || (box_Hinv && box_Hinv[k] != 0.0)) {
            return 0;
        }
    }
    // The reference subtraction, periodic wrap, and squared length each
    // round in float32. Leave a conservative margin across all three axes.
    const double margin = 16 * std::numeric_limits<float>::epsilon() *
        *std::max_element(box.begin(), box.end());
    const double limit = 0.5 * skin - margin;
    if (!(limit > 0.0) || !std::isfinite(static_cast<float>(limit * limit))) return 0;
    const ResidentUniforms u{
        static_cast<uint32_t>(plan.n_atoms), static_cast<float>(dt), static_cast<float>(limit * limit),
        static_cast<float>(box[0]), static_cast<float>(box[1]), static_cast<float>(box[2]),
        static_cast<float>(box[0] - static_cast<float>(box[0])),
        static_cast<float>(box[1] - static_cast<float>(box[1])),
        static_cast<float>(box[2] - static_cast<float>(box[2]))
    };
    MetalContext& ctx = get_metal_context();
    if (!ctx.ensure_init() || !ctx.ensure_resident()) return 0;
    std::lock_guard<std::mutex> lock(plan.eval_mtx);
    NativeTiming timing(plan);
    const auto setup_start = timing.now();

    struct ScopedBuffers {
        id<MTLBuffer> state[2] = {nil, nil};
        id<MTLBuffer> ref = nil;
        id<MTLBuffer> invalid = nil;
        ~ScopedBuffers() {
            [state[0] release]; [state[1] release];
            [ref release]; [invalid release];
        }
    } scratch;
    @autoreleasepool {
        for (auto& buf : scratch.state) {
            buf = [ctx.device newBufferWithLength:plan.n_atoms * sizeof(ResidentState)
                options:MTLResourceStorageModeShared];
        }
        scratch.ref = [ctx.device newBufferWithLength:plan.n_atoms * sizeof(Float4)
            options:MTLResourceStorageModeShared];
        scratch.invalid = [ctx.device newBufferWithLength:sizeof(uint32_t)
            options:MTLResourceStorageModeShared];
    }
    if (!scratch.state[0] || !scratch.state[1] || !scratch.ref || !scratch.invalid) return 0;

    timing.add(NativePhase::Setup, setup_start);
    const auto pack_start = timing.now();
    auto* state = static_cast<ResidentState*>([scratch.state[0] contents]);
    auto* ref = static_cast<Float4*>([scratch.ref contents]);
    auto* packed_q = static_cast<Float4*>([plan.buf_q_f4 contents]);
    auto* invalid = static_cast<uint32_t*>([scratch.invalid contents]);
    *invalid = 0;
    for (size_t i = 0; i < plan.n_atoms; ++i) {
        const size_t k = plan.morton_to_atom[i];
        const float m_inv = static_cast<float>(inv_mass[k]);
        if (!(m_inv > 0.0f) || !std::isfinite(m_inv)) return 0;
        float hi[3], lo[3], ph[3], pl[3], rc[3];
        double d2 = 0.0;
        for (size_t axis = 0; axis < 3; ++axis) {
            const size_t j = 3*k + axis;
            if (!std::isfinite(q[j]) || !std::isfinite(reference_q[j]) || q[j] < 0 || q[j] >= box[axis]
                || !std::isfinite(p[j]) || !std::isfinite(static_cast<float>(p[j]))) return 0;
            hi[axis] = static_cast<float>(q[j]);
            lo[axis] = static_cast<float>(q[j] - hi[axis]);
            ph[axis] = static_cast<float>(p[j]);
            pl[axis] = static_cast<float>(p[j] - ph[axis]);
            if (reference_q[j] >= 0 && reference_q[j] < box[axis]) {
                rc[axis] = static_cast<float>(reference_q[j]);
            } else {
                double wrapped = std::fmod(reference_q[j], box[axis]);
                if (wrapped < 0) wrapped += box[axis];
                rc[axis] = static_cast<float>(wrapped);
            }
            double d = q[j] - static_cast<double>(rc[axis]);
            if (d > 0.5 * box[axis]) d -= box[axis];
            if (d < -0.5 * box[axis]) d += box[axis];
            d2 += d*d;
        }
        if (!(d2 <= limit * limit)) return 0;
        packed_q[i] = Float4{hi[0], hi[1], hi[2], plan.chg_f[i]};
        state[i] = ResidentState{
            packed_q[i], Float4{lo[0], lo[1], lo[2], 0},
            Float4{ph[0], ph[1], ph[2], m_inv}, Float4{pl[0], pl[1], pl[2], 0}
        };
        ref[i] = Float4{rc[0], rc[1], rc[2], 0};
    }
    timing.add(NativePhase::Pack, pack_start);

    const VerletUniforms vu = build_verlet_uniforms(plan, box_H, box_Hinv, 0, false);
    const MTLSize grid = MTLSizeMake(plan.n_atoms, 1, 1);
    const MTLSize workgroup = MTLSizeMake(128, 1, 1);
    int completed = 0;
    for (; completed < n_steps; ++completed) {
        @autoreleasepool {
            const auto encode_start = timing.now();
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            if (!cb) return 0;
            if (completed == 0) clear_tile_forces(cb, plan);
            id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
            if (!encoder) return 0;
            if (completed == 0) {
                encode_tile_forces(encoder, ctx, plan, vu);
                [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            id<MTLBuffer> current = scratch.state[completed % 2];
            id<MTLBuffer> candidate = scratch.state[(completed + 1) % 2];

            [encoder setComputePipelineState:ctx.pso_resident_propose];
            [encoder setBuffer:current offset:0 atIndex:0];
            [encoder setBuffer:candidate offset:0 atIndex:1];
            [encoder setBuffer:plan.buf_f_out offset:0 atIndex:2];
            [encoder setBuffer:scratch.ref offset:0 atIndex:3];
            [encoder setBuffer:scratch.invalid offset:0 atIndex:4];
            [encoder setBytes:&u length:sizeof(u) atIndex:5];
            [encoder dispatchThreads:grid threadsPerThreadgroup:workgroup];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [encoder setComputePipelineState:ctx.pso_resident_commit];
            [encoder setBuffer:candidate offset:0 atIndex:0];
            [encoder setBuffer:plan.buf_q_f4 offset:0 atIndex:1];
            [encoder setBuffer:plan.buf_f_out offset:0 atIndex:2];
            [encoder setBuffer:scratch.invalid offset:0 atIndex:3];
            [encoder setBytes:&u length:sizeof(u) atIndex:4];
            [encoder dispatchThreads:grid threadsPerThreadgroup:workgroup];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_tile_forces(encoder, ctx, plan, vu);
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [encoder setComputePipelineState:ctx.pso_resident_finish];
            [encoder setBuffer:candidate offset:0 atIndex:0];
            [encoder setBuffer:plan.buf_f_out offset:0 atIndex:1];
            [encoder setBuffer:scratch.invalid offset:0 atIndex:2];
            [encoder setBytes:&u length:sizeof(u) atIndex:3];
            [encoder dispatchThreads:grid threadsPerThreadgroup:workgroup];
            [encoder endEncoding];
            timing.add(NativePhase::Encode, encode_start);
            if (!timing.submit(cb, NativePhase::GPU)) return 0;
            if (*invalid) break;
        }
    }

    const NSUInteger red_width = std::min<NSUInteger>([ctx.pso_reduce maxTotalThreadsPerThreadgroup], 256);
    const NSUInteger red_groups = std::min<NSUInteger>(REDUCE_MAX_GROUPS,
        std::max<NSUInteger>(1, (plan.n_atoms + red_width - 1) / red_width));
    ReduceUniforms ru{};
    ru.n_atoms = static_cast<uint32_t>(plan.n_atoms);
    ru.n_nb_energies = static_cast<uint32_t>(plan.n_tile_pairs);
    @autoreleasepool {
        const auto encode_start = timing.now();
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:ctx.pso_reduce];
        [enc setBuffer:plan.buf_u_out offset:0 atIndex:0];
        [enc setBuffer:ctx.dummy_buf offset:0 atIndex:1];
        [enc setBuffer:ctx.dummy_buf offset:0 atIndex:2];
        [enc setBuffer:ctx.dummy_buf offset:0 atIndex:3];
        [enc setBuffer:plan.buf_reduce_out offset:0 atIndex:4];
        [enc setBytes:&ru length:sizeof(ru) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(red_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(red_width, 1, 1)];
        [enc endEncoding];
        timing.add(NativePhase::Encode, encode_start);
        if (!timing.submit(cb, NativePhase::Reduce)) return 0;
    }
    const auto readback_start = timing.now();
    const float* partial = static_cast<const float*>([plan.buf_reduce_out contents]);
    double potential = 0.0;
    for (size_t g = 0; g < red_groups; ++g) potential += partial[g * REDUCE_STRIDE];
    if (!std::isfinite(potential)) return 0;

    state = static_cast<ResidentState*>([scratch.state[completed % 2] contents]);
    const float* f = static_cast<const float*>([plan.buf_f_out contents]);
    double kinetic = 0.0;
    for (size_t i = 0; i < plan.n_atoms; ++i) {
        const ResidentState& s = state[i];
        double px = static_cast<double>(s.p_hi.x) + s.p_lo.x;
        double py = static_cast<double>(s.p_hi.y) + s.p_lo.y;
        double pz = static_cast<double>(s.p_hi.z) + s.p_lo.z;
        if (!std::isfinite(s.q_hi.x) || !std::isfinite(s.q_hi.y) || !std::isfinite(s.q_hi.z)
            || !std::isfinite(s.q_lo.x) || !std::isfinite(s.q_lo.y) || !std::isfinite(s.q_lo.z)
            || !std::isfinite(f[3*i]) || !std::isfinite(f[3*i+1]) || !std::isfinite(f[3*i+2])) return 0;
        kinetic += (px*px + py*py + pz*pz) * inv_mass[plan.morton_to_atom[i]];
    }
    if (!std::isfinite(kinetic)) return 0;
    if (completed > 0) {
        auto canonical = [](float high, float low, double length) {
            const double coord = static_cast<double>(high) + low;
            if (coord >= length) return coord - length;
            if (coord < 0) return length + coord;
            return coord;
        };
        for (size_t i = 0; i < plan.n_atoms; ++i) {
            const size_t k = 3 * plan.morton_to_atom[i];
            const ResidentState& s = state[i];
            q[k] = canonical(s.q_hi.x, s.q_lo.x, box[0]);
            q[k+1] = canonical(s.q_hi.y, s.q_lo.y, box[1]);
            q[k+2] = canonical(s.q_hi.z, s.q_lo.z, box[2]);
            p[k] = static_cast<double>(s.p_hi.x) + s.p_lo.x;
            p[k+1] = static_cast<double>(s.p_hi.y) + s.p_lo.y;
            p[k+2] = static_cast<double>(s.p_hi.z) + s.p_lo.z;
        }
    }
    if (out_f) {
        for (size_t i = 0; i < plan.n_atoms; ++i) {
            const size_t k = 3 * plan.morton_to_atom[i];
            out_f[k] = f[3*i]; out_f[k+1] = f[3*i+1]; out_f[k+2] = f[3*i+2];
        }
    }
    if (out_pe) *out_pe = potential;
    if (out_ke) *out_ke = 0.5 * kinetic;
    *out_completed = completed;
    timing.add(NativePhase::Readback, readback_start);
    return 1;
}

XBT_GPU_EXPORT double xbt_gpu_md_batch_run(
    void* gpu_plan_ptr,
    double* q,
    double* p,
    const double* inv_mass,
    const double* box_H,
    const double* box_Hinv,
    int is_triclinic,
    size_t n_bonds, const int32_t* bond_i, const int32_t* bond_j, const double* bond_k, const double* bond_r0,
    size_t n_angles, const int32_t* ang_i, const int32_t* ang_j, const int32_t* ang_k, const double* ang_ktheta, const double* ang_theta0,
    double dt,
    int n_steps,
    double* out_forces,
    double* out_pe,
    double* out_ke
) {
    if (out_pe) *out_pe = 0.0;
    if (out_ke) *out_ke = 0.0;
    if (!gpu_plan_ptr || !q || !p || !inv_mass || n_steps < 0) {
        return 0.0;
    }

    XbtGpuVerletPlan& plan = *static_cast<XbtGpuVerletPlan*>(gpu_plan_ptr);
    const size_t n_atoms = plan.n_atoms;
    if (n_atoms == 0) {
        return 0.0;
    }

    MetalContext& ctx = get_metal_context();
    if (!ctx.ensure_init()) return 0.0;

    std::lock_guard<std::mutex> lock(plan.eval_mtx);

    // Ensure lazy per-plan batch buffers
    @autoreleasepool {
        id<MTLDevice> dev = ctx.device;
        if (!plan.buf_p_f4) {
            plan.buf_p_f4 = [dev newBufferWithLength:n_atoms * sizeof(Float4) options:MTLResourceStorageModeShared];
        }
        if (!plan.buf_u_bond) {
            plan.buf_u_bond = [dev newBufferWithLength:n_atoms * sizeof(float) options:MTLResourceStorageModeShared];
        }
        if (!plan.buf_atom_bond_ptr) {
            plan.buf_atom_bond_ptr = [dev newBufferWithLength:(n_atoms + 1) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        }
        if (!plan.buf_atom_ang_ptr) {
            plan.buf_atom_ang_ptr = [dev newBufferWithLength:(n_atoms + 1) * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        }
    }
    if (!plan.buf_p_f4 || !plan.buf_u_bond || !plan.buf_atom_bond_ptr || !plan.buf_atom_ang_ptr) {
        return 0.0;
    }

    // Pack q + charge and p + inv_mass into Morton-ordered float4 buffers
    Float4* q_f4 = static_cast<Float4*>([plan.buf_q_f4 contents]);
    Float4* p_f4 = static_cast<Float4*>([plan.buf_p_f4 contents]);
    const int32_t* m2a = plan.morton_to_atom.data();
    const int32_t* a2m = plan.atom_to_morton.data();
    const float* chg_f = plan.chg_f.data();
    for (size_t r = 0; r < n_atoms; ++r) {
        const int32_t atom = m2a[r];
        if (atom >= 0 && static_cast<size_t>(atom) < n_atoms) {
            const size_t ua = static_cast<size_t>(atom);
            q_f4[r] = Float4{
                static_cast<float>(q[3 * ua + 0]),
                static_cast<float>(q[3 * ua + 1]),
                static_cast<float>(q[3 * ua + 2]),
                chg_f[r]
            };
            p_f4[r] = Float4{
                static_cast<float>(p[3 * ua + 0]),
                static_cast<float>(p[3 * ua + 1]),
                static_cast<float>(p[3 * ua + 2]),
                static_cast<float>(inv_mass[ua])
            };
        } else {
            q_f4[r] = Float4{0.0f, 0.0f, 0.0f, 0.0f};
            p_f4[r] = Float4{0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const size_t eff_n_bonds = (n_bonds > 0 && bond_i && bond_j && bond_k && bond_r0) ? n_bonds : 0;
    const size_t eff_n_angles = (n_angles > 0 && ang_i && ang_j && ang_k && ang_ktheta && ang_theta0) ? n_angles : 0;
    const bool has_bonded = (eff_n_bonds > 0 || eff_n_angles > 0);

    if (has_bonded) {
        const uint64_t topo_hash = hash_bonded_topology(
            eff_n_bonds, bond_i, bond_j, bond_k, bond_r0,
            eff_n_angles, ang_i, ang_j, ang_k, ang_ktheta, ang_theta0
        );

        if (!plan.bonded_cached ||
            plan.cached_n_bonds != eff_n_bonds ||
            plan.cached_n_angles != eff_n_angles ||
            plan.cached_topo_hash != topo_hash) {

            uint32_t* atom_bond_ptr = static_cast<uint32_t*>([plan.buf_atom_bond_ptr contents]);
            if (eff_n_bonds == 0) {
                std::memset(atom_bond_ptr, 0, (n_atoms + 1) * sizeof(uint32_t));
            } else {
                @autoreleasepool {
                    MetalContext::ensure_shared_buf(ctx.device, plan.buf_bond_atoms, plan.bond_cap, eff_n_bonds * sizeof(UInt2));
                    MetalContext::ensure_shared_buf(ctx.device, plan.buf_bond_kr0, plan.bond_cap, eff_n_bonds * sizeof(Float2));
                    MetalContext::ensure_shared_buf(ctx.device, plan.buf_atom_bond_idx, plan.bond_idx_cap, 2 * eff_n_bonds * sizeof(uint32_t));
                }
                UInt2* b_atoms = static_cast<UInt2*>([plan.buf_bond_atoms contents]);
                Float2* b_kr0 = static_cast<Float2*>([plan.buf_bond_kr0 contents]);
                uint32_t* b_idx = static_cast<uint32_t*>([plan.buf_atom_bond_idx contents]);

                std::vector<uint32_t> counts(n_atoms, 0);
                for (size_t b = 0; b < eff_n_bonds; ++b) {
                    const int32_t ai = bond_i[b];
                    const int32_t aj = bond_j[b];
                    if (ai >= 0 && static_cast<size_t>(ai) < n_atoms &&
                        aj >= 0 && static_cast<size_t>(aj) < n_atoms) {
                        const int32_t ri = a2m[ai];
                        const int32_t rj = a2m[aj];
                        if (ri >= 0 && rj >= 0) {
                            b_atoms[b] = UInt2{static_cast<uint32_t>(ri), static_cast<uint32_t>(rj)};
                            b_kr0[b] = Float2{static_cast<float>(bond_k[b]), static_cast<float>(bond_r0[b])};
                            counts[static_cast<size_t>(ri)]++;
                            counts[static_cast<size_t>(rj)]++;
                            continue;
                        }
                    }
                    b_atoms[b] = UInt2{0u, 0u};
                    b_kr0[b] = Float2{0.0f, 0.0f};
                }

                atom_bond_ptr[0] = 0;
                for (size_t r = 0; r < n_atoms; ++r) {
                    atom_bond_ptr[r + 1] = atom_bond_ptr[r] + counts[r];
                }
                std::vector<uint32_t> write_pos(atom_bond_ptr, atom_bond_ptr + n_atoms);
                for (size_t b = 0; b < eff_n_bonds; ++b) {
                    const int32_t ai = bond_i[b];
                    const int32_t aj = bond_j[b];
                    if (ai >= 0 && static_cast<size_t>(ai) < n_atoms &&
                        aj >= 0 && static_cast<size_t>(aj) < n_atoms) {
                        const int32_t ri = a2m[ai];
                        const int32_t rj = a2m[aj];
                        if (ri >= 0 && rj >= 0) {
                            b_idx[write_pos[static_cast<size_t>(ri)]++] = (static_cast<uint32_t>(b) << 1u) | 0u;
                            b_idx[write_pos[static_cast<size_t>(rj)]++] = (static_cast<uint32_t>(b) << 1u) | 1u;
                        }
                    }
                }
            }

            uint32_t* atom_ang_ptr = static_cast<uint32_t*>([plan.buf_atom_ang_ptr contents]);
            if (eff_n_angles == 0) {
                std::memset(atom_ang_ptr, 0, (n_atoms + 1) * sizeof(uint32_t));
            } else {
                @autoreleasepool {
                    MetalContext::ensure_shared_buf(ctx.device, plan.buf_ang_atoms, plan.ang_cap, eff_n_angles * sizeof(UInt4));
                    MetalContext::ensure_shared_buf(ctx.device, plan.buf_ang_kt0, plan.ang_cap, eff_n_angles * sizeof(Float2));
                    MetalContext::ensure_shared_buf(ctx.device, plan.buf_atom_ang_idx, plan.ang_idx_cap, 3 * eff_n_angles * sizeof(uint32_t));
                }
                UInt4* a_atoms = static_cast<UInt4*>([plan.buf_ang_atoms contents]);
                Float2* a_kt0 = static_cast<Float2*>([plan.buf_ang_kt0 contents]);
                uint32_t* a_idx = static_cast<uint32_t*>([plan.buf_atom_ang_idx contents]);

                std::vector<uint32_t> counts(n_atoms, 0);
                for (size_t a = 0; a < eff_n_angles; ++a) {
                    const int32_t ai = ang_i[a];
                    const int32_t aj = ang_j[a];
                    const int32_t ak = ang_k[a];
                    if (ai >= 0 && static_cast<size_t>(ai) < n_atoms &&
                        aj >= 0 && static_cast<size_t>(aj) < n_atoms &&
                        ak >= 0 && static_cast<size_t>(ak) < n_atoms) {
                        const int32_t ri = a2m[ai];
                        const int32_t rj = a2m[aj];
                        const int32_t rk = a2m[ak];
                        if (ri >= 0 && rj >= 0 && rk >= 0) {
                            a_atoms[a] = UInt4{static_cast<uint32_t>(ri), static_cast<uint32_t>(rj), static_cast<uint32_t>(rk), 0u};
                            a_kt0[a] = Float2{static_cast<float>(ang_ktheta[a]), static_cast<float>(ang_theta0[a])};
                            counts[static_cast<size_t>(ri)]++;
                            counts[static_cast<size_t>(rj)]++;
                            counts[static_cast<size_t>(rk)]++;
                            continue;
                        }
                    }
                    a_atoms[a] = UInt4{0u, 0u, 0u, 0u};
                    a_kt0[a] = Float2{0.0f, 0.0f};
                }

                atom_ang_ptr[0] = 0;
                for (size_t r = 0; r < n_atoms; ++r) {
                    atom_ang_ptr[r + 1] = atom_ang_ptr[r] + counts[r];
                }
                std::vector<uint32_t> write_pos(atom_ang_ptr, atom_ang_ptr + n_atoms);
                for (size_t a = 0; a < eff_n_angles; ++a) {
                    const int32_t ai = ang_i[a];
                    const int32_t aj = ang_j[a];
                    const int32_t ak = ang_k[a];
                    if (ai >= 0 && static_cast<size_t>(ai) < n_atoms &&
                        aj >= 0 && static_cast<size_t>(aj) < n_atoms &&
                        ak >= 0 && static_cast<size_t>(ak) < n_atoms) {
                        const int32_t ri = a2m[ai];
                        const int32_t rj = a2m[aj];
                        const int32_t rk = a2m[ak];
                        if (ri >= 0 && rj >= 0 && rk >= 0) {
                            a_idx[write_pos[static_cast<size_t>(ri)]++] = (static_cast<uint32_t>(a) << 2u) | 0u;
                            a_idx[write_pos[static_cast<size_t>(rj)]++] = (static_cast<uint32_t>(a) << 2u) | 1u;
                            a_idx[write_pos[static_cast<size_t>(rk)]++] = (static_cast<uint32_t>(a) << 2u) | 2u;
                        }
                    }
                }
            }

            plan.bonded_cached = true;
            plan.cached_n_bonds = eff_n_bonds;
            plan.cached_n_angles = eff_n_angles;
            plan.cached_topo_hash = topo_hash;
        }
    }

    const VerletUniforms u = build_verlet_uniforms(plan, box_H, box_Hinv, is_triclinic, false);
    const NSUInteger tg_nb = std::min<NSUInteger>([ctx.pso_verlet_novir maxTotalThreadsPerThreadgroup], 256);
    const NSUInteger tg_kd = std::min<NSUInteger>([ctx.pso_verlet_kd maxTotalThreadsPerThreadgroup], 256);
    const NSUInteger tg_bnd = std::min<NSUInteger>([ctx.pso_bonded maxTotalThreadsPerThreadgroup], 256);
    const NSUInteger red_tg_w = std::min<NSUInteger>([ctx.pso_reduce maxTotalThreadsPerThreadgroup], 256);
    const NSUInteger num_groups = std::min<NSUInteger>(REDUCE_MAX_GROUPS, std::max<NSUInteger>(1, (n_atoms + red_tg_w - 1) / red_tg_w));

    const MTLSize gridSize = MTLSizeMake(static_cast<NSUInteger>(n_atoms), 1, 1);
    const MTLSize gridSizeNb = MTLSizeMake(static_cast<NSUInteger>(n_atoms) * 8u, 1, 1);
    const MTLSize tgSizeNb = MTLSizeMake(tg_nb, 1, 1);
    const MTLSize tgSizeKd = MTLSizeMake(tg_kd, 1, 1);
    const MTLSize tgSizeBnd = MTLSizeMake(tg_bnd, 1, 1);

    id<MTLBuffer> buf_b_idx   = (eff_n_bonds > 0 && plan.buf_atom_bond_idx) ? plan.buf_atom_bond_idx : ctx.dummy_buf;
    id<MTLBuffer> buf_b_atoms = (eff_n_bonds > 0 && plan.buf_bond_atoms)    ? plan.buf_bond_atoms    : ctx.dummy_buf;
    id<MTLBuffer> buf_b_kr0   = (eff_n_bonds > 0 && plan.buf_bond_kr0)      ? plan.buf_bond_kr0      : ctx.dummy_buf;
    id<MTLBuffer> buf_a_idx   = (eff_n_angles > 0 && plan.buf_atom_ang_idx) ? plan.buf_atom_ang_idx  : ctx.dummy_buf;
    id<MTLBuffer> buf_a_atoms = (eff_n_angles > 0 && plan.buf_ang_atoms)    ? plan.buf_ang_atoms     : ctx.dummy_buf;
    id<MTLBuffer> buf_a_kt0   = (eff_n_angles > 0 && plan.buf_ang_kt0)      ? plan.buf_ang_kt0       : ctx.dummy_buf;

    @autoreleasepool {
        id<MTLCommandBuffer> cmdBuf = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];

        auto encode_forces = [&]() {
            if (plan.use_tile_stream) {
                [enc endEncoding];
                clear_tile_forces(cmdBuf, plan);
                enc = [cmdBuf computeCommandEncoder];
                encode_tile_forces(enc, ctx, plan, u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                [enc setComputePipelineState:ctx.pso_verlet_novir];
                [enc setBuffer:plan.buf_q_f4      offset:0 atIndex:0];
                [enc setBuffer:plan.buf_sig_eps   offset:0 atIndex:1];
                [enc setBuffer:plan.buf_row_ptr   offset:0 atIndex:2];
                [enc setBuffer:plan.buf_col_idx   offset:0 atIndex:3];
                [enc setBuffer:plan.buf_wlj       offset:0 atIndex:4];
                [enc setBuffer:plan.buf_wcoul     offset:0 atIndex:5];
                [enc setBuffer:plan.buf_dsf_table offset:0 atIndex:6];
                [enc setBuffer:plan.buf_f_out     offset:0 atIndex:7];
                [enc setBuffer:plan.buf_u_out     offset:0 atIndex:8];
                [enc setBuffer:plan.buf_vir_out   offset:0 atIndex:9];
                [enc setBytes:&u length:sizeof(VerletUniforms) atIndex:10];
                [enc dispatchThreads:gridSizeNb threadsPerThreadgroup:tgSizeNb];
            }

            if (has_bonded) {
                [enc setComputePipelineState:ctx.pso_bonded];
                [enc setBuffer:plan.buf_q_f4          offset:0 atIndex:0];
                [enc setBuffer:plan.buf_atom_bond_ptr offset:0 atIndex:1];
                [enc setBuffer:buf_b_idx              offset:0 atIndex:2];
                [enc setBuffer:buf_b_atoms            offset:0 atIndex:3];
                [enc setBuffer:buf_b_kr0              offset:0 atIndex:4];
                [enc setBuffer:plan.buf_atom_ang_ptr  offset:0 atIndex:5];
                [enc setBuffer:buf_a_idx              offset:0 atIndex:6];
                [enc setBuffer:buf_a_atoms            offset:0 atIndex:7];
                [enc setBuffer:buf_a_kt0              offset:0 atIndex:8];
                [enc setBuffer:plan.buf_f_out         offset:0 atIndex:9];
                [enc setBuffer:plan.buf_u_bond        offset:0 atIndex:10];
                [enc setBytes:&u length:sizeof(VerletUniforms) atIndex:11];
                [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSizeBnd];
            }
        };

        auto encode_kick_drift = [&](float kick_dt, float drift_dt) {
            IntegratorUniforms iu{};
            iu.n_atoms = static_cast<uint32_t>(n_atoms);
            iu.kick_dt = kick_dt;
            iu.drift_dt = drift_dt;
            iu._pad0 = 0u;
            [enc setComputePipelineState:ctx.pso_verlet_kd];
            [enc setBuffer:plan.buf_q_f4  offset:0 atIndex:0];
            [enc setBuffer:plan.buf_p_f4  offset:0 atIndex:1];
            [enc setBuffer:plan.buf_f_out offset:0 atIndex:2];
            [enc setBytes:&iu length:sizeof(IntegratorUniforms) atIndex:3];
            [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSizeKd];
        };

        // Initial force evaluation at q(0)
        encode_forces();

        constexpr int STEPS_PER_CMDBUF = 100;
        if (n_steps > 0) {
            for (int step = 0; step < n_steps; ++step) {
                if (step > 0 && (step % STEPS_PER_CMDBUF) == 0) {
                    [enc endEncoding];
                    [cmdBuf commit];
                    cmdBuf = [ctx.queue commandBuffer];
                    enc = [cmdBuf computeCommandEncoder];
                }
                const float kick_dt = (step == 0)
                    ? static_cast<float>(0.5 * dt)
                    : static_cast<float>(dt);
                encode_kick_drift(kick_dt, static_cast<float>(dt));
                encode_forces();
            }
            encode_kick_drift(static_cast<float>(0.5 * dt), 0.0f);
        }

        ReduceUniforms ru{};
        ru.n_atoms = static_cast<uint32_t>(n_atoms);
        ru.n_nb_energies = plan.use_tile_stream ? static_cast<uint32_t>(plan.n_tile_pairs) : ru.n_atoms;
        ru.compute_virial = 0u;
        ru.has_bonded = has_bonded ? 1u : 0u;
        ru.compute_ke = 1u;

        [enc setComputePipelineState:ctx.pso_reduce];
        [enc setBuffer:plan.buf_u_out      offset:0 atIndex:0];
        [enc setBuffer:ctx.dummy_buf       offset:0 atIndex:1];
        [enc setBuffer:plan.buf_u_bond     offset:0 atIndex:2];
        [enc setBuffer:plan.buf_p_f4       offset:0 atIndex:3];
        [enc setBuffer:plan.buf_reduce_out offset:0 atIndex:4];
        [enc setBytes:&ru length:sizeof(ReduceUniforms) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(num_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(red_tg_w, 1, 1)];

        [enc endEncoding];
        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
        if ([cmdBuf status] != MTLCommandBufferStatusCompleted) {
            return std::numeric_limits<double>::quiet_NaN();
        }
    }

    // Unpack final q, p, and optional final forces in original atom order
    const Float4* q_out_f4 = static_cast<const Float4*>([plan.buf_q_f4 contents]);
    const Float4* p_out_f4 = static_cast<const Float4*>([plan.buf_p_f4 contents]);
    const float* f_out = static_cast<const float*>([plan.buf_f_out contents]);

    for (size_t r = 0; r < n_atoms; ++r) {
        const int32_t atom = m2a[r];
        if (atom >= 0 && static_cast<size_t>(atom) < n_atoms) {
            const size_t ua = static_cast<size_t>(atom);
            q[3 * ua + 0] = static_cast<double>(q_out_f4[r].x);
            q[3 * ua + 1] = static_cast<double>(q_out_f4[r].y);
            q[3 * ua + 2] = static_cast<double>(q_out_f4[r].z);
            p[3 * ua + 0] = static_cast<double>(p_out_f4[r].x);
            p[3 * ua + 1] = static_cast<double>(p_out_f4[r].y);
            p[3 * ua + 2] = static_cast<double>(p_out_f4[r].z);
            if (out_forces) {
                out_forces[3 * ua + 0] = static_cast<double>(f_out[3 * r + 0]);
                out_forces[3 * ua + 1] = static_cast<double>(f_out[3 * r + 1]);
                out_forces[3 * ua + 2] = static_cast<double>(f_out[3 * r + 2]);
            }
        }
    }

    const float* partial = static_cast<const float*>([plan.buf_reduce_out contents]);
    double sum_u_nb = 0.0;
    double sum_u_bond = 0.0;
    double sum_ke = 0.0;
    for (NSUInteger g = 0; g < num_groups; ++g) {
        const size_t base = g * REDUCE_STRIDE;
        sum_u_nb   += static_cast<double>(partial[base + 0]);
        sum_u_bond += static_cast<double>(partial[base + 1]);
        sum_ke     += static_cast<double>(partial[base + 2]);
    }

    const double pe = (plan.use_tile_stream ? sum_u_nb : 0.5 * sum_u_nb) + sum_u_bond;
    if (out_pe) *out_pe = pe;
    if (out_ke) *out_ke = sum_ke;
    return pe + sum_ke;
}

XBT_GPU_EXPORT void xbt_gpu_verlet_plan_destroy(void* gpu_plan_ptr) {
    if (!gpu_plan_ptr) return;
    delete static_cast<XbtGpuVerletPlan*>(gpu_plan_ptr);
}

XBT_GPU_EXPORT size_t xbt_gpu_verlet_plan_num_pairs(void* gpu_plan_ptr) {
    if (!gpu_plan_ptr) return 0;
    const XbtGpuVerletPlan* plan = static_cast<const XbtGpuVerletPlan*>(gpu_plan_ptr);
    return plan->unique_undirected_pairs;
}

XBT_GPU_EXPORT void xbt_gpu_ternary_matvec_dualrail(
    size_t M,
    size_t K_words,
    const uint64_t* W_P,
    const uint64_t* W_N,
    const double* row_scales,
    const uint64_t* x_P,
    const uint64_t* x_N,
    double x_scale,
    double* y_out
) {
    if (!y_out || M == 0) return;
    if (K_words == 0 || (!W_P && !W_N) || (!x_P && !x_N)) {
        std::memset(y_out, 0, M * sizeof(double));
        return;
    }

    MetalContext& ctx = get_metal_context();
    if (!ctx.ensure_init()) return;

    std::lock_guard<std::mutex> lk(ctx.scratch_mtx);

    const size_t W_bytes = M * K_words * sizeof(uint64_t);
    const size_t x_bytes = K_words * sizeof(uint64_t);
    const size_t acc_bytes = M * sizeof(int64_t);

    id<MTLBuffer> buf_WP = W_P ? MetalContext::ensure_shared_buf(ctx.device, ctx.mv_WP, ctx.mv_W_cap, W_bytes) : ctx.dummy_buf;
    id<MTLBuffer> buf_WN = W_N ? MetalContext::ensure_shared_buf(ctx.device, ctx.mv_WN, ctx.mv_W_cap, W_bytes) : ctx.dummy_buf;
    id<MTLBuffer> buf_xP = x_P ? MetalContext::ensure_shared_buf(ctx.device, ctx.mv_xP, ctx.mv_x_cap, x_bytes) : ctx.dummy_buf;
    id<MTLBuffer> buf_xN = x_N ? MetalContext::ensure_shared_buf(ctx.device, ctx.mv_xN, ctx.mv_x_cap, x_bytes) : ctx.dummy_buf;
    id<MTLBuffer> buf_acc = MetalContext::ensure_shared_buf(ctx.device, ctx.mv_acc, ctx.mv_acc_cap, acc_bytes);

    if (W_P) std::memcpy([buf_WP contents], W_P, W_bytes);
    if (W_N) std::memcpy([buf_WN contents], W_N, W_bytes);
    if (x_P) std::memcpy([buf_xP contents], x_P, x_bytes);
    if (x_N) std::memcpy([buf_xN contents], x_N, x_bytes);

    MatvecUniforms u{};
    u.M = static_cast<uint32_t>(M);
    u.K_words = static_cast<uint32_t>(K_words);
    u.has_WP = W_P ? 1u : 0u;
    u.has_WN = W_N ? 1u : 0u;
    u.has_xP = x_P ? 1u : 0u;
    u.has_xN = x_N ? 1u : 0u;

    @autoreleasepool {
        id<MTLCommandBuffer> cmdBuf = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];

        [enc setComputePipelineState:ctx.pso_matvec];
        [enc setBuffer:buf_WP  offset:0 atIndex:0];
        [enc setBuffer:buf_WN  offset:0 atIndex:1];
        [enc setBuffer:buf_xP  offset:0 atIndex:2];
        [enc setBuffer:buf_xN  offset:0 atIndex:3];
        [enc setBuffer:buf_acc offset:0 atIndex:4];
        [enc setBytes:&u length:sizeof(MatvecUniforms) atIndex:5];

        const NSUInteger max_tg = [ctx.pso_matvec maxTotalThreadsPerThreadgroup];
        const NSUInteger tg_w = std::min<NSUInteger>(max_tg, 256);
        const MTLSize tgSize = MTLSizeMake(tg_w, 1, 1);
        const MTLSize gridSize = MTLSizeMake(static_cast<NSUInteger>(M), 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
        [enc endEncoding];

        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
    }

    const int64_t* acc_ptr = static_cast<const int64_t*>([buf_acc contents]);
    for (size_t m = 0; m < M; ++m) {
        const double r_scale = row_scales ? row_scales[m] : 1.0;
        y_out[m] = r_scale * x_scale * static_cast<double>(acc_ptr[m]);
    }
}

XBT_GPU_EXPORT double xbt_gpu_msm_stencil27(
    size_t Ml,
    const double* Q_grid,
    const double* stencil_k27,
    double prefactor,
    double* out_Phi_grid
) {
    if (Ml == 0 || !Q_grid || !stencil_k27 || !out_Phi_grid) {
        return 0.0;
    }

    MetalContext& ctx = get_metal_context();
    if (!ctx.ensure_init()) return 0.0;

    std::lock_guard<std::mutex> lk(ctx.scratch_mtx);

    const size_t n_pts = Ml * Ml * Ml;
    const size_t grid_bytes = n_pts * sizeof(float);
    id<MTLBuffer> buf_Q = MetalContext::ensure_shared_buf(ctx.device, ctx.st_Q, ctx.st_grid_cap, grid_bytes);
    id<MTLBuffer> buf_Phi = MetalContext::ensure_shared_buf(ctx.device, ctx.st_Phi, ctx.st_grid_cap, grid_bytes);
    if (!ctx.st_k27) {
        ctx.st_k27 = [ctx.device newBufferWithLength:27 * sizeof(float) options:MTLResourceStorageModeShared];
    }

    float* q_f = static_cast<float*>([buf_Q contents]);
    for (size_t i = 0; i < n_pts; ++i) {
        q_f[i] = static_cast<float>(Q_grid[i]);
    }

    float* k27_f = static_cast<float*>([ctx.st_k27 contents]);
    for (int t = 0; t < 27; ++t) {
        k27_f[t] = static_cast<float>(stencil_k27[t]);
    }

    const uint32_t u_Ml = static_cast<uint32_t>(Ml);

    @autoreleasepool {
        id<MTLCommandBuffer> cmdBuf = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];

        [enc setComputePipelineState:ctx.pso_stencil27];
        [enc setBuffer:buf_Q      offset:0 atIndex:0];
        [enc setBuffer:ctx.st_k27 offset:0 atIndex:1];
        [enc setBuffer:buf_Phi    offset:0 atIndex:2];
        [enc setBytes:&u_Ml length:sizeof(uint32_t) atIndex:3];

        const MTLSize tgSize = MTLSizeMake(4, 4, 4);
        const MTLSize gridSize = MTLSizeMake(static_cast<NSUInteger>(Ml),
                                             static_cast<NSUInteger>(Ml),
                                             static_cast<NSUInteger>(Ml));

        [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
        [enc endEncoding];

        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
    }

    const float* phi_f = static_cast<const float*>([buf_Phi contents]);
    double sum_qp = 0.0;
    for (size_t i = 0; i < n_pts; ++i) {
        const double pval = static_cast<double>(phi_f[i]);
        out_Phi_grid[i] = pval;
        sum_qp += Q_grid[i] * pval;
    }

    return 0.5 * prefactor * sum_qp;
}

// ==============================================================================
// Biology-MM v3.1.0: Apple Metal OBC2 Generalized Born Compute Kernel (Active AA Zone)
// Computes HCT descreening integrals and OBC2 effective Born radii R_i in parallel on GPU.
// ==============================================================================
static const char* kOBC2MetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void obc2_born_radii_kernel(
    device const float4* pos_rho     [[buffer(0)]], // xyz (nm), w = rho_i
    device const float2* rbondi_srho [[buffer(1)]], // x = r_bondi, y = S_i * rho_i
    device float* out_R              [[buffer(2)]],
    constant uint& N                 [[buffer(3)]],
    constant float& rcut             [[buffer(4)]],
    uint gid                         [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float4 pi = pos_rho[gid];
    float rho_i = pi.w;
    float r_bondi_i = rbondi_srho[gid].x;
    float I_sum = 0.0f;
    for (uint j = 0; j < N; ++j) {
        if (j == gid) continue;
        float4 pj = pos_rho[j];
        float3 d = pi.xyz - pj.xyz;
        float r2 = dot(d, d);
        if (r2 >= rcut * rcut || r2 < 1e-10f) continue;
        float r = sqrt(r2);
        float sr_j = rbondi_srho[j].y;
        float U = r + sr_j;
        if (U <= rho_i) continue;
        float L = max(rho_i, fabs(r - sr_j));
        float invL = 1.0f / L;
        float invU = 1.0f / U;
        float invR = 1.0f / r;
        I_sum += 0.5f * (invL - invU + 0.25f * (r - sr_j * sr_j * invR) * (invU * invU - invL * invL) + 0.5f * invR * log(L * invU));
    }
    float psi = rho_i * I_sum;
    float poly = 1.0f * psi - 0.8f * psi * psi + 4.85f * psi * psi * psi;
    float invR = max((1.0f / rho_i) - (tanh(poly) / r_bondi_i), 0.2f);
    out_R[gid] = 1.0f / invR;
}
)MSL";
