using Test
using FoundationCore
using LinearAlgebra
using Random

const T = FoundationCore.Types
const F = FoundationCore.Factors
const D = FoundationCore.Dynamics
const S = FoundationCore.Sampling
const RS = FoundationCore.ResolvedSystem
const IG = FoundationCore.InteractionGraph
const ACF = FoundationCore.AdvancedChemistryFactors

const CHEM_UNITS = FoundationCore.Chemistry.CHEM_UNITS

function _skew_triclinic_box(L::Float64 = 3.2)
    H = [L       0.21*L  0.09*L;
         0.0     0.94*L  0.14*L;
         0.0     0.0     0.97*L]
    return T.TriclinicBox(H)
end

@inline function _fd4_stencil(eval_fn, x0::Float64, h::Float64)
    fp2 = eval_fn(x0 + 2.0 * h)
    fp1 = eval_fn(x0 + h)
    fm1 = eval_fn(x0 - h)
    fm2 = eval_fn(x0 - 2.0 * h)
    return (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h)
end

function _check_forces_and_box_fd4(fac::F.AbstractFactor, q::Matrix{Float64},
                                   box::T.TriclinicBox, units::T.Units;
                                   h_q::Float64 = 1e-5, h_box::Float64 = 1e-5,
                                   tol::Float64 = 1e-8)
    N = size(q, 2)
    ctx = F.Context(box, units, N)
    F_an = zeros(3, N)
    U0 = F.evaluate!(F_an, fac, q, ctx)
    @test isfinite(U0)
    @test all(isfinite, F_an)

    # 4th-order central FD on all 3*N force components: F = -∂U/∂q
    F_fd = zeros(3, N)
    F_tmp = zeros(3, N)
    qp = copy(q)
    for j in 1:N, d in 1:3
        q0 = q[d, j]
        dU = _fd4_stencil(q0, h_q) do val
            qp[d, j] = val
            u = F.evaluate!(F_tmp, fac, qp, ctx)
            qp[d, j] = q0
            return u
        end
        F_fd[d, j] = -dU
    end
    max_f_err = maximum(abs, F_an .- F_fd)
    @test max_f_err < tol

    # 4th-order central FD on all 9 entries of triclinic G = ∂U/∂h|_s
    G_an = zeros(3, 3)
    ACF.accumulate_box_derivative!(G_an, fac, q, ctx)
    @test all(isfinite, G_an)

    H0 = copy(box.H)
    s_frac = box.Hinv * q
    G_fd = zeros(3, 3)
    for b in 1:3, a in 1:3
        h0 = H0[a, b]
        G_fd[a, b] = _fd4_stencil(h0, h_box) do val
            Hp = copy(H0)
            Hp[a, b] = val
            b_pert = T.TriclinicBox(Hp)
            q_pert = Hp * s_frac
            ctx_pert = F.Context(b_pert, units, N)
            return F.evaluate!(F_tmp, fac, q_pert, ctx_pert)
        end
    end
    max_g_err = maximum(abs, G_an .- G_fd)
    @test max_g_err < tol
    return (max_f_err = max_f_err, max_g_err = max_g_err)
end

function _check_scalar_param_fd4(rebuild_fn, g_an::Real, p0::Float64,
                                 q::Matrix{Float64}, ctx::F.Context;
                                 h::Float64 = 1e-5, tol::Float64 = 1e-8)
    F_tmp = zeros(3, ctx.N)
    fd = _fd4_stencil(p0, h) do val
        fac = rebuild_fn(val)
        return F.evaluate!(F_tmp, fac, q, ctx)
    end
    err = abs(Float64(g_an) - fd)
    @test err < tol
    return err
end

function _check_array_param_fd4(rebuild_fn, g_an::AbstractArray{Float64},
                                p0::AbstractArray{Float64},
                                q::Matrix{Float64}, ctx::F.Context;
                                h::Float64 = 1e-5, tol::Float64 = 1e-8)
    F_tmp = zeros(3, ctx.N)
    max_err = 0.0
    for idx in eachindex(p0)
        v0 = p0[idx]
        fd = _fd4_stencil(v0, h) do val
            pp = copy(p0)
            pp[idx] = val
            fac = rebuild_fn(pp)
            return F.evaluate!(F_tmp, fac, q, ctx)
        end
        err = abs(g_an[idx] - fd)
        max_err = max(max_err, err)
        @test err < tol
    end
    return max_err
end

@testset "InteractionGraph & AdvancedChemistryFactors Suite" begin

@testset "1. InteractionGraph lexical determinism, virial == -h*G', and box_derivative_support" begin
    box = _skew_triclinic_box(3.0)
    q = [0.20 0.37 0.55 0.72 0.90;
         0.15 0.24 0.12 0.31 0.19;
         0.10 0.18 0.29 0.22 0.38]
    ctx = F.Context(box, CHEM_UNITS, 5)

    f_fene = ACF.FENEBondFactor(1, 2, 1200.0, 0.35)
    f_mie  = ACF.MiePairFactor(; pairs = [(1, 3), (2, 4)], sigma_nm = 0.32, epsilon_kj_mol = 0.8, n = 10.0, m = 6.0)
    f_rb   = ACF.RyckaertBellemansFactor(1, 2, 3, 4, [2.1, -1.3, 0.8, 1.7, -0.4, 0.6])

    g1 = IG.InteractionGraph(:zeta => f_rb, :alpha => f_fene, :mu => f_mie)
    g2 = IG.InteractionGraph([:mu => f_mie, :zeta => f_rb, :alpha => f_fene])
    @test collect(keys(g1)) == [:alpha, :mu, :zeta]
    @test collect(keys(g2)) == [:alpha, :mu, :zeta]

    res1 = IG.evaluate_graph(g1, q, ctx; with_box = true, with_params = true)
    res2 = IG.evaluate_graph(g2, q, ctx; with_box = true, with_params = true)
    @test res1.energy == res2.energy
    @test res1.forces == res2.forces
    @test res1.cell_gradient == res2.cell_gradient
    @test res1.terms[:alpha] != 0.0
    @test haskey(res1.parameter_gradients, "alpha.k")
    @test haskey(res1.parameter_gradients, "mu.sigma_nm")
    @test haskey(res1.parameter_gradients, "zeta.C")

    # Exact virial == -h * G'
    vir_tric = IG.virial_graph(g1, q, ctx)
    @test vir_tric ≈ -box.H * transpose(res1.cell_gradient) atol=1e-13 rtol=1e-13

    box_ortho = T.OrthorhombicBox((3.0, 3.1, 3.2))
    ctx_ortho = F.Context(box_ortho, CHEM_UNITS, 5)
    res_ortho = IG.evaluate_graph(g1, q, ctx_ortho; with_box = true)
    vir_ortho = IG.virial_graph(g1, q, ctx_ortho)
    H_ortho = Diagonal([3.0, 3.1, 3.2])
    @test vir_ortho ≈ -H_ortho * transpose(res_ortho.cell_gradient) atol=1e-13 rtol=1e-13

    # ResolvedSystem.box_derivative_support(f) === nothing for all 12 new factors
    f_buf  = ACF.Buffered147Factor(; pairs = [(1, 3)], rmin_nm = 0.36, epsilon_kj_mol = 0.7)
    f_1264 = ACF.LJ1264Factor(; pairs = [(1, 4)], sigma_nm = 0.31, epsilon_kj_mol = 0.6, c4_kj_nm4_mol = 0.015)
    f_slab = ACF.SlabDipoleCorrectionFactor([0.4, -0.4, 0.25, -0.25, 0.0])
    f_bb   = ACF.BondBondFactor((1, 2), (2, 3), 150.0, 0.18, 0.19)
    f_ba   = ACF.BondAngleFactor((1, 2), (1, 2, 3), 110.0, 0.18, 1.9)
    f_aa   = ACF.AngleAngleFactor((1, 2, 3), (2, 3, 4), 85.0, 1.9, 2.0)
    f_bt   = ACF.BondTorsionFactor((1, 2), (1, 2, 3, 4), [1.2, -0.6, 0.3], 0.18)
    f_at   = ACF.AngleTorsionFactor((1, 2, 3), (1, 2, 3, 4), [0.9, -0.5, 0.4], 1.9)
    f_vs   = ACF.VirtualSiteFactor(
        ACF.MiePairFactor(; pairs = [(4, 5)], sigma_nm = 0.30, epsilon_kj_mol = 0.5),
        [ACF.OutOfPlaneVirtualSite(5, 1, 2, 3, 0.2, 0.3, 0.4)]
    )
    for fac in (f_mie, f_buf, f_1264, f_slab, f_fene, f_rb, f_bb, f_ba, f_aa, f_bt, f_at, f_vs)
        @test RS.box_derivative_support(fac) === nothing
    end
end

@testset "2. Nonbonded factors FD4 (forces, 9-entry triclinic G, param gradients)" begin
    box = _skew_triclinic_box(3.4)

    # 2a. MiePairFactor (explicit pairs, scales, exclusions, quintic C2 switch)
    q_pair = [0.30 0.72 1.25 1.95 2.40;
              0.25 0.42 0.85 0.50 1.15;
              0.20 0.31 0.48 0.90 0.35]
    # Pairs: (1,2) ~ 0.464 nm (inside rs=0.65), (2,3) ~ 0.703 nm (in [0.65, 0.95]), (1,3) excluded, (3,4) ~ 0.890 nm (in [0.65, 0.95])
    pairs_exp = [(1, 2), (1, 3), (2, 3), (3, 4)]
    excl_exp = [(1, 3)]
    scales_exp = Dict((2, 3) => 0.5)
    rs_mie = 0.65
    rc_mie = 0.95
    f_mie_exp = ACF.MiePairFactor(; pairs = pairs_exp, sigma_nm = 0.35, epsilon_kj_mol = 1.2,
                                  n = 11.0, m = 5.5, exclusions = excl_exp, scales = scales_exp,
                                  switch_nm = rs_mie, cutoff_nm = rc_mie)
    _check_forces_and_box_fd4(f_mie_exp, q_pair, box, CHEM_UNITS)

    ctx5 = F.Context(box, CHEM_UNITS, 5)
    g_mie_exp = Dict{String,Any}()
    ACF.evaluate_parameter_gradients!(g_mie_exp, f_mie_exp, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.MiePairFactor(; pairs = pairs_exp, sigma_nm = v, epsilon_kj_mol = 1.2, n = 11.0, m = 5.5, exclusions = excl_exp, scales = scales_exp, switch_nm = rs_mie, cutoff_nm = rc_mie),
                            g_mie_exp["sigma_nm"], 0.35, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.MiePairFactor(; pairs = pairs_exp, sigma_nm = 0.35, epsilon_kj_mol = v, n = 11.0, m = 5.5, exclusions = excl_exp, scales = scales_exp, switch_nm = rs_mie, cutoff_nm = rc_mie),
                            g_mie_exp["epsilon_kj_mol"], 1.2, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.MiePairFactor(; pairs = pairs_exp, sigma_nm = 0.35, epsilon_kj_mol = 1.2, n = v, m = 5.5, exclusions = excl_exp, scales = scales_exp, switch_nm = rs_mie, cutoff_nm = rc_mie),
                            g_mie_exp["n"], 11.0, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.MiePairFactor(; pairs = pairs_exp, sigma_nm = 0.35, epsilon_kj_mol = 1.2, n = 11.0, m = v, exclusions = excl_exp, scales = scales_exp, switch_nm = rs_mie, cutoff_nm = rc_mie),
                            g_mie_exp["m"], 5.5, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.MiePairFactor(; pairs = pairs_exp, sigma_nm = 0.35, epsilon_kj_mol = 1.2, n = 11.0, m = 5.5, exclusions = excl_exp, scales = scales_exp, switch_nm = v, cutoff_nm = rc_mie),
                            g_mie_exp["switch_nm"], rs_mie, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.MiePairFactor(; pairs = pairs_exp, sigma_nm = 0.35, epsilon_kj_mol = 1.2, n = 11.0, m = 5.5, exclusions = excl_exp, scales = scales_exp, switch_nm = rs_mie, cutoff_nm = v),
                            g_mie_exp["cutoff_nm"], rc_mie, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.MiePairFactor(; pairs = pairs_exp, sigma_nm = 0.35, epsilon_kj_mol = 1.2, n = 11.0, m = 5.5, exclusions = excl_exp, scales = Dict((2, 3) => v), switch_nm = rs_mie, cutoff_nm = rc_mie),
                            g_mie_exp["scale.2.3"], 0.5, q_pair, ctx5)

    # 2b. MiePairFactor (streamed TileGraphCache with Waldman-Hagler, exclusions, scales, quintic C2 switch)
    sig_site = [0.31, 0.36, 0.29, 0.34, 0.33]
    eps_site = [0.75, 1.35, 0.90, 1.15, 0.65]
    tcache = IG.TileGraphCache(q_pair, box, rc_mie, 0.15)
    f_mie_tc = ACF.MiePairFactor(; pairs = nothing, sigma_nm = sig_site, epsilon_kj_mol = eps_site,
                                 n = 10.0, m = 6.0, exclusions = [(1, 2)], scales = Dict((2, 3) => 0.4),
                                 switch_nm = rs_mie, cutoff_nm = rc_mie,
                                 mixing = :waldman_hagler, skin_nm = 0.15, tile_cache = tcache)
    # Parity check against explicit all-pairs without tile cache (passing large box or pairs)
    all_pairs = [(i, j) for i in 1:4 for j in (i+1):5]
    f_mie_ref = ACF.MiePairFactor(; pairs = all_pairs,
                                  sigma_nm = [ACF.waldman_hagler(sig_site[i], eps_site[i], sig_site[j], eps_site[j])[1] for (i, j) in all_pairs],
                                  epsilon_kj_mol = [ACF.waldman_hagler(sig_site[i], eps_site[i], sig_site[j], eps_site[j])[2] for (i, j) in all_pairs],
                                  n = 10.0, m = 6.0, exclusions = [(1, 2)], scales = Dict((2, 3) => 0.4),
                                  switch_nm = rs_mie, cutoff_nm = rc_mie)
    F_tc = zeros(3, 5); F_ref = zeros(3, 5)
    U_tc = F.evaluate!(F_tc, f_mie_tc, q_pair, ctx5)
    U_ref = F.evaluate!(F_ref, f_mie_ref, q_pair, ctx5)
    @test U_tc ≈ U_ref atol=1e-13 rtol=1e-13
    @test F_tc ≈ F_ref atol=1e-13 rtol=1e-13

    _check_forces_and_box_fd4(f_mie_tc, q_pair, box, CHEM_UNITS)
    g_mie_tc = Dict{String,Any}()
    ACF.evaluate_parameter_gradients!(g_mie_tc, f_mie_tc, q_pair, ctx5)
    _check_array_param_fd4(sv -> ACF.MiePairFactor(; pairs = nothing, sigma_nm = sv, epsilon_kj_mol = eps_site, n = 10.0, m = 6.0, exclusions = [(1, 2)], scales = Dict((2, 3) => 0.4), switch_nm = rs_mie, cutoff_nm = rc_mie, mixing = :waldman_hagler, skin_nm = 0.15, tile_cache = tcache),
                           g_mie_tc["sigma_nm"], sig_site, q_pair, ctx5)
    _check_array_param_fd4(ev -> ACF.MiePairFactor(; pairs = nothing, sigma_nm = sig_site, epsilon_kj_mol = ev, n = 10.0, m = 6.0, exclusions = [(1, 2)], scales = Dict((2, 3) => 0.4), switch_nm = rs_mie, cutoff_nm = rc_mie, mixing = :waldman_hagler, skin_nm = 0.15, tile_cache = tcache),
                           g_mie_tc["epsilon_kj_mol"], eps_site, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.MiePairFactor(; pairs = nothing, sigma_nm = sig_site, epsilon_kj_mol = eps_site, n = v, m = 6.0, exclusions = [(1, 2)], scales = Dict((2, 3) => 0.4), switch_nm = rs_mie, cutoff_nm = rc_mie, mixing = :waldman_hagler, skin_nm = 0.15, tile_cache = tcache),
                            g_mie_tc["n"], 10.0, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.MiePairFactor(; pairs = nothing, sigma_nm = sig_site, epsilon_kj_mol = eps_site, n = 10.0, m = v, exclusions = [(1, 2)], scales = Dict((2, 3) => 0.4), switch_nm = rs_mie, cutoff_nm = rc_mie, mixing = :waldman_hagler, skin_nm = 0.15, tile_cache = tcache),
                            g_mie_tc["m"], 6.0, q_pair, ctx5)

    # 2c. Buffered147Factor
    f_b147 = ACF.Buffered147Factor(; pairs = [(1, 2), (2, 3), (3, 4)], rmin_nm = 0.38,
                                   epsilon_kj_mol = 0.95, delta = 0.07, gamma = 0.12,
                                   switch_nm = 0.65, cutoff_nm = 0.95)
    _check_forces_and_box_fd4(f_b147, q_pair, box, CHEM_UNITS)
    g_b147 = Dict{String,Any}()
    ACF.evaluate_parameter_gradients!(g_b147, f_b147, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.Buffered147Factor(; pairs = [(1, 2), (2, 3), (3, 4)], rmin_nm = v, epsilon_kj_mol = 0.95, delta = 0.07, gamma = 0.12, switch_nm = 0.65, cutoff_nm = 0.95),
                            g_b147["rmin_nm"], 0.38, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.Buffered147Factor(; pairs = [(1, 2), (2, 3), (3, 4)], rmin_nm = 0.38, epsilon_kj_mol = v, delta = 0.07, gamma = 0.12, switch_nm = 0.65, cutoff_nm = 0.95),
                            g_b147["epsilon_kj_mol"], 0.95, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.Buffered147Factor(; pairs = [(1, 2), (2, 3), (3, 4)], rmin_nm = 0.38, epsilon_kj_mol = 0.95, delta = v, gamma = 0.12, switch_nm = 0.65, cutoff_nm = 0.95),
                            g_b147["delta"], 0.07, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.Buffered147Factor(; pairs = [(1, 2), (2, 3), (3, 4)], rmin_nm = 0.38, epsilon_kj_mol = 0.95, delta = 0.07, gamma = v, switch_nm = 0.65, cutoff_nm = 0.95),
                            g_b147["gamma"], 0.12, q_pair, ctx5)

    # 2d. LJ1264Factor
    f_1264 = ACF.LJ1264Factor(; pairs = [(1, 2), (2, 3), (3, 4)], sigma_nm = 0.33,
                              epsilon_kj_mol = 0.85, c4_kj_nm4_mol = 0.025,
                              switch_nm = 0.65, cutoff_nm = 0.95)
    _check_forces_and_box_fd4(f_1264, q_pair, box, CHEM_UNITS)
    g_1264 = Dict{String,Any}()
    ACF.evaluate_parameter_gradients!(g_1264, f_1264, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.LJ1264Factor(; pairs = [(1, 2), (2, 3), (3, 4)], sigma_nm = v, epsilon_kj_mol = 0.85, c4_kj_nm4_mol = 0.025, switch_nm = 0.65, cutoff_nm = 0.95),
                            g_1264["sigma_nm"], 0.33, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.LJ1264Factor(; pairs = [(1, 2), (2, 3), (3, 4)], sigma_nm = 0.33, epsilon_kj_mol = v, c4_kj_nm4_mol = 0.025, switch_nm = 0.65, cutoff_nm = 0.95),
                            g_1264["epsilon_kj_mol"], 0.85, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.LJ1264Factor(; pairs = [(1, 2), (2, 3), (3, 4)], sigma_nm = 0.33, epsilon_kj_mol = 0.85, c4_kj_nm4_mol = v, switch_nm = 0.65, cutoff_nm = 0.95),
                            g_1264["c4_kj_nm4_mol"], 0.025, q_pair, ctx5)

    # 2e. SlabDipoleCorrectionFactor
    chg_slab = [0.55, -0.35, 0.25, -0.45, 0.0]
    f_slab = ACF.SlabDipoleCorrectionFactor(chg_slab; coulomb_constant = ACF.COULOMB_KJ_NM_MOL_E2)
    _check_forces_and_box_fd4(f_slab, q_pair, box, CHEM_UNITS)
    g_slab = Dict{String,Any}()
    ACF.evaluate_parameter_gradients!(g_slab, f_slab, q_pair, ctx5)
    _check_scalar_param_fd4(v -> ACF.SlabDipoleCorrectionFactor(chg_slab; coulomb_constant = v),
                            g_slab["coulomb_constant"], ACF.COULOMB_KJ_NM_MOL_E2, q_pair, ctx5)
    # Neutral subspace FD4 for charges: ∂U/∂q_i - ∂U/∂q_1 via q -> q + δ (e_i - e_1)
    F_tmp = zeros(3, 5)
    for i in 2:5
        fd_diff = _fd4_stencil(0.0, 1e-5) do delta
            cp = copy(chg_slab)
            cp[i] += delta
            cp[1] -= delta
            return F.evaluate!(F_tmp, ACF.SlabDipoleCorrectionFactor(cp; coulomb_constant = ACF.COULOMB_KJ_NM_MOL_E2), q_pair, ctx5)
        end
        @test abs((g_slab["charges"][i] - g_slab["charges"][1]) - fd_diff) < 1e-8
    end
end

@testset "3. Bonded, Class-II cross terms, and VirtualSiteFactor FD4" begin
    box = _skew_triclinic_box(3.2)
    # 5 non-coplanar, non-collinear atoms
    q = [0.25 0.42 0.61 0.78 0.96;
         0.18 0.30 0.21 0.39 0.27;
         0.14 0.22 0.35 0.41 0.56]
    ctx = F.Context(box, CHEM_UNITS, 5)

    # 3a. FENEBondFactor
    k_fene = [900.0, 1100.0]
    rmax_fene = [0.35, 0.40]
    f_fene = ACF.FENEBondFactor([(1, 2), (2, 3)], k_fene, rmax_fene)
    _check_forces_and_box_fd4(f_fene, q, box, CHEM_UNITS)
    g_fene = Dict{String,Any}()
    ACF.evaluate_parameter_gradients!(g_fene, f_fene, q, ctx)
    _check_array_param_fd4(kv -> ACF.FENEBondFactor([(1, 2), (2, 3)], kv, rmax_fene),
                           g_fene["k"], k_fene, q, ctx)
    _check_array_param_fd4(rv -> ACF.FENEBondFactor([(1, 2), (2, 3)], k_fene, rv),
                           g_fene["r_max"], rmax_fene, q, ctx)

    # 3b. RyckaertBellemansFactor
    C_rb = [2.4 -1.1; -1.5 0.9; 0.7 1.3; 1.8 -0.6; -0.4 0.5; 0.3 -0.2]
    f_rb = ACF.RyckaertBellemansFactor([(1, 2, 3, 4), (2, 3, 4, 5)], C_rb)
    _check_forces_and_box_fd4(f_rb, q, box, CHEM_UNITS)
    g_rb = Dict{String,Any}()
    ACF.evaluate_parameter_gradients!(g_rb, f_rb, q, ctx)
    _check_array_param_fd4(Cm -> ACF.RyckaertBellemansFactor([(1, 2, 3, 4), (2, 3, 4, 5)], Cm),
                           g_rb["C"], C_rb, q, ctx)

    # 3c. BondBondFactor
    k_bb = [140.0, 180.0]; r1_bb = [0.18, 0.20]; r2_bb = [0.19, 0.22]
    f_bb = ACF.BondBondFactor([(1, 2), (2, 3)], [(2, 3), (3, 4)], k_bb, r1_bb, r2_bb)
    _check_forces_and_box_fd4(f_bb, q, box, CHEM_UNITS)
    g_bb = Dict{String,Any}()
    ACF.evaluate_parameter_gradients!(g_bb, f_bb, q, ctx)
    _check_array_param_fd4(kv -> ACF.BondBondFactor([(1, 2), (2, 3)], [(2, 3), (3, 4)], kv, r1_bb, r2_bb),
                           g_bb["k"], k_bb, q, ctx)
    _check_array_param_fd4(rv -> ACF.BondBondFactor([(1, 2), (2, 3)], [(2, 3), (3, 4)], k_bb, rv, r2_bb),
                           g_bb["r1_0"], r1_bb, q, ctx)
    _check_array_param_fd4(rv -> ACF.BondBondFactor([(1, 2), (2, 3)], [(2, 3), (3, 4)], k_bb, r1_bb, rv),
                           g_bb["r2_0"], r2_bb, q, ctx)

    # 3d. BondAngleFactor
    k_ba = [120.0]; r0_ba = [0.18]; th0_ba = [1.85]
    f_ba = ACF.BondAngleFactor([(1, 2)], [(1, 2, 3)], k_ba, r0_ba, th0_ba)
    _check_forces_and_box_fd4(f_ba, q, box, CHEM_UNITS)
    g_ba = Dict{String,Any}()
    ACF.evaluate_parameter_gradients!(g_ba, f_ba, q, ctx)
    _check_array_param_fd4(kv -> ACF.BondAngleFactor([(1, 2)], [(1, 2, 3)], kv, r0_ba, th0_ba),
                           g_ba["k"], k_ba, q, ctx)
    _check_array_param_fd4(rv -> ACF.BondAngleFactor([(1, 2)], [(1, 2, 3)], k_ba, rv, th0_ba),
                           g_ba["r0"], r0_ba, q, ctx)
    _check_array_param_fd4(tv -> ACF.BondAngleFactor([(1, 2)], [(1, 2, 3)], k_ba, r0_ba, tv),
                           g_ba["theta0"], th0_ba, q, ctx)

    # 3e. AngleAngleFactor
    k_aa = [95.0]; t1_aa = [1.85]; t2_aa = [1.95]
    f_aa = ACF.AngleAngleFactor([(1, 2, 3)], [(2, 3, 4)], k_aa, t1_aa, t2_aa)
    _check_forces_and_box_fd4(f_aa, q, box, CHEM_UNITS)
    g_aa = Dict{String,Any}()
    ACF.evaluate_parameter_gradients!(g_aa, f_aa, q, ctx)
    _check_array_param_fd4(kv -> ACF.AngleAngleFactor([(1, 2, 3)], [(2, 3, 4)], kv, t1_aa, t2_aa),
                           g_aa["k"], k_aa, q, ctx)
    _check_array_param_fd4(tv -> ACF.AngleAngleFactor([(1, 2, 3)], [(2, 3, 4)], k_aa, tv, t2_aa),
                           g_aa["theta1_0"], t1_aa, q, ctx)
    _check_array_param_fd4(tv -> ACF.AngleAngleFactor([(1, 2, 3)], [(2, 3, 4)], k_aa, t1_aa, tv),
                           g_aa["theta2_0"], t2_aa, q, ctx)

    # 3f. BondTorsionFactor
    A_bt = reshape([1.5, -0.8, 0.45], 3, 1); r0_bt = [0.18]
    f_bt = ACF.BondTorsionFactor([(1, 2)], [(1, 2, 3, 4)], A_bt, r0_bt)
    _check_forces_and_box_fd4(f_bt, q, box, CHEM_UNITS)
    g_bt = Dict{String,Any}()
    ACF.evaluate_parameter_gradients!(g_bt, f_bt, q, ctx)
    _check_array_param_fd4(Am -> ACF.BondTorsionFactor([(1, 2)], [(1, 2, 3, 4)], Am, r0_bt),
                           g_bt["A"], A_bt, q, ctx)
    _check_array_param_fd4(rv -> ACF.BondTorsionFactor([(1, 2)], [(1, 2, 3, 4)], A_bt, rv),
                           g_bt["r0"], r0_bt, q, ctx)

    # 3g. AngleTorsionFactor
    D_at = reshape([1.2, -0.7, 0.55], 3, 1); th0_at = [1.88]
    f_at = ACF.AngleTorsionFactor([(1, 2, 3)], [(1, 2, 3, 4)], D_at, th0_at)
    _check_forces_and_box_fd4(f_at, q, box, CHEM_UNITS)
    g_at = Dict{String,Any}()
    ACF.evaluate_parameter_gradients!(g_at, f_at, q, ctx)
    _check_array_param_fd4(Dm -> ACF.AngleTorsionFactor([(1, 2, 3)], [(1, 2, 3, 4)], Dm, th0_at),
                           g_at["D"], D_at, q, ctx)
    _check_array_param_fd4(tv -> ACF.AngleTorsionFactor([(1, 2, 3)], [(1, 2, 3, 4)], D_at, tv),
                           g_at["theta0"], th0_at, q, ctx)

    # 3h. VirtualSiteFactor (out-of-plane site with nonzero w12, w13, w_cross)
    q_real = q[:, 1:4]
    ctx4 = F.Context(box, CHEM_UNITS, 4)
    w12_0 = 0.25; w13_0 = 0.30; wc_0 = 0.55
    site = ACF.OutOfPlaneVirtualSite(5, 1, 2, 3, w12_0, w13_0, wc_0)
    inner = ACF.MiePairFactor(; pairs = [(4, 5)], sigma_nm = 0.32, epsilon_kj_mol = 1.1, n = 10.0, m = 6.0)
    f_vs = ACF.VirtualSiteFactor(inner, [site])
    _check_forces_and_box_fd4(f_vs, q_real, box, CHEM_UNITS)
    g_vs = Dict{String,Any}()
    ACF.evaluate_parameter_gradients!(g_vs, f_vs, q_real, ctx4)
    _check_scalar_param_fd4(v -> ACF.VirtualSiteFactor(ACF.MiePairFactor(; pairs = [(4, 5)], sigma_nm = v, epsilon_kj_mol = 1.1, n = 10.0, m = 6.0), [site]),
                            g_vs["factor.sigma_nm"], 0.32, q_real, ctx4)
    _check_scalar_param_fd4(v -> ACF.VirtualSiteFactor(ACF.MiePairFactor(; pairs = [(4, 5)], sigma_nm = 0.32, epsilon_kj_mol = v, n = 10.0, m = 6.0), [site]),
                            g_vs["factor.epsilon_kj_mol"], 1.1, q_real, ctx4)
    _check_scalar_param_fd4(v -> ACF.VirtualSiteFactor(inner, [ACF.OutOfPlaneVirtualSite(5, 1, 2, 3, v, w13_0, wc_0)]),
                            g_vs["sites.1.w12"], w12_0, q_real, ctx4)
    _check_scalar_param_fd4(v -> ACF.VirtualSiteFactor(inner, [ACF.OutOfPlaneVirtualSite(5, 1, 2, 3, w12_0, v, wc_0)]),
                            g_vs["sites.1.w13"], w13_0, q_real, ctx4)
    _check_scalar_param_fd4(v -> ACF.VirtualSiteFactor(inner, [ACF.OutOfPlaneVirtualSite(5, 1, 2, 3, w12_0, w13_0, v)]),
                            g_vs["sites.1.w_cross"], wc_0, q_real, ctx4)
end

@testset "4. ParameterModel + fit_parameters recovers shared k = 47.0" begin
    model = IG.ParameterModel(
        Dict(
            :b1 => (; k, r0) -> F.HarmonicBond(1, 2, k, r0),
            :b2 => (; k, r0) -> F.HarmonicBond(2, 3, k, r0),
        ),
        Dict(:k => ["b1.k", "b2.k"]);
        fixed = Dict(
            :b1 => Dict(:r0 => 0.15),
            :b2 => Dict(:r0 => 0.18),
        )
    )
    k_true = 47.0
    g_true = IG.build_graph(model; k = k_true)
    ctx = F.Context(T.NoBox(), CHEM_UNITS, 3)

    rng = MersenneTwister(123)
    samples = map(1:6) do _
        q = [0.0 0.16+0.03*randn(rng) 0.35+0.03*randn(rng);
             0.0 0.02*randn(rng)      0.02*randn(rng);
             0.0 0.02*randn(rng)      0.02*randn(rng)]
        res = IG.evaluate_graph(g_true, q, ctx; with_box = false)
        (q = q, ctx = ctx, energy = res.energy, forces = res.forces)
    end

    fit = IG.fit_parameters(model, [:k], [12.5], samples;
                            energy_weight = 1.0, force_weight = 0.2,
                            tol = 1e-13, maxiter = 30)
    @test fit.converged
    @test abs(fit.params[1] - k_true) < 1e-10
end

@testset "5. simulate_graph NVE quadratic convergence (4 -> 2 -> 1 fs, order 2.0 ± 0.05)" begin
    # FENE + Mie dimer in CHEM_UNITS (nm, kJ/mol, amu, ps): 1 fs = 0.001 ps
    masses = [12.0, 14.0]
    box = T.OrthorhombicBox((3.0, 3.0, 3.0))
    ctx = F.Context(box, CHEM_UNITS, 2)
    graph = IG.InteractionGraph(
        :fene => ACF.FENEBondFactor(1, 2, 1200.0, 0.35),
        :mie  => ACF.MiePairFactor(; pairs = [(1, 2)], sigma_nm = 0.22, epsilon_kj_mol = 0.6, n = 12.0, m = 6.0),
    )
    q0 = [1.00 1.24;
          1.00 1.02;
          1.00 1.01]
    p0 = [ 2.5 -2.5;
          -1.2  1.2;
           0.8 -0.8]

    T_total = 0.20 # ps (50, 100, 200 steps at 4, 2, 1 fs)
    dts = [0.004, 0.002, 0.001]
    drifts = Float64[]
    for dt in dts
        nsteps = round(Int, T_total / dt)
        frames = IG.simulate_graph(graph, q0, p0, masses, dt, nsteps; ctx = ctx, stride = 1)
        E0 = frames[1].total_energy
        max_err = maximum(abs(fr.total_energy - E0) for fr in frames)
        push!(drifts, max_err)
    end
    order_4_2 = log2(drifts[1] / drifts[2])
    order_2_1 = log2(drifts[2] / drifts[3])
    @test abs(order_4_2 - 2.0) <= 0.05
    @test abs(order_2_1 - 2.0) <= 0.05
end

@testset "6. Sampling.hmc_step! over FENEBondFactor + MiePairFactor" begin
    masses = [12.0, 14.0, 16.0]
    ctx = F.Context(T.NoBox(), CHEM_UNITS, 3)
    fene = ACF.FENEBondFactor([(1, 2), (2, 3)], 800.0, 0.45)
    mie  = ACF.MiePairFactor(; pairs = [(1, 3)], sigma_nm = 0.28, epsilon_kj_mol = 0.5, n = 10.0, m = 6.0)
    sys = D.HarmonicSystem([fene, mie], masses, ctx)

    q = [0.00 0.16 0.34;
         0.00 0.04 0.01;
         0.00 0.01 0.05]
    p = zeros(3, 3)
    rng = MersenneTwister(2026)
    temp = 300.0
    S.maxwell_momenta!(p, sys, temp, rng)

    # Small dt step: exact H conservation and acceptance
    res = S.hmc_step!(q, p, sys, 0.0005, 10; T = temp, rng = rng)
    @test isfinite(res.U)
    @test isfinite(res.K)
    @test isfinite(res.H)
    @test isfinite(res.dH)
    @test res.H ≈ res.U + res.K atol=1e-12
    @test res.force_evals == 11
    @test res.accepted

    # Multi-step HMC run checks bit-for-bit restoration on rejection & finite energies
    n_acc = 0
    for _ in 1:12
        S.maxwell_momenta!(p, sys, temp, rng)
        q_before = copy(q)
        p_before = copy(p)
        r = S.hmc_step!(q, p, sys, 0.001, 5; T = temp, rng = rng)
        @test isfinite(r.U) && isfinite(r.K) && isfinite(r.H) && isfinite(r.dH)
        @test r.H ≈ D.total_energy(sys, q, p) atol=1e-12
        if r.accepted
            n_acc += 1
        else
            @test q == q_before
            @test p == p_before
        end
    end
    @test n_acc >= 1
end

end # @testset
