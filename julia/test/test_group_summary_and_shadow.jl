using Test
using FoundationCore
using LinearAlgebra
using Random

const T = FoundationCore.Types
const F = FoundationCore.Factors
const D = FoundationCore.Dynamics
const N = FoundationCore.Neighbors
const RS = FoundationCore.ResolvedSystem
const GS = FoundationCore.GroupSummary
const SM = FoundationCore.ShadowMonitor

const CHEM_UNITS = FoundationCore.Chemistry.CHEM_UNITS

function _skew_triclinic_box(L::Float64 = 12.0)
    H = [L       0.18*L  0.07*L;
         0.0     0.95*L  0.12*L;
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
                                   h_q::Float64 = 5e-5, h_box::Float64 = 1e-4,
                                   tol::Float64 = 1e-8)
    Nat = size(q, 2)
    ctx = F.Context(box, units, Nat)
    F_an = zeros(3, Nat)
    U0 = F.evaluate!(F_an, fac, q, ctx)
    @test isfinite(U0)
    @test all(isfinite, F_an)

    F_fd = zeros(3, Nat)
    F_tmp = zeros(3, Nat)
    qp = copy(q)
    for j in 1:Nat, d in 1:3
        q0 = q[d, j]
        dU = _fd4_stencil(q0, h_q) do val
            qp[d, j] = val
            u = F.evaluate!(F_tmp, fac, qp, ctx)
            qp[d, j] = q0
            return u
        end
        F_fd[d, j] = -dU
    end
    @test maximum(abs, F_an .- F_fd) < tol

    G_an = zeros(3, 3)
    GS.accumulate_box_derivative!(G_an, fac, q, ctx)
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
            ctx_pert = F.Context(b_pert, units, Nat)
            return F.evaluate!(F_tmp, fac, q_pert, ctx_pert)
        end
    end
    @test maximum(abs, G_an .- G_fd) < tol
end

function _direct_coulomb(q::Matrix{Float64}, charges::Vector{Float64},
                         box::T.AbstractBox, pre::Float64;
                         exclusions::Set{Tuple{Int,Int}} = Set{Tuple{Int,Int}}(),
                         scales::Dict{Tuple{Int,Int},Float64} = Dict{Tuple{Int,Int},Float64}())
    Nat = length(charges)
    U = 0.0
    Fd = zeros(3, Nat)
    for i in 1:(Nat - 1), j in (i + 1):Nat
        key = i < j ? (i, j) : (j, i)
        sij = if haskey(scales, key)
            scales[key]
        elseif key in exclusions
            0.0
        else
            1.0
        end
        sij == 0.0 && continue
        d = N.minimum_image(box, q, j, i)
        r2 = T.norm2(d)
        r = sqrt(r2)
        coef = pre * sij * charges[i] * charges[j]
        U += coef / r
        c = coef / (r2 * r)
        fx = c * d.x; fy = c * d.y; fz = c * d.z
        Fd[1, i] -= fx; Fd[2, i] -= fy; Fd[3, i] -= fz
        Fd[1, j] += fx; Fd[2, j] += fy; Fd[3, j] += fz
    end
    return U, Fd
end

@testset "GroupSummary & ShadowMonitor Suite" begin

@testset "1. WeightedBipartiteHarmonicFactor vs direct O(nm) double sum & triclinic FD4" begin
    rng = MersenneTwister(101)
    nA = 7; nB = 9; Nat = nA + nB
    idx_A = collect(1:nA)
    idx_B = collect((nA + 1):Nat)
    w_A = 0.3 .+ 1.4 .* rand(rng, nA)
    w_B = 0.4 .+ 1.2 .* rand(rng, nB)
    k = 3.75

    q = 2.5 .* randn(rng, 3, Nat)
    box = _skew_triclinic_box(10.0)
    ctx = F.Context(box, CHEM_UNITS, Nat)

    fac = GS.WeightedBipartiteHarmonicFactor(idx_A, idx_B, w_A, w_B, k)
    @test RS.box_derivative_support(fac) === nothing

    F_fac = zeros(3, Nat)
    U_fac = F.evaluate!(F_fac, fac, q, ctx)

    # Independent O(nm) double sum
    U_dir = 0.0
    F_dir = zeros(3, Nat)
    for (pa, i) in enumerate(idx_A), (pb, j) in enumerate(idx_B)
        dq = q[:, i] .- q[:, j]
        w_ij = w_A[pa] * w_B[pb]
        U_dir += 0.5 * k * w_ij * dot(dq, dq)
        fij = -k * w_ij .* dq
        F_dir[:, i] .+= fij
        F_dir[:, j] .-= fij
    end

    rel_u_err = abs(U_fac - U_dir) / abs(U_dir)
    max_f_err = maximum(abs, F_fac .- F_dir)
    total_force_zero = norm(vec(sum(F_fac, dims = 2)), Inf)
    @test rel_u_err < 1e-13
    @test max_f_err < 1e-12
    @test total_force_zero < 1e-12

    _check_forces_and_box_fd4(fac, q, box, CHEM_UNITS; h_q = 1e-3, h_box = 1e-3)
end

@testset "2. GroupSummaryFarFieldFactor (Morton-tiled): certificate, FD4, triclinic, exclusions & 1-4 scales" begin
    rng = MersenneTwister(202)
    # Build 4 well-separated spatial clusters of 4 atoms each (16 atoms, group_size=4)
    # Inside a large triclinic box so far-field tiles stay well within single-image Voronoi region
    box = _skew_triclinic_box(18.0)
    centers = [
        [2.0, 2.0, 2.0],
        [6.5, 2.2, 2.1],
        [2.1, 6.8, 2.3],
        [6.7, 6.6, 6.4],
    ]
    offsets = [0.00 0.35 0.00 0.35;
               0.00 0.00 0.35 0.35;
               0.00 0.25 0.25 0.00]
    Nat = 16
    q = Matrix{Float64}(undef, 3, Nat)
    charges = Vector{Float64}(undef, Nat)
    idx = 0
    for c in centers
        for m in 1:4
            idx += 1
            q[:, idx] = c .+ offsets[:, m] .+ 0.04 .* randn(rng, 3)
            charges[idx] = (m % 2 == 0 ? 1.0 : -1.0) * (0.35 + 0.15 * m)
        end
    end
    charges .-= sum(charges) / Nat # neutral

    # Exclusions & 1-4 scales spanning both near-field (same cluster) and far-field (different clusters)
    excl = Set{Tuple{Int,Int}}([(1, 2), (1, 13)])
    scl  = Dict{Tuple{Int,Int},Float64}((3, 4) => 0.5, (2, 10) => 0.8333333333333334)

    gsff = GS.GroupSummaryFarFieldFactor(charges; group_size = 4, theta = 0.35,
                                         coulomb_scale = 1.0,
                                         exclusions = excl, scales = scl)
    @test RS.box_derivative_support(gsff) === nothing
    ctx = F.Context(box, CHEM_UNITS, Nat)

    F_gs = zeros(3, Nat)
    U_gs, err_bound, n_near, n_far = GS.evaluate_with_certificate!(F_gs, gsff, q, ctx)
    @test n_near > 0
    @test n_far > 0

    F_ev = zeros(3, Nat)
    @test F.evaluate!(F_ev, gsff, q, ctx) == U_gs
    @test F_ev == F_gs

    pre = ctx.units.coulomb_prefactor
    U_dir, F_dir = _direct_coulomb(q, charges, box, pre; exclusions = excl, scales = scl)
    @test abs(U_gs - U_dir) <= err_bound
    @test norm(F_gs .- F_dir) / norm(F_dir) < 0.05

    # Compare vs unexcluded/unscaled to verify exclusions & 1-4 scales take effect cleanly
    gsff_plain = GS.GroupSummaryFarFieldFactor(charges; group_size = 4, theta = 0.35)
    U_plain, _, _, _ = GS.evaluate_with_certificate!(zeros(3, Nat), gsff_plain, q, ctx)
    U_dir_plain, _ = _direct_coulomb(q, charges, box, pre)
    @test abs((U_gs - U_plain) - (U_dir - U_dir_plain)) < 1e-11

    # ChemicalTopology constructor equivalence
    topo = T.ChemicalTopology(;
        exclusions = excl,
        scales = Dict(k => (1.0, v) for (k, v) in scl)
    )
    gsff_topo = GS.GroupSummaryFarFieldFactor(charges; group_size = 4, theta = 0.35, topology = topo)
    F_topo = zeros(3, Nat)
    U_topo, eb_topo, _, _ = GS.evaluate_with_certificate!(F_topo, gsff_topo, q, ctx)
    @test U_topo == U_gs
    @test eb_topo == err_bound
    @test F_topo == F_gs

    # FD4 on forces (< 1e-8) and all 9 entries of triclinic G (< 1e-8)
    _check_forces_and_box_fd4(gsff, q, box, CHEM_UNITS)
end

@testset "3. ShadowHamiltonianMonitor: O(dt^2)/O(dt^4) scaling, force bug, huge dt" begin
    # 1D harmonic oscillator represented as a 2-atom HarmonicBond(r0=0) along x
    k = 18.0
    m = [1.0, 1.0]
    ctx = F.Context(T.NoBox(), T.REDUCED, 2)
    sys = D.HarmonicSystem([F.HarmonicBond(1, 2, k, 0.0)], m, ctx)
    q0 = [-0.45 0.45;
           0.0  0.0;
           0.0  0.0]
    p0 = [ 0.65 -0.65;
           0.0   0.0;
           0.0   0.0]

    T_total = 3.2
    dts = [0.08, 0.04, 0.02]
    raw_drifts = Float64[]
    h4_drifts  = Float64[]

    for dt in dts
        nsteps = round(Int, T_total / dt)
        st = D.State(copy(q0), copy(p0))
        mon = SM.ShadowHamiltonianMonitor(; hvp_interval = 1, hvp_eps = 1e-5, integrator = :velocity_verlet)
        Fbuf = zeros(3, 2)
        U0 = D.forces!(sys, st.q, Fbuf)
        copyto!(st.F, Fbuf)
        SM.observe!(mon, 0, 0.0, st, sys, U0, dt)
        for step in 1:nsteps
            D.velocity_verlet_step!(st, sys, dt)
            U = D.potential_energy(sys, st.q)
            SM.observe!(mon, step, step * dt, st, sys, U, dt)
        end
        rep = SM.shadow_report(mon)
        @test rep.health === :symplectic_valid
        @test rep.max_work_defect < 1e-13
        push!(raw_drifts, rep.max_raw_drift)
        push!(h4_drifts, rep.max_shadow_h4_drift)
    end

    raw_order_1 = log2(raw_drifts[1] / raw_drifts[2])
    raw_order_2 = log2(raw_drifts[2] / raw_drifts[3])
    h4_order_1  = log2(h4_drifts[1] / h4_drifts[2])
    h4_order_2  = log2(h4_drifts[2] / h4_drifts[3])

    @test abs(raw_order_1 - 2.0) <= 0.05
    @test abs(raw_order_2 - 2.0) <= 0.05
    @test abs(h4_order_1 - 4.0) <= 0.1
    @test abs(h4_order_2 - 4.0) <= 0.1

    # Injected 1% force bug triggers :force_inconsistency_detected
    dt_bug = 0.02
    st_bug = D.State(copy(q0), copy(p0))
    mon_bug = SM.ShadowHamiltonianMonitor(; hvp_interval = 1, hvp_eps = 1e-5)
    F_true = zeros(3, 2)
    U_init = D.forces!(sys, st_bug.q, F_true)
    eval_bug_fn(qp) = 1.01 .* F.total_energy_forces(sys.factors, qp, sys.ctx; F = zeros(3, 2))[2]
    SM.observe!(mon_bug, 0, 0.0, st_bug.q, st_bug.p, 1.01 .* F_true, U_init, m, dt_bug, eval_bug_fn)
    for step in 1:10
        D.velocity_verlet_step!(st_bug, sys, dt_bug)
        U = D.potential_energy(sys, st_bug.q)
        SM.observe!(mon_bug, step, step * dt_bug, st_bug.q, st_bug.p, 1.01 .* st_bug.F, U, m, dt_bug, eval_bug_fn)
    end
    @test mon_bug.health === :force_inconsistency_detected
    @test mon_bug.max_work_defect > 1e-6

    # Huge dt triggers :step_too_large (quadratic potential has ~0 work defect, but H4/H ratio > shadow_ratio_tol)
    # Frequency omega = sqrt(2*k/m[1]) = 6.0; dt = 0.25 => dt*omega = 1.5
    dt_huge = 0.25
    st_huge = D.State(copy(q0), copy(p0))
    mon_huge = SM.ShadowHamiltonianMonitor(; hvp_interval = 1, hvp_eps = 1e-5)
    Ftmp = zeros(3, 2)
    U_huge0 = D.forces!(sys, st_huge.q, Ftmp)
    copyto!(st_huge.F, Ftmp)
    SM.observe!(mon_huge, 0, 0.0, st_huge, sys, U_huge0, dt_huge)
    for step in 1:20
        D.velocity_verlet_step!(st_huge, sys, dt_huge)
        U = D.potential_energy(sys, st_huge.q)
        SM.observe!(mon_huge, step, step * dt_huge, st_huge, sys, U, dt_huge)
    end
    rep_huge = SM.shadow_report(mon_huge)
    @test rep_huge.max_work_defect <= 1e-12
    @test rep_huge.defect_to_raw_ratio > 0.1
    @test rep_huge.health === :step_too_large
end

end # @testset
