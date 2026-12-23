#!/usr/bin/env julia
# Local Apple M5 pure-Julia multi-interaction scaling benchmark.
# Usage: julia --project=julia -t auto julia/bench/foundation_scale_bench.jl

using Test
using FoundationCore
using LinearAlgebra
using Random
using Statistics
using Printf

const T = FoundationCore.Types
const FA = FoundationCore.Factors
const NB = FoundationCore.Neighbors
const IG = FoundationCore.InteractionGraph
const ACF = FoundationCore.AdvancedChemistryFactors
const GS = FoundationCore.GroupSummary
const SM = FoundationCore.ShadowMonitor
const MF = FoundationCore.MaterialsFactors

const R_KJ_MOL_K = 0.00831446261815324

# Adapter bridging ShadowMonitor.ShadowHamiltonianMonitor to InteractionGraph.simulate_graph
struct GraphShadowAdapter{F<:Function}
    mon::SM.ShadowHamiltonianMonitor
    observe!::F
end

function make_shadow_adapter(mon::SM.ShadowHamiltonianMonitor, N::Int)
    wtol = 1e-4 * N
    obs = (step, time_ps, q, p, F, U, masses, dt, graph, ctx) -> begin
        eval_fn = qp -> begin
            F_out = zeros(Float64, 3, N)
            IG.evaluate_graph!(F_out, graph, qp, ctx)
            F_out
        end
        SM.observe!(mon, step, time_ps, q, p, F, U, masses, dt, eval_fn;
                    work_tol = wtol, shadow_ratio_tol = 0.1)
    end
    return GraphShadowAdapter(mon, obs)
end

function min_wall_time(f; reps::Int = 5)
    f()
    best = Inf
    for _ in 1:reps
        t0 = time_ns()
        f()
        dt = (time_ns() - t0) / 1e9
        dt < best && (best = dt)
    end
    return best
end

# ---------------------------------------------------------------------------
# Benchmark A: MiePairFactor + FENEBondFactor + RyckaertBellemansFactor
#              + ShadowHamiltonianMonitor inside InteractionGraph
# ---------------------------------------------------------------------------
function build_polymer_system(N::Int; seed::Int = 101)
    @assert N % 10 == 0
    n_chains = N ÷ 10
    rng = MersenneTwister(seed)
    sigma = 0.35
    eps = 0.25
    b_len = 0.96 * sigma
    r_max = 1.5 * sigma
    rc = 0.85
    rs = 0.70
    skin = 0.15

    # Place chains on a cubic grid of chains with ample spacing to avoid overlaps
    m_side = ceil(Int, cbrt(n_chains))
    chain_pitch_x = 10 * b_len + 0.6
    chain_pitch_yz = 0.65
    Lx = max(2.5, ceil(Int, n_chains / (m_side * m_side)) * chain_pitch_x)
    Ly = max(2.5, m_side * chain_pitch_yz)
    Lz = max(2.5, m_side * chain_pitch_yz)
    box = T.OrthorhombicBox((Lx, Ly, Lz))

    q = Matrix{Float64}(undef, 3, N)
    bonds = Tuple{Int,Int}[]
    torsions = NTuple{4,Int}[]

    idx = 0
    for ix in 1:ceil(Int, n_chains / (m_side * m_side)), iy in 1:m_side, iz in 1:m_side
        idx >= n_chains && break
        base = idx * 10
        x0 = (ix - 0.5) * chain_pitch_x - 4.5 * b_len
        y0 = (iy - 0.5) * chain_pitch_yz
        z0 = (iz - 0.5) * chain_pitch_yz
        for k in 1:10
            # Zigzag trans conformation so dihedral angles are well-defined (non-collinear)
            q[1, base + k] = mod(x0 + (k - 1) * 0.295, Lx)
            q[2, base + k] = mod(y0 + (isodd(k) ? 0.08 : -0.08), Ly)
            q[3, base + k] = mod(z0 + 0.01 * sin(0.7 * k), Lz)
        end
        for k in 1:9
            push!(bonds, (base + k, base + k + 1))
        end
        for k in 1:7
            push!(torsions, (base + k, base + k + 1, base + k + 2, base + k + 3))
        end
        idx += 1
    end

    masses = fill(14.0, N)
    T_k = 120.0
    p = randn(rng, 3, N) .* sqrt.(masses' .* (R_KJ_MOL_K * T_k))
    p .-= mean(p; dims = 2)

    tcache = IG.TileGraphCache(q, box, rc, skin)
    mie = ACF.MiePairFactor(;
        sigma_nm = fill(sigma, N),
        epsilon_kj_mol = fill(eps, N),
        n = 12.0, m = 6.0,
        switch_nm = rs, cutoff_nm = rc,
        mixing = :lorentz_berthelot,
        skin_nm = skin, tile_cache = tcache
    )
    fene = ACF.FENEBondFactor(bonds, 30.0 * eps / sigma^2, r_max)
    C_rb = [0.5, 0.4, -0.3, -0.2, 0.5, -0.6]
    rb = ACF.RyckaertBellemansFactor(torsions, C_rb)

    graph = IG.InteractionGraph(:bonds => fene, :mie => mie, :rb => rb)
    units = T.Units("MD (nm, kJ/mol, amu, e, ps)", 1e-9, 1000.0 / 6.02214076e23,
                    1e-3 / 6.02214076e23, 1.602176634e-19, 138.93545764438198, R_KJ_MOL_K)
    ctx = FA.Context(box, units, N)
    return (; graph, q, p, masses, ctx, tcache)
end

function run_bench_A()
    println("=" ^ 78)
    println("Benchmark A: InteractionGraph (Mie + FENE + RyckaertBellemans + ShadowMonitor)")
    println("=" ^ 78)
    @printf("  %8s %12s %12s %14s %24s\n",
            "N", "ms/step", "ns/day@2fs", "max_work_def", "health")
    dt = 0.002 # 2 fs
    for (N, nsteps, reps) in ((1_000, 20, 3), (10_000, 10, 2), (50_000, 5, 1))
        sys = build_polymer_system(N; seed = 100 + N)
        # Warm-up run
        mon_w = SM.ShadowHamiltonianMonitor(; hvp_interval = max(2, nsteps))
        adp_w = make_shadow_adapter(mon_w, N)
        IG.simulate_graph(sys.graph, sys.q, sys.p, sys.masses, dt, 2;
                          ctx = sys.ctx, shadow_monitor = adp_w, stride = 2, cache = sys.tcache)

        best_dt = Inf
        last_rep = nothing
        for _ in 1:reps
            mon = SM.ShadowHamiltonianMonitor(; hvp_interval = nsteps)
            adp = make_shadow_adapter(mon, N)
            t0 = time_ns()
            IG.simulate_graph(sys.graph, sys.q, sys.p, sys.masses, dt, nsteps;
                              ctx = sys.ctx, shadow_monitor = adp, stride = nsteps, cache = sys.tcache)
            el = (time_ns() - t0) / 1e9
            el < best_dt && (best_dt = el)
            last_rep = SM.shadow_report(mon)
        end
        ms_per_step = (best_dt / nsteps) * 1e3
        ns_per_day = (0.002 * 1e-3) * (86400.0 / (best_dt / nsteps))
        @printf("  %8d %12.3f %12.3f %14.3e %24s\n",
                N, ms_per_step, ns_per_day, last_rep.max_work_defect, String(last_rep.health))
        @test last_rep.health === :symplectic_valid
        @test last_rep.max_work_defect < 1e-4 * N
    end
    println()
end

# ---------------------------------------------------------------------------
# Benchmark B: WeightedBipartiteHarmonicFactor O(n+m) vs Direct O(nm)
# ---------------------------------------------------------------------------
function run_bench_B()
    println("=" ^ 78)
    println("Benchmark B: WeightedBipartiteHarmonicFactor O(n+m) vs Direct O(n*m)")
    println("=" ^ 78)
    rng = MersenneTwister(202)
    n = 500; m = 500; N = n + m
    A = collect(1:n)
    B = collect((n + 1):N)
    wA = 0.5 .+ rand(rng, n)
    wB = 0.5 .+ rand(rng, m)
    k = 1.75
    q = randn(rng, 3, N)
    ctx = FA.Context(T.REDUCED, N)
    fac = GS.WeightedBipartiteHarmonicFactor(A, B, wA, wB, k)
    F_sum = zeros(Float64, 3, N)
    F_dir = zeros(Float64, 3, N)

    function eval_direct!(F, q_pos)
        fill!(F, 0.0)
        U = 0.0
        @inbounds for pa in 1:n
            ia = A[pa]; wa = wA[pa]
            qa1 = q_pos[1, ia]; qa2 = q_pos[2, ia]; qa3 = q_pos[3, ia]
            for pb in 1:m
                jb = B[pb]; wb = wB[pb]
                dx = qa1 - q_pos[1, jb]
                dy = qa2 - q_pos[2, jb]
                dz = qa3 - q_pos[3, jb]
                kw = k * wa * wb
                U += 0.5 * kw * (dx * dx + dy * dy + dz * dz)
                gx = kw * dx; gy = kw * dy; gz = kw * dz
                F[1, ia] -= gx; F[2, ia] -= gy; F[3, ia] -= gz
                F[1, jb] += gx; F[2, jb] += gy; F[3, jb] += gz
            end
        end
        return U
    end

    function eval_summary!(F, q_pos)
        fill!(F, 0.0)
        return FA.evaluate!(F, fac, q_pos, ctx)
    end

    t_dir = min_wall_time(() -> eval_direct!(F_dir, q); reps = 7)
    t_sum = min_wall_time(() -> eval_summary!(F_sum, q); reps = 15)
    U_dir = eval_direct!(F_dir, q)
    U_sum = eval_summary!(F_sum, q)
    speedup = t_dir / t_sum
    dU = abs(U_dir - U_sum)
    dF = maximum(abs, F_dir .- F_sum)
    @printf("  n=m=%d: direct = %.4f ms, O(n+m) = %.4f ms, speedup = %.1fx, |ΔU| = %.2e, max|ΔF| = %.2e\n\n",
            n, t_dir * 1e3, t_sum * 1e3, speedup, dU, dF)
    @test dU / max(1.0, abs(U_dir)) < 1e-12
    @test dF < 1e-9 * max(1.0, maximum(abs, F_dir))
    @test speedup > 50.0
end

# ---------------------------------------------------------------------------
# Benchmark C: GroupSummaryFarFieldFactor vs Direct Pairwise O(N^2)
# ---------------------------------------------------------------------------
function run_bench_C()
    println("=" ^ 78)
    println("Benchmark C: GroupSummaryFarFieldFactor vs Direct Pairwise O(N^2)")
    println("=" ^ 78)
    @printf("  %8s %12s %12s %10s %14s %14s\n",
            "N", "direct(ms)", "summary(ms)", "speedup", "|U-U_dir|", "error_bound")
    rng = MersenneTwister(303)
    units = T.Units("MD", 1e-9, 1000.0 / 6.02214076e23, 1e-3 / 6.02214076e23,
                    1.602176634e-19, 138.93545764438198, R_KJ_MOL_K)

    function eval_direct_coulomb!(F, q, charges, box, pre)
        fill!(F, 0.0)
        N = size(q, 2)
        U = 0.0
        @inbounds for i in 1:(N - 1)
            qi = charges[i]
            for j in (i + 1):N
                d = NB.minimum_image(box, q, j, i)
                r2 = T.norm2(d)
                r = sqrt(r2)
                cp = pre * qi * charges[j]
                U += cp / r
                c = cp / (r2 * r)
                fx = c * d.x; fy = c * d.y; fz = c * d.z
                F[1, i] -= fx; F[2, i] -= fy; F[3, i] -= fz
                F[1, j] += fx; F[2, j] += fy; F[3, j] += fz
            end
        end
        return U
    end

    gs = 32
    th = 0.35
    for (N, reps) in ((1_024, 5), (4_096, 3))
        n_clust = N ÷ gs
        m = ceil(Int, cbrt(n_clust))
        q = Matrix{Float64}(undef, 3, N)
        idx = 0
        for ix in 1:m, iy in 1:m, iz in 1:m
            idx >= n_clust && break
            cx = (ix - 0.5) * 3.0
            cy = (iy - 0.5) * 3.0
            cz = (iz - 0.5) * 3.0
            for a in 1:gs
                col = idx * gs + a
                q[1, col] = cx + 0.25 * (rand(rng) - 0.5)
                q[2, col] = cy + 0.25 * (rand(rng) - 0.5)
                q[3, col] = cz + 0.25 * (rand(rng) - 0.5)
            end
            idx += 1
        end
        box = T.NoBox()
        charges = randn(rng, N) .* 0.3
        charges .-= mean(charges)
        ctx = FA.Context(box, units, N)
        gs_fac = GS.GroupSummaryFarFieldFactor(charges; group_size = gs, theta = th)
        F_gs = zeros(Float64, 3, N)
        F_dir = zeros(Float64, 3, N)

        t_dir = min_wall_time(() -> eval_direct_coulomb!(F_dir, q, charges, box, units.coulomb_prefactor); reps = reps)
        t_gs = min_wall_time(() -> begin
            fill!(F_gs, 0.0)
            GS.evaluate_with_certificate!(F_gs, gs_fac, q, ctx)
        end; reps = reps)

        U_dir = eval_direct_coulomb!(F_dir, q, charges, box, units.coulomb_prefactor)
        fill!(F_gs, 0.0)
        U_gs, err_bnd, _, n_far = GS.evaluate_with_certificate!(F_gs, gs_fac, q, ctx)
        diff_U = abs(U_gs - U_dir)
        speedup = t_dir / t_gs
        @printf("  %8d %12.3f %12.3f %9.2fx %14.4e %14.4e\n",
                N, t_dir * 1e3, t_gs * 1e3, speedup, diff_U, err_bnd)
        @test n_far > 0
        @test diff_U <= err_bnd + 1e-10
        @test speedup > 1.0
    end
    println()
end

# ---------------------------------------------------------------------------
# Benchmark D: ChargeEquilibrationFactor Direct vs Matrix-Free PCG (TilePairCache)
# ---------------------------------------------------------------------------
function run_bench_D()
    println("=" ^ 78)
    println("Benchmark D: ChargeEquilibrationFactor Direct vs Matrix-Free PCG (TilePairCache)")
    println("=" ^ 78)
    @printf("  %8s %12s %12s %10s %14s %14s\n",
            "N", "direct(ms)", "pcg(ms)", "speedup", "max|Δq|", "|ΔU|")
    rng = MersenneTwister(404)
    for (N, L, reps) in ((128, 3.2, 5), (256, 4.0, 5))
        box = T.OrthorhombicBox((L, L, L))
        # Generate non-overlapping grid + jitter coordinates
        m = ceil(Int, cbrt(N))
        q = Matrix{Float64}(undef, 3, N)
        idx = 0
        for ix in 1:m, iy in 1:m, iz in 1:m
            idx >= N && break
            idx += 1
            q[1, idx] = ((ix - 0.5) / m) * L + 0.05 * (rand(rng) - 0.5)
            q[2, idx] = ((iy - 0.5) / m) * L + 0.05 * (rand(rng) - 0.5)
            q[3, idx] = ((iz - 0.5) / m) * L + 0.05 * (rand(rng) - 0.5)
        end
        chi = 4.0 .+ 1.5 .* randn(rng, N)
        hard = 1400.0 .+ 200.0 .* rand(rng, N)
        shield = fill(0.25, N)

        qeq = MF.ChargeEquilibrationFactor(
            chi, hard, shield;
            total_charge_e = 0.0,
            switch_nm = 0.8, cutoff_nm = 1.1,
            cg_tol = 1e-11, n_atoms = N
        )
        # Prime TilePairCache before timing
        res_dir = MF.solve_qeq_direct(qeq, q, box)
        res_cg = MF.solve_qeq_cg(qeq, q, box)

        t_dir = min_wall_time(() -> MF.solve_qeq_direct(qeq, q, box); reps = reps)
        t_cg = min_wall_time(() -> MF.solve_qeq_cg(qeq, q, box); reps = reps)

        dq_max = maximum(abs, res_dir.charges .- res_cg.charges)
        dU = abs(res_dir.energy - res_cg.energy)
        speedup = t_dir / t_cg
        @printf("  %8d %12.3f %12.3f %9.2fx %14.3e %14.3e\n",
                N, t_dir * 1e3, t_cg * 1e3, speedup, dq_max, dU)
        @test dq_max < 1e-8
        @test dU < 1e-7
    end
    println()
end

function main()
    println("FoundationCore Pure-Julia Scale Benchmark (threads = $(Threads.nthreads()))")
    run_bench_A()
    run_bench_B()
    run_bench_C()
    run_bench_D()
end

main()
