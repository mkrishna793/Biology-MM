using Test
using FoundationCore
using LinearAlgebra
using Random
using Statistics
using Printf

const AP = FoundationCore.AlchemicalPME
const PME = FoundationCore.PME
const T = FoundationCore.Types

const R_KJ_MOL_K = 0.00831446261815324

function _direct_lj_energy_forces(q::Matrix{Float64},
                                  lig_set::Set{Int},
                                  sigma::Vector{Float64},
                                  epsilon::Vector{Float64},
                                  box::T.AbstractBox,
                                  rcut::Float64;
                                  w_cross::Float64 = 1.0,
                                  lj_scales::Dict{Tuple{Int,Int},Float64} = Dict{Tuple{Int,Int},Float64}())
    N = size(q, 2)
    F = zeros(Float64, 3, N)
    U = 0.0
    rc2 = rcut * rcut
    for i in 1:(N - 1), j in (i + 1):N
        cross = (i in lig_set) != (j in lig_set)
        cross && w_cross == 0.0 && continue
        scale = cross ? w_cross : get(lj_scales, (i, j), 1.0)
        scale == 0.0 && continue
        d = T.unwrap_displacement(box, q, i, j)
        r2 = T.norm2(d)
        r2 >= rc2 && continue
        sig_ij = 0.5 * (sigma[i] + sigma[j])
        eps_ij = sqrt(epsilon[i] * epsilon[j])
        s6 = (sig_ij^2)^3
        r6 = (r2^2) * r2
        sr6 = s6 / r6
        U += 4.0 * eps_ij * scale * sr6 * (sr6 - 1.0)
        c = 24.0 * eps_ij * scale * sr6 * (2.0 * sr6 - 1.0) / r2
        F[1, i] += c * d.x; F[2, i] += c * d.y; F[3, i] += c * d.z
        F[1, j] -= c * d.x; F[2, j] -= c * d.y; F[3, j] -= c * d.z
    end
    return U, F
end

@testset "AlchemicalPME & HREX Binding Cycle" begin

    @testset "NeutralPMEPath parity, PMEIdentity quadratic law, FD forces (ortho & triclinic)" begin
        rng = MersenneTwister(3031)

        # Build neutral ligand (atoms 1:3) and neutral environment (atoms 4:8)
        N = 8
        lig_idx = [1, 2, 3]
        env_idx = [4, 5, 6, 7, 8]
        charges = Float64[0.45, -0.25, -0.20,  0.50, -0.50, 0.30, -0.15, -0.15]
        sigma   = Float64[0.31,  0.29,  0.30,  0.32,  0.28, 0.33,  0.27,  0.30]
        epsilon = Float64[0.65,  0.40,  0.55,  0.70,  0.50, 0.60,  0.35,  0.45]

        # Intragroup exclusions and 1-4 scales
        corr = PME.PairCorrections(; excluded = [(1, 2), (4, 5)], scaled = [(1, 3, 0.833333), (6, 8, 0.5)])
        lj_scales = Dict((1, 2) => 0.0, (4, 5) => 0.0, (1, 3) => 0.5, (6, 8) => 0.5)

        alpha = 3.2
        rcut = 1.05
        grid = (24, 24, 24)
        order = 4
        pref = 138.93545764438198

        # Test both orthorhombic and triclinic cells
        ortho_box = T.OrthorhombicBox((2.6, 2.7, 2.8))
        tri_H = Float64[
            2.6  0.35  0.15;
            0.0  2.70  0.25;
            0.0  0.00  2.80
        ]
        tri_box = T.TriclinicBox(tri_H)

        for (label, box) in (("orthorhombic", ortho_box), ("triclinic", tri_box))
            # Place atoms well separated (> 0.35 nm) inside cell
            q = zeros(Float64, 3, N)
            if box isa T.OrthorhombicBox
                frac = [
                    0.15 0.28 0.42 0.65 0.78 0.18 0.55 0.82;
                    0.20 0.35 0.15 0.60 0.74 0.78 0.30 0.22;
                    0.25 0.12 0.40 0.55 0.70 0.28 0.80 0.62
                ]
                for a in 1:N, d in 1:3
                    q[d, a] = frac[d, a] * box.L[d]
                end
            else
                frac = [
                    0.15 0.28 0.42 0.65 0.78 0.18 0.55 0.82;
                    0.20 0.35 0.15 0.60 0.74 0.78 0.30 0.22;
                    0.25 0.12 0.40 0.55 0.70 0.28 0.80 0.62
                ]
                q .= box.H * frac
            end

            path = AP.NeutralPMEPath(
                lig_idx, charges, sigma, epsilon, box;
                temperature_k = 300.0, alpha = alpha, rcut = rcut,
                grid = grid, order = order, prefactor = pref,
                corrections = corr, lj_scales = lj_scales
            )

            # 1. Exact lambda = 0 coupled parity (< 1e-12)
            box_arg = box isa T.OrthorhombicBox ? collect(box.L) : box
            plan_full_ref = PME.PMEPlan(q, box_arg; alpha = alpha, rcut = rcut, grid = grid, order = order, prefactor = pref)
            U_pme_full, F_pme_full = PME.pme_energy_forces(plan_full_ref, q, charges; corrections = corr)
            U_lj_full, F_lj_full = _direct_lj_energy_forces(q, Set(lig_idx), sigma, epsilon, box, rcut; w_cross = 1.0, lj_scales = lj_scales)

            U0, F0 = AP.energy_and_forces(path, q, 0.0)
            @test abs(U0 - (U_pme_full + U_lj_full)) < 1e-12
            @test maximum(abs, F0 .- (F_pme_full .+ F_lj_full)) < 1e-12

            # 2. Exact lambda = 1 decoupled parity (< 1e-12)
            q_env = q[:, env_idx]
            q_lig = q[:, lig_idx]
            chg_env = charges[env_idx]
            chg_lig = charges[lig_idx]
            corr_env = PME.PairCorrections(; excluded = [(1, 2)], scaled = [(3, 5, 0.5)])
            corr_lig = PME.PairCorrections(; excluded = [(1, 2)], scaled = [(1, 3, 0.833333)])
            plan_env_ref = PME.PMEPlan(q_env, box_arg; alpha = alpha, rcut = rcut, grid = grid, order = order, prefactor = pref)
            plan_lig_ref = PME.PMEPlan(q_lig, box_arg; alpha = alpha, rcut = rcut, grid = grid, order = order, prefactor = pref)
            U_pme_env, F_pme_env = PME.pme_energy_forces(plan_env_ref, q_env, chg_env; corrections = corr_env)
            U_pme_lig, F_pme_lig = PME.pme_energy_forces(plan_lig_ref, q_lig, chg_lig; corrections = corr_lig)
            U_lj_dec, F_lj_dec = _direct_lj_energy_forces(q, Set(lig_idx), sigma, epsilon, box, rcut; w_cross = 0.0, lj_scales = lj_scales)

            F_dec_ref = copy(F_lj_dec)
            F_dec_ref[:, env_idx] .+= F_pme_env
            F_dec_ref[:, lig_idx] .+= F_pme_lig
            U_dec_ref = U_pme_env + U_pme_lig + U_lj_dec

            U1, F1 = AP.energy_and_forces(path, q, 1.0)
            @test abs(U1 - U_dec_ref) < 1e-12
            @test maximum(abs, F1 .- F_dec_ref) < 1e-12

            # 3. Exact lambda = 0.25 Lean PMEIdentity.lean quadratic identity (< 1e-12)
            # At lambda = 0.25: c = 1 - 2*0.25 = 0.5, w = 1.0.
            # U_PME(q_env + c q_lig) + U_PME(sqrt(1-c^2) q_lig) == (1 - c)*(U_env + U_lig) + c*U_full
            # Since LJ is unchanged at w = 1.0 on [0, 0.5], U(0.25) == 0.5 * U(0.0) + 0.5 * U(0.5)
            U_half = AP.energy(path, q, 0.5)
            U_quarter, F_quarter = AP.energy_and_forces(path, q, 0.25)
            @test abs(U_quarter - (0.5 * U0 + 0.5 * U_half)) < 1e-12
            # Also check arbitrary lambda in [0, 0.5], e.g. lambda = 0.15 => c = 0.7
            U_015 = AP.energy(path, q, 0.15)
            @test abs(U_015 - (0.7 * U0 + 0.3 * U_half)) < 1e-12

            # Verify reduced_potential both arg orders
            @test isapprox(AP.reduced_potential(path, 0.25, q), U_quarter / (R_KJ_MOL_K * 300.0); rtol = 1e-14)
            @test isapprox(AP.reduced_potential(path, q, 0.25), U_quarter / (R_KJ_MOL_K * 300.0); rtol = 1e-14)

            # 4. Intermediate FD forces (< 1e-6) at lambda = 0.25 (electrostatic) and lambda = 0.75 (soft-core LJ)
            h_fd = 1e-6
            for lam_fd in (0.25, 0.75)
                _, F_ana = AP.energy_and_forces(path, q, lam_fd)
                F_num = zeros(Float64, 3, N)
                qp = copy(q)
                qm = copy(q)
                for a in 1:N, d in 1:3
                    qp[d, a] = q[d, a] + h_fd
                    qm[d, a] = q[d, a] - h_fd
                    F_num[d, a] = -(AP.energy(path, qp, lam_fd) - AP.energy(path, qm, lam_fd)) / (2.0 * h_fd)
                    qp[d, a] = q[d, a]
                    qm[d, a] = q[d, a]
                end
                @test maximum(abs, F_ana .- F_num) < 1e-6
            end
        end

        # Validation: non-neutral groups and cross-group exceptions must be rejected
        bad_charges = copy(charges); bad_charges[1] += 0.1
        @test_throws ArgumentError AP.NeutralPMEPath(lig_idx, bad_charges, sigma, epsilon, ortho_box; alpha = alpha, rcut = rcut)
        bad_corr = PME.PairCorrections(; excluded = [(1, 4)])
        @test_throws ArgumentError AP.NeutralPMEPath(lig_idx, charges, sigma, epsilon, ortho_box; alpha = alpha, rcut = rcut, corrections = bad_corr)
    end

    @testset "run_hrex acceptance symmetry, exact swap ratio & pre-exchange u_tsk consistency" begin
        rng = MersenneTwister(3032)

        # 1. Identical states -> 100% swap acceptance (attempted == accepted)
        win_sym = [0.0, 0.25, 0.5, 0.75, 1.0]
        u_sym(lam, x) = 0.5 * x[1]^2
        prop_sym(lam, x, r) = [randn(r)]
        starts_sym = [[0.0] for _ in win_sym]
        tr_sym = AP.run_hrex(u_sym, prop_sym, win_sym, starts_sym; rounds = 200, rng = MersenneTwister(11), burn_in = 20)
        @test tr_sym.accepted == tr_sym.attempted
        @test sum(tr_sym.attempted) == 200 * 2  # 5 windows => 2 pairs per round
        @test size(tr_sym.walkers) == (200, 5)
        @test size(tr_sym.u_tsk) == (200, 5, 5)
        for r in 1:200
            @test sort(tr_sym.walkers[r, :]) == collect(1:5)
        end

        # 2. Pre-exchange u_tsk consistency and exact swap ratio for two Gaussians
        # u(lam, x) = 0.5 * (x - lam * d)^2 => at equilibrium x ~ N(lam * d, 1)
        # Delta = (u(0, x0) - u(1, x0)) + (u(1, x1) - u(0, x1)) = -d * (x1 - x0)
        # Exact theoretical acceptance rate for independent draws x0 ~ N(0,1), x1 ~ N(d,1):
        # P_acc = erfc(d / 2) (Wait: let's evaluate exact MC integral of min(1, exp(-d*(x1-x0)))!)
        d_shift = 1.5
        recorded_pre_swap = Vector{Vector{Float64}}()
        u_2(lam, x) = 0.5 * (x[1] - lam * d_shift)^2
        function prop_2(lam, x, r)
            xnew = [lam * d_shift + randn(r)]
            push!(recorded_pre_swap, [lam, xnew[1]])
            return xnew
        end
        tr_2 = AP.run_hrex(u_2, prop_2, [0.0, 1.0], [[0.0], [d_shift]];
                             rounds = 6000, rng = MersenneTwister(22), burn_in = 0)
        # Check pre-exchange u_tsk matches pre-swap sampled configurations exactly
        @test length(recorded_pre_swap) == 6000 * 2
        for r in 1:200
            x_w1 = recorded_pre_swap[2 * (r - 1) + 1][2]
            x_w2 = recorded_pre_swap[2 * (r - 1) + 2][2]
            @test isapprox(tr_2.u_tsk[r, 1, 1], 0.5 * (x_w1 - 0.0)^2; atol = 1e-13)
            @test isapprox(tr_2.u_tsk[r, 1, 2], 0.5 * (x_w1 - d_shift)^2; atol = 1e-13)
            @test isapprox(tr_2.u_tsk[r, 2, 1], 0.5 * (x_w2 - 0.0)^2; atol = 1e-13)
            @test isapprox(tr_2.u_tsk[r, 2, 2], 0.5 * (x_w2 - d_shift)^2; atol = 1e-13)
        end

        # Exact theoretical Metropolis acceptance rate via independent reference draw
        rng_ref = MersenneTwister(999)
        acc_theory = mean(min(1.0, exp(-((0.5 * (x0 - d_shift)^2 - 0.5 * x0^2) +
                                        (0.5 * x1^2 - 0.5 * (x1 - d_shift)^2))))
                          for (x0, x1) in ((randn(rng_ref), d_shift + randn(rng_ref)) for _ in 1:100_000))
        emp_rate = tr_2.accepted[1] / tr_2.attempted[1]
        @test isapprox(emp_rate, acc_theory; atol = 0.025)
    end

    @testset "analyze_leg, overlap-support gate, boresch_restraint_release, check_cycle_closure & run_binding_cycle" begin
        T_k = 300.0
        RT = R_KJ_MOL_K * T_k

        # 1. Exact analytical partition-sum benchmark for run_binding_cycle
        # Reduced potential u(lam, x) = 0.5 * alpha(lam) * (x - mu(lam))^2 + beta(lam)
        # Z(lam) = sqrt(2*pi / alpha(lam)) * exp(-beta(lam))
        # f(lam) = -ln Z(lam) => Delta f(0 -> 1) = (beta(1) - beta(0)) + 0.5 * ln(alpha(1) / alpha(0))
        alpha_c(lam) = 1.0 + 3.0 * lam
        mu_c(lam) = 1.2 * lam
        beta_c(lam) = -2.8 * lam
        df_c_exact = (beta_c(1.0) - beta_c(0.0)) + 0.5 * log(alpha_c(1.0) / alpha_c(0.0))

        alpha_s(lam) = 1.0 + 1.0 * lam
        mu_s(lam) = 0.6 * lam
        beta_s(lam) = -0.9 * lam
        df_s_exact = (beta_s(1.0) - beta_s(0.0)) + 0.5 * log(alpha_s(1.0) / alpha_s(0.0))

        complex_leg = AP.LegProtocol(
            (lam, x) -> 0.5 * alpha_c(lam) * (x[1] - mu_c(lam))^2 + beta_c(lam),
            (lam, x, rng) -> [mu_c(lam) + randn(rng) / sqrt(alpha_c(lam))],
            [0.0], [mu_c(1.0)]
        )
        solvent_leg = AP.LegProtocol(
            (lam, x) -> 0.5 * alpha_s(lam) * (x[1] - mu_s(lam))^2 + beta_s(lam),
            (lam, x, rng) -> [mu_s(lam) + randn(rng) / sqrt(alpha_s(lam))],
            [0.0], [mu_s(1.0)]
        )

        windows = [0.0, 0.25, 0.5, 0.75, 1.0]
        cycle = AP.run_binding_cycle(
            complex_leg, solvent_leg;
            windows = windows, temperature_k = T_k,
            rng = MersenneTwister(3033), rounds = 1200, blocks = 6,
            burn_in = 50, min_overlap_support = 50.0
        )

        dg_c_exact = RT * df_c_exact
        dg_s_exact = RT * df_s_exact
        ddg_exact = dg_c_exact - dg_s_exact

        @test cycle.complex_hysteresis.passed
        @test cycle.solvent_hysteresis.passed
        @test abs(RT * cycle.estimates[1].delta_f - dg_c_exact) < 3.5 * RT * cycle.estimates[1].se
        @test abs(RT * cycle.estimates[2].delta_f + dg_c_exact) < 3.5 * RT * cycle.estimates[2].se
        @test abs(RT * cycle.estimates[3].delta_f - dg_s_exact) < 3.5 * RT * cycle.estimates[3].se
        @test abs(RT * cycle.estimates[4].delta_f + dg_s_exact) < 3.5 * RT * cycle.estimates[4].se
        @test abs(cycle.delta_g_kj_mol - ddg_exact) < 3.5 * cycle.se_kj_mol
        @test abs(cycle.delta_g_kj_mol - ddg_exact) < 0.15

        # 2. Analytical Boresch restraint release & binding cycle with release_kj_mol
        r0 = 0.65
        tA = 1.15
        tB = 1.30
        k_r = 4184.0
        k_tA = 41.84; k_tB = 41.84
        k_pA = 41.84; k_pB = 41.84; k_pC = 41.84
        dG_rel = AP.boresch_restraint_release(r0, tA, tB, k_r, k_tA, k_tB, k_pA, k_pB, k_pC; temperature_k = T_k)
        V0 = 1.66053906660
        Z_rest = r0^2 * sin(tA) * sin(tB) * (2.0 * pi * RT)^3 / sqrt(k_r * k_tA * k_tB * k_pA * k_pB * k_pC)
        dG_rel_exact = RT * log(Z_rest / (8.0 * pi^2 * V0))
        @test isapprox(dG_rel, dG_rel_exact; atol = 1e-12)
        @test dG_rel < 0.0  # releasing stiff restraints increases entropy

        cycle_abs = AP.run_binding_cycle(
            complex_leg, solvent_leg;
            windows = windows, temperature_k = T_k,
            rng = MersenneTwister(3033), rounds = 1200, blocks = 6,
            burn_in = 50, release_kj_mol = dG_rel, min_overlap_support = 50.0
        )
        @test isapprox(cycle_abs.delta_g_kj_mol, -cycle.delta_g_kj_mol - dG_rel; atol = 1e-12)

        # 3. Overlap-support gate rejects poor overlap
        # Moderate gap (mu=0 vs mu=4.5): MBAR converges, but Fisher support is small -> rejected by min_overlap_support
        tr_poor = AP.run_hrex(
            (lam, x) -> 0.5 * (x[1] - 4.5 * lam)^2,
            (lam, x, rng) -> [4.5 * lam + randn(rng)],
            [0.0, 1.0], [[0.0], [4.5]];
            rounds = 200, rng = MersenneTwister(44), burn_in = 0
        )
        @test_throws ArgumentError AP.analyze_leg(tr_poor; blocks = 4, min_overlap_support = 25.0)

        # Disconnected overlap (mu=0 vs mu=14.0) -> rejected unconditionally
        tr_disc = AP.run_hrex(
            (lam, x) -> 0.5 * (x[1] - 14.0 * lam)^2,
            (lam, x, rng) -> [14.0 * lam + randn(rng)],
            [0.0, 1.0], [[0.0], [14.0]];
            rounds = 100, rng = MersenneTwister(45), burn_in = 0
        )
        @test_throws ArgumentError AP.analyze_leg(tr_disc; blocks = 4, min_overlap_support = 1.0)

        # 4. Cycle closure Z-test catches broken cycles and accepts consistent cycles
        cov3 = [0.04 0.01 0.0; 0.01 0.04 0.0; 0.0 0.0 0.09]
        res_ok = AP.check_cycle_closure([5.0, -2.1, -2.8], cov3, [1.0, 1.0, 1.0]; z_limit = 3.0)
        @test res_ok.passed
        @test isapprox(res_ok.residual, 0.1; atol = 1e-12)
        @test isapprox(res_ok.se, sqrt(dot([1.0, 1.0, 1.0], cov3 * [1.0, 1.0, 1.0])); atol = 1e-12)

        res_broken = AP.check_cycle_closure([5.0, -2.1, -1.2], cov3, [1.0, 1.0, 1.0]; z_limit = 3.0)
        @test !res_broken.passed
        @test isapprox(res_broken.residual, 1.7; atol = 1e-12)
    end

end
