using Test
using FoundationCore
using LinearAlgebra
using Random
using Statistics
using Printf

const EP = FoundationCore.EnsemblePhysics
const GC = FoundationCore.GrandCanonical
const CS = FoundationCore.Constraints
const T = FoundationCore.Types

const R_KJ_MOL_K = 0.00831446261815324
const KB_SI = 1.380649e-23
const NA_CONST = 6.02214076e23

@testset "EnsemblePhysics, RigidMoleculeGCMC & Transport" begin

    @testset "CSVRThermostat canonical moments, direction preservation & cold start" begin
        rng = MersenneTwister(20261)
        N = 8
        masses = Float64[12.0, 14.0, 16.0, 1.0, 12.0, 1.0, 16.0, 2.0]
        T_k = 300.0
        kBT = R_KJ_MOL_K * T_k

        # 1. Canonical mean and variance with COM removal (dof = 3N - 3)
        therm = EP.CSVRThermostat(T_k, 0.05; remove_com = true, n_constraints = 0)
        dof = 3 * N - 3
        p = randn(rng, 3, N)
        dt = 0.05
        for _ in 1:2000
            EP.apply_csvr!(p, masses, therm, dt, rng)
        end
        n_samples = 40_000
        Ks = Vector{Float64}(undef, n_samples)
        for s in 1:n_samples
            Ks[s] = EP.apply_csvr!(p, masses, therm, dt, rng)
        end
        expected_mean = 0.5 * dof * kBT
        expected_var = 0.5 * dof * kBT^2
        @test isapprox(mean(Ks), expected_mean; rtol = 0.03)
        @test isapprox(var(Ks), expected_var; rtol = 0.05)

        # COM momentum must remain zero
        com_p = sum(p; dims = 2)
        @test norm(com_p) < 1e-11
        @test isapprox(EP.kinetic_temperature(p, masses; remove_com = true),
                       2.0 * Ks[end] / (dof * R_KJ_MOL_K); atol = 1e-11)

        # 2. Canonical mean and variance without COM removal and with constraints (dof = 3N - nc)
        nc = 4
        therm_c = EP.CSVRThermostat(T_k, 0.04; remove_com = false, n_constraints = nc)
        dof_c = 3 * N - nc
        pc = randn(rng, 3, N)
        for _ in 1:2000
            EP.apply_csvr!(pc, masses, therm_c, 0.04, rng)
        end
        Ks_c = [EP.apply_csvr!(pc, masses, therm_c, 0.04, rng) for _ in 1:40_000]
        @test isapprox(mean(Ks_c), 0.5 * dof_c * kBT; rtol = 0.03)
        @test isapprox(var(Ks_c), 0.5 * dof_c * kBT^2; rtol = 0.05)

        # 3. Velocity unit direction preservation (collinearity after COM removal)
        p_dir = randn(rng, 3, N)
        therm_no_com = EP.CSVRThermostat(T_k, 0.5; remove_com = false)
        p_before = copy(p_dir)
        K_after = EP.apply_csvr!(p_dir, masses, therm_no_com, 0.002, rng)
        u_before = vec(p_before) ./ norm(p_before)
        u_after = vec(p_dir) ./ norm(p_dir)
        @test isapprox(abs(dot(u_before, u_after)), 1.0; atol = 1e-12)
        # With dt << tau, parallel > 0 so orientation sign is +1
        @test isapprox(dot(u_before, u_after), 1.0; atol = 1e-12)
        @test isapprox(K_after, 0.5 * sum(sum(abs2, p_dir[:, i]) / masses[i] for i in 1:N); atol = 1e-12)

        # 4. Cold start (p = 0)
        p_zero = zeros(Float64, 3, N)
        K_cold = EP.apply_csvr!(p_zero, masses, therm, 0.01, rng)
        @test isfinite(K_cold) && K_cold > 0.0
        @test all(isfinite, p_zero)
        @test norm(sum(p_zero; dims = 2)) < 1e-12

        # Zero-temperature cooling
        therm_0k = EP.CSVRThermostat(0.0, 0.1; remove_com = false)
        p_cool = ones(Float64, 3, N)
        K0 = 0.5 * sum(sum(abs2, p_cool[:, i]) / masses[i] for i in 1:N)
        K_cool = EP.apply_csvr!(p_cool, masses, therm_0k, 0.1, rng)
        @test isapprox(K_cool, K0 * exp(-1.0); rtol = 1e-12)

        # Constrained cold start must refuse
        @test_throws ArgumentError EP.apply_csvr!(zeros(3, N), masses, therm_c, 0.01, rng)
    end

    @testset "LINCSConstraintSet coupled chain+ring, tangency, triclinic PBC & dense parity" begin
        rng = MersenneTwister(20262)
        # 6-atom coupled network: 3-atom ring (1-2-3-1) + chain (3-4-5-6)
        q_ref = Float64[
            0.00  0.15  0.075  0.22  0.35  0.48;
            0.00  0.00  0.130  0.16  0.09  0.18;
            0.00  0.02  0.010  0.04  0.07  0.02
        ]
        masses = Float64[12.0, 14.0, 16.0, 12.0, 14.0, 1.0]
        bonds = [(1, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 6)]
        lens = [norm(q_ref[:, i] - q_ref[:, j]) for (i, j) in bonds]

        lincs = EP.LINCSConstraintSet(bonds, lens; order = 6, tol = 1e-13, max_iter = 30)
        cs = CS.CoupledConstraintSet(size(q_ref, 2), [(i, j, l) for ((i, j), l) in zip(bonds, lens)])

        # Small perturbation from reference manifold
        dq = 0.002 .* randn(rng, 3, 6)
        q_lincs = q_ref .+ dq
        q_dense = copy(q_lincs)

        # Use q_ref = q_lincs (same initial Jacobian direction) for direct comparison with Newton
        max_res_pos = EP.project_lincs_positions!(q_lincs, masses, lincs; q_ref = q_lincs, tol = 1e-13, max_iter = 30)
        @test max_res_pos < 1e-12
        for (k, (i, j)) in enumerate(bonds)
            @test abs(norm(q_lincs[:, i] - q_lincs[:, j]) - lens[k]) < 1e-12
        end

        res_dense = CS.project_positions!(q_dense, masses, cs; tolerance = 1e-13, max_iterations = 100)
        @test res_dense < 1e-12
        # Both project onto the constrained manifold along the mass-weighted normal
        @test maximum(abs, q_lincs .- q_dense) < 1e-5

        # Also check exact q_ref = q_ref projection on larger perturbation (0.008 nm)
        q_lincs2 = q_ref .+ 0.008 .* randn(rng, 3, 6)
        res2 = EP.project_lincs_positions!(q_lincs2, masses, lincs; q_ref = q_ref, tol = 1e-13, max_iter = 30)
        @test res2 < 1e-12
        for (k, (i, j)) in enumerate(bonds)
            @test abs(norm(q_lincs2[:, i] - q_lincs2[:, j]) - lens[k]) < 1e-12
        end

        # Velocity tangency and exact match to dense Lagrange projection
        p_lincs = randn(rng, 3, 6) .* 5.0
        p_dense = copy(p_lincs)
        max_res_vel = EP.project_lincs_velocities!(q_lincs, p_lincs, masses, lincs; tol = 1e-13, max_iter = 30)
        @test max_res_vel < 1e-12
        for (i, j) in bonds
            u_ij = normalize(q_lincs[:, i] - q_lincs[:, j])
            v_rel = (p_lincs[:, i] ./ masses[i]) .- (p_lincs[:, j] ./ masses[j])
            @test abs(dot(u_ij, v_rel)) < 1e-12
        end
        CS.project_velocities!(q_lincs, p_dense, masses, cs; tolerance = 1e-13, max_iterations = 100)
        @test maximum(abs, p_lincs .- p_dense) < 1e-11

        # Triclinic PBC support (with atoms wrapped across skewed periodic boundaries)
        H = Float64[
            2.4  0.5  0.2;
            0.0  2.2  0.4;
            0.0  0.0  2.1
        ]
        tbox = T.TriclinicBox(H)
        shifts = [0 1 -1 0 1 -1; 0 0 1 -1 1 0; 0 -1 0 1 0 1]
        q_tri_ref = q_ref .+ H * shifts
        q_tri = q_tri_ref .+ 0.004 .* randn(rng, 3, 6)
        res_tri_p = EP.project_lincs_positions!(q_tri, masses, lincs; q_ref = q_tri_ref, box = tbox, tol = 1e-13, max_iter = 30)
        @test res_tri_p < 1e-12
        for (k, (i, j)) in enumerate(bonds)
            d = T.unwrap_displacement(tbox, q_tri, i, j)
            @test abs(sqrt(T.norm2(d)) - lens[k]) < 1e-12
        end

        p_tri = randn(rng, 3, 6) .* 4.0
        res_tri_v = EP.project_lincs_velocities!(q_tri, p_tri, masses, lincs; box = tbox, tol = 1e-13, max_iter = 30)
        @test res_tri_v < 1e-12
        for (i, j) in bonds
            d = T.unwrap_displacement(tbox, q_tri, i, j)
            u_ij = [d.x, d.y, d.z] / sqrt(T.norm2(d))
            v_rel = (p_tri[:, i] ./ masses[i]) .- (p_tri[:, j] ./ masses[j])
            @test abs(dot(u_ij, v_rel)) < 1e-12
        end

        # Raw 3x3 matrix box overload
        q_tri_mat = q_tri_ref .+ 0.003 .* randn(rng, 3, 6)
        @test EP.project_lincs_positions!(q_tri_mat, masses, lincs; q_ref = q_tri_ref, box = H, tol = 1e-13) < 1e-12
    end

    @testset "RigidMoleculeGCMC ideal-gas, buried pocket, SO(3) Haar, Farkas & rigid moves" begin
        rng = MersenneTwister(20263)
        # Asymmetric 3-site rigid water-like template (3 x 3)
        template = Float64[
            0.00000   0.09572  -0.023999;
            0.00000   0.00000   0.092663;
            0.00000   0.00000   0.000000
        ]
        T_k = 300.0

        # 1. Reservoir activity & Adams B parameter
        z_act = GC.reservoir_activity(0.25, 0.0, T_k)
        @test isapprox(z_act, 0.25; rtol = 1e-12)
        z_ex = GC.reservoir_activity(0.2, -2.5, T_k)
        @test isapprox(z_ex, 0.2 * exp(-2.5 / (R_KJ_MOL_K * T_k)); rtol = 1e-12)

        # 2. Ideal gas full-box <N> = z * V
        box = T.OrthorhombicBox((3.0, 3.0, 3.0))
        V_box = T.box_volume(box)
        z_full = 0.20  # <N> = 5.4
        sampler_full = GC.RigidMoleculeGCMC(template, T_k, z_full, (mols, b) -> 0.0;
                                            template_charges = [-0.834, 0.417, 0.417])
        @test isapprox(GC.adams_b(sampler_full, V_box), log(z_full * V_box); rtol = 1e-12)

        mols = zeros(Float64, 3, 3, 0)
        for _ in 1:4000
            mols = GC.gcmc_rigid_step!(sampler_full, mols, box, rng; p_displace = 0.1).molecules
        end
        n_steps = 45_000
        counts = Vector{Int}(undef, n_steps)
        for s in 1:n_steps
            mv = GC.gcmc_rigid_step!(sampler_full, mols, box, rng; p_displace = 0.1)
            mols = mv.molecules
            counts[s] = size(mols, 3)
        end
        expected_N_full = z_full * V_box
        @test isapprox(mean(counts), expected_N_full; atol = 0.35)
        @test isapprox(var(counts), expected_N_full; rtol = 0.12)

        # 3. Buried-pocket spherical subvolume <N_pocket> = z * V_pocket + spectator outside
        pc = (1.5, 1.5, 1.5)
        pr = 0.75
        V_pocket = (4.0 / 3.0) * pi * pr^3
        z_pocket = 1.8  # <N_pocket> ~ 3.18
        sampler_pocket = GC.RigidMoleculeGCMC(template, T_k, z_pocket, (m, b) -> 0.0;
                                              pocket_center = pc, pocket_radius_nm = pr)
        # Put 1 spectator guest outside the pocket at (0.2, 0.2, 0.2)
        spectator = GC.sample_rigid_molecule(sampler_full, box, rng)
        spec_cm = mean(spectator; dims = 2)
        spectator .+= ([0.2; 0.2; 0.2] .- spec_cm)
        mols_p = Array{Float64,3}(undef, 3, 3, 1)
        mols_p[:, :, 1] = spectator

        for _ in 1:3000
            mols_p = GC.gcmc_rigid_step!(sampler_pocket, mols_p, box, rng; p_displace = 0.1).molecules
        end
        pocket_counts = Vector{Int}(undef, 40_000)
        for s in 1:40_000
            mols_p = GC.gcmc_rigid_step!(sampler_pocket, mols_p, box, rng; p_displace = 0.1).molecules
            # Spectator must remain untouched at slot 1
            @test maximum(abs, mols_p[:, :, 1] .- spectator) < 1e-12
            pocket_counts[s] = size(mols_p, 3) - 1
        end
        @test isapprox(mean(pocket_counts), z_pocket * V_pocket; atol = 0.30)

        # 4. Haar SO(3) rotation isotropy & pocket radial uniformity check
        n_rot = 20_000
        u_sum = zeros(3)
        uu_sum = zeros(3, 3)
        r3_norm = Vector{Float64}(undef, n_rot)
        cand = Matrix{Float64}(undef, 3, 3)
        for k in 1:n_rot
            GC.sample_rigid_molecule!(cand, sampler_pocket, box, rng)
            u = normalize(cand[:, 2] .- cand[:, 1])
            u_sum .+= u
            uu_sum .+= u * transpose(u)
            cm = vec(mean(cand; dims = 2))
            r3_norm[k] = (norm(cm .- collect(pc)) / pr)^3
        end
        @test maximum(abs, u_sum ./ n_rot) < 0.03
        @test maximum(abs, (uu_sum ./ n_rot) .- (1.0 / 3.0) .* I(3)) < 0.03
        @test isapprox(mean(r3_norm), 0.5; atol = 0.025)

        # 5. Farkas hard-core steric rejection skips energy_fn completely
        energy_calls = Ref(0)
        host_pos = reshape(Float64[1.5, 1.5, 1.5], 3, 1)
        sampler_farkas = GC.RigidMoleculeGCMC(
            template, T_k, 1.0,
            (m, b) -> (energy_calls[] += 1; 0.0);
            pocket_center = pc, pocket_radius_nm = 0.15,
            farkas_host_positions = host_pos, hard_core_radius = 0.50
        )
        # Force insertion trial by starting from 0 molecules and p_displace = 0.0
        n_insert_rejected = 0
        for _ in 1:40
            mv = GC.gcmc_rigid_step!(sampler_farkas, zeros(3, 3, 0), box, rng; p_displace = 0.0)
            if mv.insertion
                @test !mv.accepted
                @test mv.delta_energy == Inf
                n_insert_rejected += 1
            end
        end
        @test n_insert_rejected > 5
        @test energy_calls[] == 0

        # 6. Rigid displace+rotate move preserves internal bond lengths < 1e-12
        d_ref_12 = norm(template[:, 1] - template[:, 2])
        d_ref_13 = norm(template[:, 1] - template[:, 3])
        d_ref_23 = norm(template[:, 2] - template[:, 3])
        one_mol = Array{Float64,3}(undef, 3, 3, 1)
        one_mol[:, :, 1] = GC.sample_rigid_molecule(sampler_full, box, rng)
        n_moved = 0
        for _ in 1:50
            mv = GC.gcmc_rigid_step!(sampler_full, one_mol, box, rng;
                                     p_displace = 1.0, max_disp = 0.25, max_rot = 0.6)
            one_mol = mv.molecules
            mv.accepted && (n_moved += 1)
            m1 = view(one_mol, :, :, 1)
            @test abs(norm(m1[:, 1] - m1[:, 2]) - d_ref_12) < 1e-12
            @test abs(norm(m1[:, 1] - m1[:, 3]) - d_ref_13) < 1e-12
            @test abs(norm(m1[:, 2] - m1[:, 3]) - d_ref_23) < 1e-12
        end
        @test n_moved > 20
    end

    @testset "Transport: autocorrelation, Green-Kubo, Yeh-Hummer, pressure, current, deform, Lees-Edwards" begin
        rng = MersenneTwister(20264)

        # 1. Autocorrelation exact brute-force parity (1D, 2D dims=1 and dims=2, demean=true/false)
        x = randn(rng, 64)
        acf = EP.autocorrelation(x; max_lag = 20, demean = false)
        for k in 0:20
            brute = sum(x[t] * x[t + k] for t in 1:(length(x) - k)) / (length(x) - k)
            @test isapprox(acf[k + 1], brute; atol = 1e-12)
        end
        xm = x .- mean(x)
        acf_dm = EP.autocorrelation(x; max_lag = 15, demean = true)
        for k in 0:15
            brute_dm = sum(xm[t] * xm[t + k] for t in 1:(length(x) - k)) / (length(x) - k)
            @test isapprox(acf_dm[k + 1], brute_dm; atol = 1e-12)
        end

        M = randn(rng, 50, 3)
        acf_d1 = EP.autocorrelation(M; max_lag = 10, dims = 1)
        acf_d2 = EP.autocorrelation(Matrix(transpose(M)); max_lag = 10, dims = 2)
        @test isapprox(acf_d1, transpose(acf_d2); atol = 1e-12)

        # 2. Green-Kubo matches exact analytic exponential integral
        # Stationary OU / AR(1) flux: C(k * dt) = sigma^2 * exp(-k * dt / tau_c)
        dt_ps = 0.01
        tau_c = 0.20
        sigma = 2.5
        a = exp(-dt_ps / tau_c)
        s_noise = sigma * sqrt(1.0 - a * a)
        N_gk = 250_000
        flux = Matrix{Float64}(undef, N_gk, 3)
        for c in 1:3
            val = sigma * randn(rng)
            for t in 1:N_gk
                flux[t, c] = val
                val = a * val + s_noise * randn(rng)
            end
        end
        T_k = 300.0
        V_nm3 = 27.0
        max_lag = 400 # 4.0 ps = 20 * tau_c
        gk_shear = EP.green_kubo(flux, dt_ps, T_k, V_nm3; kind = :shear, max_lag = max_lag)
        @test gk_shear.units == "Pa s"
        @test length(gk_shear.lags_ps) == max_lag + 1
        @test gk_shear.integral[1] == 0.0

        # Exact continuous integral of sigma^2 * exp(-t / tau_c) dt from 0 to T_max
        scale_shear = (V_nm3 * 1e-27) * 1e10 / (KB_SI * T_k)
        analytic_shear = scale_shear * (sigma^2 * tau_c * 1e-12) * (1.0 - exp(-(max_lag * dt_ps) / tau_c))
        @test isapprox(gk_shear.estimate, analytic_shear; rtol = 0.05)

        # Check discrete trapezoidal integral identity on gk_shear.acf and SI unit scales for :thermal, :ionic
        trap_check = 0.0
        for k in 1:max_lag
            trap_check += 0.5 * (gk_shear.acf[k] + gk_shear.acf[k + 1]) * dt_ps * 1e-12 * scale_shear
        end
        @test isapprox(gk_shear.estimate, trap_check; rtol = 1e-13)

        gk_therm = EP.green_kubo(flux[:, 1], dt_ps, T_k, V_nm3; kind = :thermal, max_lag = 50)
        @test gk_therm.units == "W/(m K)"
        gk_ionic = EP.green_kubo([flux[t, :] for t in 1:1000], dt_ps, T_k, V_nm3; kind = :ionic, max_lag = 50)
        @test gk_ionic.units == "S/m"

        # 3. Yeh-Hummer finite-size diffusion correction exact formula
        D_sim = 2.1e-3  # nm^2 / ps
        eta = 8.9e-4    # Pa * s
        L_box = 3.5     # nm
        D_inf = EP.yeh_hummer_diffusion(D_sim, T_k, eta, L_box)
        D_exact = D_sim + (2.837297 * KB_SI * T_k / (6.0 * pi * eta * L_box * 1e-9)) * 1e6
        @test isapprox(D_inf, D_exact; rtol = 1e-14, atol = 1e-15)

        # 4. Pressure tensor sign convention & units (positive for compression)
        # Model compressed soft gas: U(h) = c / det(h) => G = ∂U/∂h = -(U / V) * V * h^{-T} = -U * h^{-T}
        # Then W = -G * h^T = +U * I_3 > 0 (positive compression virial)
        H_p = Float64[2.0 0.2 0.0; 0.0 2.5 0.1; 0.0 0.0 3.0]
        V_p = det(H_p)
        U0 = 150.0
        G_p = -U0 * transpose(inv(H_p))
        masses_p = [18.0, 18.0, 18.0, 18.0]
        p_p = [1.0 -0.5 0.8 -1.3; 0.2 1.1 -0.6 -0.7; -0.4 0.3 0.9 -0.8]
        P_bar = EP.pressure_tensor_bar(p_p, masses_p, G_p, H_p)
        K_exact = sum((p_p[:, i] * transpose(p_p[:, i])) / masses_p[i] for i in 1:4)
        P_expected = (K_exact .+ U0 * I(3)) .* (1e25 / (NA_CONST * V_p))
        @test isapprox(P_bar, P_expected; rtol = 1e-13)
        @test all(>(0.0), diag(P_bar)) # positive pressure under compression
        # Extra virial adds linearly
        P_extra = EP.pressure_tensor_bar(p_p, masses_p, G_p, H_p; extra_virial = 20.0 .* Matrix(I, 3, 3))
        @test isapprox(P_extra - P_bar, (20.0 * 1e25 / (NA_CONST * V_p)) .* I(3); rtol = 1e-13)

        # 5. Charge current J = sum_i q_i v_i
        chg_j = [1.0, -0.5, -0.5, 0.0]
        J = EP.charge_current(p_p, masses_p, chg_j)
        J_ref = sum(chg_j[i] .* (p_p[:, i] ./ masses_p[i]) for i in 1:4)
        @test isapprox(J, J_ref; atol = 1e-14)

        # 6. Affine deformation holds fractional coordinates invariant
        q_aff = randn(rng, 3, 12)
        h_aff = copy(H_p)
        s_before = inv(h_aff) * q_aff
        F_strain = Float64[1.05 0.08 -0.02; 0.01 0.97 0.04; 0.0 0.02 1.02]
        q_orig = copy(q_aff)
        h_orig = copy(h_aff)
        EP.affine_deform!(q_aff, h_aff, F_strain)
        @test isapprox(q_aff, F_strain * q_orig; atol = 1e-13)
        @test isapprox(h_aff, F_strain * h_orig; atol = 1e-13)
        @test isapprox(inv(h_aff) * q_aff, s_before; atol = 1e-13)

        # 7. Lees-Edwards shear boundary wrapping (velocities and momenta)
        L_le = (3.0, 2.0, 4.0)
        sr = 0.5
        t_le = 1.2
        # Particle 1 inside primary box; particle 2 crossed +Ly (+1 image); particle 3 crossed -Ly (-2 images)
        q_le = Float64[
            0.5   1.7   2.8;
            1.1   2.4  -2.3;
            0.2   4.5  -0.5
        ]
        v_le = Float64[
            1.0   2.0  -1.5;
            0.3  -0.4   0.8;
           -0.1   0.2   0.5
        ]
        masses_le = [2.0, 3.0, 4.0]
        p_le = v_le .* transpose(masses_le)

        q_le_v = copy(q_le)
        v_le_out = copy(v_le)
        EP.lees_edwards_wrap!(q_le_v, v_le_out, L_le, sr, t_le)

        q_le_p = copy(q_le)
        p_le_out = copy(p_le)
        EP.lees_edwards_wrap!(q_le_p, p_le_out, L_le, sr, t_le; masses = masses_le)

        @test isapprox(q_le_v, q_le_p; atol = 1e-14)
        for j in 1:3
            @test 0.0 <= q_le_v[1, j] < L_le[1]
            @test 0.0 <= q_le_v[2, j] < L_le[2]
            @test 0.0 <= q_le_v[3, j] < L_le[3]
            img = floor(q_le[2, j] / L_le[2])
            dv = img * L_le[2] * sr
            @test isapprox(q_le_v[1, j], mod(q_le[1, j] - dv * t_le, L_le[1]); atol = 1e-13)
            @test isapprox(v_le_out[1, j], v_le[1, j] - dv; atol = 1e-13)
            @test isapprox(p_le_out[1, j], p_le[1, j] - masses_le[j] * dv; atol = 1e-13)
            @test isapprox(v_le_out[2:3, j], v_le[2:3, j]; atol = 1e-14)
        end
    end

end
