using Test
using FoundationCore
using LinearAlgebra
using Random

const T = FoundationCore.Types
const F = FoundationCore.Factors
const C = FoundationCore.Constraints
const RS = FoundationCore.ResolvedSystem
const MF = FoundationCore.MaterialsFactors
const WM = FoundationCore.WaterModels

const CHEM_UNITS = FoundationCore.Chemistry.CHEM_UNITS

function _skew_triclinic_box(L::Float64 = 2.4)
    H = [L       0.19*L  0.08*L;
         0.0     0.95*L  0.13*L;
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
    N = size(q, 2)
    ctx = F.Context(box, units, N)
    F_an = zeros(3, N)
    U0 = F.evaluate!(F_an, fac, q, ctx)
    @test isfinite(U0)
    @test all(isfinite, F_an)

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
    @test maximum(abs, F_an .- F_fd) < tol

    G_buf = zeros(3, 3)
    G_an = view(G_buf, :, :)
    RS.accumulate_box_derivative!(G_an, fac, q, ctx)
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
    @test maximum(abs, G_an .- G_fd) < tol
end

function _check_scalar_param_fd4(rebuild_fn, g_an::Real, p0::Float64,
                                 q::Matrix{Float64}, ctx::F.Context;
                                 h::Float64 = 1e-5, tol::Float64 = 1e-8)
    F_tmp = zeros(3, ctx.N)
    fd = _fd4_stencil(p0, h) do val
        return F.evaluate!(F_tmp, rebuild_fn(val), q, ctx)
    end
    @test abs(Float64(g_an) - fd) < tol
end

function _check_array_param_fd4(rebuild_fn, g_an::AbstractArray{Float64},
                                p0::AbstractArray{Float64},
                                q::Matrix{Float64}, ctx::F.Context;
                                h::Float64 = 1e-5, tol::Float64 = 1e-8)
    F_tmp = zeros(3, ctx.N)
    for idx in eachindex(p0)
        v0 = p0[idx]
        fd = _fd4_stencil(v0, h) do val
            pp = copy(p0)
            pp[idx] = val
            return F.evaluate!(F_tmp, rebuild_fn(pp), q, ctx)
        end
        @test abs(g_an[idx] - fd) < tol
    end
end

function _load_nist_spce(path::AbstractString)
    lines = readlines(path)
    L = parse.(Float64, split(strip(lines[1])))
    nw = parse(Int, strip(lines[2]))
    q = zeros(3, 3 * nw)
    oxy = Int[]
    sizehint!(oxy, nw)
    for i in 1:(3 * nw)
        fields = split(strip(lines[2 + i]))
        q[1, i] = parse(Float64, fields[2])
        q[2, i] = parse(Float64, fields[3])
        q[3, i] = parse(Float64, fields[4])
        if fields[5] == "O"
            push!(oxy, i)
        end
    end
    return L, nw, q, oxy
end

@testset "MaterialsFactors & WaterModels Suite" begin

@testset "1. SuttonChenFactor triclinic FD4 (forces, 9-entry G, parameter gradients)" begin
    box = _skew_triclinic_box(2.2)
    q = [0.20 0.56 0.25 0.62 0.31 0.67;
         0.20 0.23 0.58 0.54 0.22 0.59;
         0.20 0.22 0.24 0.56 0.59 0.25]
    N = size(q, 2)
    ctx = F.Context(box, CHEM_UNITS, N)

    eps_v = [1.5, 1.8, 1.4, 1.6, 1.7, 1.55]
    a_v   = [0.35, 0.37, 0.34, 0.36, 0.35, 0.365]
    c_v   = [35.0, 38.0, 33.0, 36.0, 34.5, 37.0]
    n_v   = [9.0, 9.5, 8.8, 9.2, 9.1, 9.4]
    m_v   = [6.0, 6.2, 5.8, 6.1, 5.9, 6.3]
    sw = 0.62
    rc = 0.88

    sc = MF.SuttonChenFactor(eps_v, a_v, c_v, n_v, m_v; switch_nm = sw, cutoff_nm = rc)
    @test RS.box_derivative_support(sc) === nothing
    _check_forces_and_box_fd4(sc, q, box, CHEM_UNITS)

    res = MF.evaluate_parameter_gradients!(sc, q, ctx)
    g = res.gradients
    _check_array_param_fd4(v -> MF.SuttonChenFactor(v, a_v, c_v, n_v, m_v; switch_nm = sw, cutoff_nm = rc),
                           g[:epsilon_kj_mol], eps_v, q, ctx)
    _check_array_param_fd4(v -> MF.SuttonChenFactor(eps_v, v, c_v, n_v, m_v; switch_nm = sw, cutoff_nm = rc),
                           g[:a_nm], a_v, q, ctx)
    _check_array_param_fd4(v -> MF.SuttonChenFactor(eps_v, a_v, v, n_v, m_v; switch_nm = sw, cutoff_nm = rc),
                           g[:c], c_v, q, ctx)
    _check_array_param_fd4(v -> MF.SuttonChenFactor(eps_v, a_v, c_v, v, m_v; switch_nm = sw, cutoff_nm = rc),
                           g[:n], n_v, q, ctx)
    _check_array_param_fd4(v -> MF.SuttonChenFactor(eps_v, a_v, c_v, n_v, v; switch_nm = sw, cutoff_nm = rc),
                           g[:m], m_v, q, ctx)
    _check_scalar_param_fd4(v -> MF.SuttonChenFactor(eps_v, a_v, c_v, n_v, m_v; switch_nm = v, cutoff_nm = rc),
                            g[:switch_nm], sw, q, ctx)
    _check_scalar_param_fd4(v -> MF.SuttonChenFactor(eps_v, a_v, c_v, n_v, m_v; switch_nm = sw, cutoff_nm = v),
                            g[:cutoff_nm], rc, q, ctx)
end

@testset "2. TabulatedEAMFactor (K=2 multi-species) triclinic FD4" begin
    box = _skew_triclinic_box(2.3)
    # 5 atoms of mixed species; distances avoid grid knots k*0.05 nm
    q = [0.20 0.51 0.24 0.63 0.30;
         0.20 0.22 0.53 0.57 0.21;
         0.20 0.21 0.23 0.25 0.54]
    species = [1, 2, 1, 2, 1]
    N = length(species)
    ctx = F.Context(box, CHEM_UNITS, N)

    dr_nm = 0.05
    n_r = 16 # rc = 0.75 nm, sw = 0.70 nm
    rgrid = [dr_nm * (k - 1) for k in 1:n_r]
    pair = zeros(2, 2, n_r)
    dens = zeros(2, n_r)
    for k in 1:n_r
        r = max(rgrid[k], 0.05)
        pair[1, 1, k] = 12.0 * exp(-3.5 * r) - 1.5 * exp(-1.6 * r)
        pair[2, 2, k] = 15.0 * exp(-3.7 * r) - 1.8 * exp(-1.7 * r)
        p12 = 13.5 * exp(-3.6 * r) - 1.65 * exp(-1.65 * r)
        pair[1, 2, k] = p12
        pair[2, 1, k] = p12
        dens[1, k] = 0.9 * exp(-2.2 * r)
        dens[2, k] = 1.1 * exp(-2.4 * r)
    end
    drho = 0.25
    n_rho = 20
    emb = zeros(2, n_rho)
    for k in 1:n_rho
        rh = drho * (k - 1)
        emb[1, k] = -3.2 * sqrt(rh + 0.04) + 0.35 * rh
        emb[2, k] = -3.8 * sqrt(rh + 0.05) + 0.42 * rh
    end

    eam = MF.TabulatedEAMFactor(species, pair, dens, emb, dr_nm, drho)
    @test RS.box_derivative_support(eam) === nothing
    _check_forces_and_box_fd4(eam, q, box, CHEM_UNITS)

    res = MF.evaluate_parameter_gradients!(eam, q, ctx)
    g = res.gradients

    # Symmetric pair_kj_mol gradient check (only active knots where r falls in adjacent intervals)
    F_tmp = zeros(3, N)
    for k in 1:n_r, s1 in 1:2, s2 in s1:2
        fd = _fd4_stencil(pair[s1, s2, k], 1e-5) do val
            pp = copy(pair)
            pp[s1, s2, k] = val
            pp[s2, s1, k] = val
            return F.evaluate!(F_tmp, MF.TabulatedEAMFactor(species, pp, dens, emb, dr_nm, drho), q, ctx)
        end
        an = s1 == s2 ? g[:pair_kj_mol][s1, s2, k] : (g[:pair_kj_mol][s1, s2, k] + g[:pair_kj_mol][s2, s1, k])
        @test abs(an - fd) < 1e-8
    end
    _check_array_param_fd4(dm -> MF.TabulatedEAMFactor(species, pair, dm, emb, dr_nm, drho),
                           g[:density], dens, q, ctx)
    _check_array_param_fd4(em -> MF.TabulatedEAMFactor(species, pair, dens, em, dr_nm, drho),
                           g[:embedding_kj_mol], emb, q, ctx)
    _check_scalar_param_fd4(v -> MF.TabulatedEAMFactor(species, pair, dens, emb, v, drho),
                            g[:dr_nm], dr_nm, q, ctx; h = 1e-6)
    _check_scalar_param_fd4(v -> MF.TabulatedEAMFactor(species, pair, dens, emb, dr_nm, v),
                            g[:drho], drho, q, ctx; h = 1e-6)
end

@testset "3. ChargeEquilibrationFactor triclinic FD4, μ FD, and N>=80 TilePairCache direct-vs-PCG parity" begin
    box = _skew_triclinic_box(2.6)
    q = [0.25 0.62 0.30 0.78 0.45 0.90;
         0.20 0.25 0.65 0.55 0.28 0.72;
         0.18 0.24 0.22 0.50 0.64 0.33]
    N = size(q, 2)
    ctx = F.Context(box, CHEM_UNITS, N)

    chi  = [420.0, 510.0, 390.0, 540.0, 460.0, 495.0]
    hard = [950.0, 1120.0, 880.0, 1250.0, 1010.0, 1080.0]
    shld = [0.11, 0.13, 0.10, 0.14, 0.12, 0.125]
    Qtot = -0.35
    sw = 0.65; rc = 0.95

    qeq = MF.ChargeEquilibrationFactor(chi, hard, shld;
                                       total_charge_e = Qtot,
                                       switch_nm = sw, cutoff_nm = rc)
    @test RS.box_derivative_support(qeq) === nothing
    _check_forces_and_box_fd4(qeq, q, box, CHEM_UNITS)

    res = MF.evaluate_parameter_gradients!(qeq, q, ctx)
    g = res.gradients
    _check_array_param_fd4(v -> MF.ChargeEquilibrationFactor(v, hard, shld; total_charge_e = Qtot, switch_nm = sw, cutoff_nm = rc),
                           g[:electronegativity], chi, q, ctx)
    _check_array_param_fd4(v -> MF.ChargeEquilibrationFactor(chi, v, shld; total_charge_e = Qtot, switch_nm = sw, cutoff_nm = rc),
                           g[:hardness], hard, q, ctx)
    _check_array_param_fd4(v -> MF.ChargeEquilibrationFactor(chi, hard, v; total_charge_e = Qtot, switch_nm = sw, cutoff_nm = rc),
                           g[:shielding_nm], shld, q, ctx)
    _check_scalar_param_fd4(v -> MF.ChargeEquilibrationFactor(chi, hard, shld; total_charge_e = v, switch_nm = sw, cutoff_nm = rc),
                            g[:total_charge_e], Qtot, q, ctx)
    _check_scalar_param_fd4(v -> MF.ChargeEquilibrationFactor(chi, hard, shld; total_charge_e = Qtot, coulomb_constant = v, switch_nm = sw, cutoff_nm = rc),
                            g[:coulomb_constant], MF.COULOMB_KJ_NM_MOL_E2, q, ctx)
    _check_scalar_param_fd4(v -> MF.ChargeEquilibrationFactor(chi, hard, shld; total_charge_e = Qtot, switch_nm = v, cutoff_nm = rc),
                            g[:switch_nm], sw, q, ctx)
    _check_scalar_param_fd4(v -> MF.ChargeEquilibrationFactor(chi, hard, shld; total_charge_e = Qtot, switch_nm = sw, cutoff_nm = v),
                            g[:cutoff_nm], rc, q, ctx)

    # Chemical potential μ = dU/dQ direct FD4 check
    mu_an = MF.qeq_chemical_potential(qeq, q, box)
    @test abs(mu_an - g[:mu]) < 1e-13
    F_tmp = zeros(3, N)
    mu_fd = _fd4_stencil(Qtot, 1e-5) do qval
        f_q = MF.ChargeEquilibrationFactor(chi, hard, shld; total_charge_e = qval, switch_nm = sw, cutoff_nm = rc)
        return F.evaluate!(F_tmp, f_q, q, ctx)
    end
    @test abs(mu_an - mu_fd) < 1e-8

    # Direct vs PCG parity (< 1e-10) on N = 96 (>= 80) exercising TilePairCache in triclinic box
    rng = MersenneTwister(42)
    box96 = _skew_triclinic_box(3.2)
    q96 = Matrix{Float64}(undef, 3, 96)
    idx = 0
    for iz in 0:5, iy in 0:3, ix in 0:3
        idx += 1
        s = [(ix + 0.5) / 4.0, (iy + 0.5) / 4.0, (iz + 0.5) / 6.0] .+ 0.04 .* randn(rng, 3)
        q96[:, idx] .= box96.H * s
    end
    chi96  = 400.0 .+ 150.0 .* rand(rng, 96)
    hard96 = 900.0 .+ 350.0 .* rand(rng, 96)
    shld96 = 0.10 .+ 0.05 .* rand(rng, 96)
    qeq96 = MF.ChargeEquilibrationFactor(chi96, hard96, shld96;
                                         total_charge_e = 0.5,
                                         switch_nm = 0.55, cutoff_nm = 0.75,
                                         cg_tol = 1e-13)
    res_dir = MF.solve_qeq_direct(qeq96, q96, box96)
    res_cg  = MF.solve_qeq_cg(qeq96, q96, box96; tol = 1e-13)
    @test qeq96.tile_cache[] !== nothing
    @test maximum(abs, res_dir.charges .- res_cg.charges) < 1e-10
    @test abs(res_dir.energy - res_cg.energy) < 1e-10
    @test abs(res_dir.mu - res_cg.mu) < 1e-10

    # Chemical potential μ FD4 on N=96 system
    mu96_fd = _fd4_stencil(0.5, 1e-5) do qval
        f_q = MF.ChargeEquilibrationFactor(chi96, hard96, shld96; total_charge_e = qval, switch_nm = 0.55, cutoff_nm = 0.75)
        return MF.solve_qeq_cg(f_q, q96, box96; tol = 1e-13).energy
    end
    @test abs(res_cg.mu - mu96_fd) < 1e-8
end

@testset "4. Crystal I/O (POSCAR, CIF with symops), supercell, Miller slab & interface" begin
    mktempdir() do tmpdir
        # 4a. POSCAR round-trip (direct=true and direct=false, with selective dynamics)
        cell = [0.40 0.05 0.00;
                0.00 0.42 0.04;
                0.00 0.00 0.45]
        pos = cell * [0.10 0.55 0.25;
                      0.20 0.65 0.75;
                      0.15 0.35 0.80]
        sp = ["Cu", "Cu", "Au"]
        mov = Bool[true false true; true false true; false false true]
        cryst = MF.Crystal(pos, cell, sp; movable = mov)

        poscar_dir = joinpath(tmpdir, "POSCAR_dir")
        MF.write_poscar(poscar_dir, cryst; direct = true)
        c_dir = MF.read_poscar(poscar_dir)
        @test c_dir.cell ≈ cryst.cell atol=1e-12
        @test c_dir.positions ≈ cryst.positions atol=1e-12
        @test c_dir.species == cryst.species
        @test c_dir.movable == cryst.movable

        poscar_cart = joinpath(tmpdir, "POSCAR_cart")
        MF.write_poscar(poscar_cart, cryst; direct = false)
        c_cart = MF.read_poscar(poscar_cart)
        @test c_cart.cell ≈ cryst.cell atol=1e-12
        @test c_cart.positions ≈ cryst.positions atol=1e-12
        @test c_cart.species == cryst.species
        @test c_cart.movable == cryst.movable

        # 4b. CIF with symmetry operations (P4_2/mnm rutile TiO2-like 4-symop / 8-symop test: diamond P 21 21 21)
        cif_path = joinpath(tmpdir, "test_sym.cif")
        cif_text = """
        data_test_p212121
        _cell_length_a    4.5000(2)
        _cell_length_b    5.0000
        _cell_length_c    6.0000
        _cell_angle_alpha 90.0
        _cell_angle_beta  90.0
        _cell_angle_gamma 90.0
        loop_
        _space_group_symop_operation_xyz
        'x, y, z'
        '-x+1/2, -y, z+1/2'
        '-x, y+1/2, -z+1/2'
        'x+1/2, -y+1/2, -z'
        loop_
        _atom_site_label
        _atom_site_type_symbol
        _atom_site_fract_x
        _atom_site_fract_y
        _atom_site_fract_z
        Si1 Si 0.125 0.250 0.100
        O1  O  0.000 0.000 0.000
        """
        write(cif_path, cif_text)
        c_cif = MF.read_cif(cif_path)
        @test c_cif.cell ≈ Diagonal([0.45, 0.50, 0.60]) atol=1e-12
        # 4 symops generate 4 Si and 4 O (none lie on special Wyckoff positions of P212121)
        @test length(c_cif.species) == 8
        @test count(==("Si"), c_cif.species) == 4
        @test count(==("O"), c_cif.species) == 4
        frac_cif = MF.fractional_coordinates(c_cif)
        @test any(j -> isapprox(frac_cif[:, j], [0.375, 0.75, 0.6]; atol = 1e-12), 1:8)

        # 4c. Supercell (both integer repeats and general 3x3 matrix)
        a_fcc = 0.36
        fcc_cell = Diagonal([a_fcc, a_fcc, a_fcc])
        fcc_pos = a_fcc .* [0.0 0.5 0.5 0.0;
                            0.0 0.5 0.0 0.5;
                            0.0 0.0 0.5 0.5]
        fcc = MF.Crystal(fcc_pos, Matrix(fcc_cell), fill("Cu", 4))
        sc_232 = MF.make_supercell(fcc, 2, 3, 2)
        @test length(sc_232.species) == 4 * 12
        @test det(sc_232.cell) ≈ 12 * det(fcc.cell) atol=1e-12

        M_mat = [1 1 0; 0 1 1; 1 0 1] # det = 2
        sc_mat = MF.make_supercell(fcc, M_mat)
        @test length(sc_mat.species) == 8
        @test sc_mat.cell ≈ fcc.cell * transpose(M_mat) atol=1e-12

        # 4d. Miller slab (1, 0, 0) and (1, 1, 1)
        slab100 = MF.miller_slab(fcc, (1, 0, 0); layers = 3, vacuum_nm = 1.2)
        @test length(slab100.species) == 12
        @test norm(slab100.cell[:, 3]) ≈ 3 * a_fcc + 1.2 atol=1e-12
        @test abs(dot(slab100.cell[:, 1], slab100.cell[:, 3])) < 1e-11
        @test abs(dot(slab100.cell[:, 2], slab100.cell[:, 3])) < 1e-11

        slab111 = MF.miller_slab(fcc, (1, 1, 1); layers = 2, vacuum_nm = 1.0)
        @test length(slab111.species) > 0
        # c-vector is perpendicular to a and b
        @test abs(dot(slab111.cell[:, 1], slab111.cell[:, 3])) < 1e-11
        @test abs(dot(slab111.cell[:, 2], slab111.cell[:, 3])) < 1e-11

        # 4e. assemble_interface
        low_cell = [0.40 0.00 0.00; 0.00 0.40 0.00; 0.00 0.00 0.50]
        up_cell  = [0.40 0.00 0.00; 0.00 0.40 0.00; 0.00 0.00 0.40]
        low = MF.Crystal([0.10 0.25; 0.10 0.25; 0.05 0.45], low_cell, ["Cu", "Cu"];
                         movable = Bool[false true; false true; false true])
        up  = MF.Crystal([0.15 0.30; 0.15 0.30; 0.05 0.35], up_cell, ["Ag", "Ag"])
        iface = MF.assemble_interface(low, up; gap_nm = 0.25, vacuum_nm = 0.8)
        @test iface.species == ["Cu", "Cu", "Ag", "Ag"]
        @test iface.cell[3, 3] ≈ 0.50 + 0.40 + 2 * 0.25 + 0.8 atol=1e-12
        @test iface.positions[3, 3] - iface.positions[3, 2] ≈ (0.50 + 0.25 + 0.05) - 0.45 atol=1e-12
        @test iface.movable[:, 1] == [false, false, false]
        @test iface.movable[:, 3] == [true, true, true]
    end
end

@testset "5. All 5 water models: box properties, M-site chain rule & triclinic FD4, NIST SPC/E" begin
    models = (:tip3p, :spce, :tip4p_ew, :tip4p_2005, :opc)
    for mname in models
        wb = WM.build_water_box_model(mname, 2; density_g_cm3 = 1.0, seed = 7)
        spec = wb.spec
        n_mol = 8
        @test length(wb.water_triples) == n_mol
        @test abs(sum(wb.charges)) < 1e-12
        @test maximum(abs, C.constraint_residuals(wb.constraints, wb.q, wb.box)) < 1e-12

        for m in 1:n_mol
            iO, iH1, iH2 = wb.water_triples[m]
            @test wb.masses[iO] == spec.oxygen_mass_da
            @test wb.masses[iH1] == spec.hydrogen_mass_da
            @test wb.masses[iH2] == spec.hydrogen_mass_da
            @test wb.charges[iH1] == spec.hydrogen_charge_e
            @test wb.charges[iH2] == spec.hydrogen_charge_e

            d1 = T.unwrap_displacement(wb.box, wb.q, iH1, iO)
            d2 = T.unwrap_displacement(wb.box, wb.q, iH2, iO)
            dhh = T.unwrap_displacement(wb.box, wb.q, iH2, iH1)
            r1 = sqrt(T.norm2(d1)); r2 = sqrt(T.norm2(d2)); rhh = sqrt(T.norm2(dhh))
            @test r1 ≈ spec.oh_nm atol=1e-12
            @test r2 ≈ spec.oh_nm atol=1e-12
            @test rhh ≈ spec.hh_nm atol=1e-12
            ang = acos(clamp((d1.x*d2.x + d1.y*d2.y + d1.z*d2.z) / (r1 * r2), -1.0, 1.0))
            @test ang ≈ spec.angle_rad atol=1e-12

            if spec.is_four_site
                @test wb.charges[iO] == 0.0
                ms = wb.m_site_specs[m]
                @test wb.charges[ms.msite] == spec.oxygen_charge_e
                @test wb.masses[ms.msite] == 0.0
                rM_exp = wb.q[:, iO] .+ spec.hydrogen_weight .* ([d1.x, d1.y, d1.z] .+ [d2.x, d2.y, d2.z])
                @test wb.q[:, ms.msite] ≈ rM_exp atol=1e-13
            else
                @test wb.charges[iO] == spec.oxygen_charge_e
            end
        end

        # Triclinic box-derivative & M-site chain-rule force FD4 (< 1e-8) using real coordinates
        L = wb.box.L[1] + 0.6
        H_tric = [L     0.15*L 0.07*L;
                  0.0   0.95*L 0.12*L;
                  0.0   0.0    0.98*L]
        tric = T.TriclinicBox(H_tric)
        q_real = wb.q[:, 1:(3 * n_mol)]
        wf = WM.WaterNonbondedFactor(spec, wb.water_triples, wb.m_site_specs;
                                     lj_mode = :lfs, coulomb_mode = :shifted, rcut = 0.75)
        @test RS.box_derivative_support(wf) === nothing
        _check_forces_and_box_fd4(wf, q_real, tric, CHEM_UNITS)

        # Parameter gradients FD4
        ctx_real = F.Context(tric, CHEM_UNITS, 3 * n_mol)
        pg = WM.evaluate_parameter_gradients!(wf, q_real, ctx_real)
        _check_scalar_param_fd4(qh -> begin
                                    sp_p = WM.WaterModelSpec(spec.name, spec.label, spec.openmm_xml, spec.oh_nm, spec.angle_rad, qh, spec.sigma_nm, spec.epsilon_kj_mol, spec.oxygen_mass_da, spec.hydrogen_mass_da, spec.hydrogen_weight)
                                    WM.WaterNonbondedFactor(sp_p, wb.water_triples, wb.m_site_specs; lj_mode = :lfs, coulomb_mode = :shifted, rcut = 0.75)
                                end, pg.gradients[:hydrogen_charge_e], spec.hydrogen_charge_e, q_real, ctx_real; h = 1e-4)
        _check_scalar_param_fd4(sig -> begin
                                    sp_p = WM.WaterModelSpec(spec.name, spec.label, spec.openmm_xml, spec.oh_nm, spec.angle_rad, spec.hydrogen_charge_e, sig, spec.epsilon_kj_mol, spec.oxygen_mass_da, spec.hydrogen_mass_da, spec.hydrogen_weight)
                                    WM.WaterNonbondedFactor(sp_p, wb.water_triples, wb.m_site_specs; lj_mode = :lfs, coulomb_mode = :shifted, rcut = 0.75)
                                end, pg.gradients[:sigma_nm], spec.sigma_nm, q_real, ctx_real)
        _check_scalar_param_fd4(eps -> begin
                                    sp_p = WM.WaterModelSpec(spec.name, spec.label, spec.openmm_xml, spec.oh_nm, spec.angle_rad, spec.hydrogen_charge_e, spec.sigma_nm, eps, spec.oxygen_mass_da, spec.hydrogen_mass_da, spec.hydrogen_weight)
                                    WM.WaterNonbondedFactor(sp_p, wb.water_triples, wb.m_site_specs; lj_mode = :lfs, coulomb_mode = :shifted, rcut = 0.75)
                                end, pg.gradients[:epsilon_kj_mol], spec.epsilon_kj_mol, q_real, ctx_real)
    end

    # NIST SPC/E static oxygen dispersion verification against all 4 committed files (< 5e-6 rel error)
    ver_dir = normpath(joinpath(@__DIR__, "..", "experiments", "verification"))
    nist_spec = WM.WaterModelSpec(:nist_spce, "NIST SPC/E", "spce.xml",
                                  0.1, 1.91061193216, 0.4238,
                                  WM.NIST_SPCE_SIGMA_NM, WM.NIST_SPCE_EPSILON_KJ_MOL,
                                  15.99943, 1.007947, 0.0)
    # NIST published 6-sig-fig config 1 oxygen LJ dispersion and LRC in Kelvin
    nist_config1_disp_K = 9.95387e4
    nist_config1_lrc_K  = -8.23715e2

    for cfg_idx in 1:4
        cfg_path = joinpath(ver_dir, "spce_sample_config_periodic$(cfg_idx).txt")
        @test isfile(cfg_path)
        L_A, nw, q_A, oxy = _load_nist_spce(cfg_path)
        box_A  = T.OrthorhombicBox(Tuple(L_A))
        q_nm   = 0.1 .* q_A
        box_nm = T.OrthorhombicBox(Tuple(0.1 .* L_A))

        res_K  = WM.nist_spce_oxygen_dispersion(q_A, box_A; oxygen_indices = oxy, unit = :kelvin)
        res_kj = WM.nist_spce_static_dispersion(q_nm, box_nm; oxygen_indices = oxy, unit = :kj_mol)
        @test abs(res_kj.dispersion - res_K.dispersion * WM.KB_KJ_MOL_K) / abs(res_kj.dispersion) < 1e-13
        @test abs(res_kj.lrc - res_K.lrc * WM.KB_KJ_MOL_K) / abs(res_kj.lrc) < 1e-13

        # Independent direct evaluation via WaterNonbondedFactor(nist_spec, ...; lj_mode=:trunc, coulomb_mode=:lj_only)
        wf_nist = WM.WaterNonbondedFactor(nist_spec, nw; lj_mode = :trunc, coulomb_mode = :lj_only, rcut = 1.0)
        F_nist = zeros(3, 3 * nw)
        u_wf_kj = F.evaluate!(F_nist, wf_nist, q_nm, F.Context(box_nm, CHEM_UNITS, 3 * nw))
        rel_err = abs(res_kj.dispersion - u_wf_kj) / abs(u_wf_kj)
        @test rel_err < 5e-6

        if cfg_idx == 1
            @test abs(res_K.dispersion - nist_config1_disp_K) / nist_config1_disp_K < 5e-6
            @test abs(res_K.lrc - nist_config1_lrc_K) / abs(nist_config1_lrc_K) < 5e-6
        end
    end
end

end # @testset
