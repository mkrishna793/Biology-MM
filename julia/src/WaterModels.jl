"""
`WaterModels` — Exact 3-site and 4-site rigid water force-field templates
(`:tip3p`, `:spce`, `:tip4p_ew`, `:tip4p_2005`, `:opc`), water-box builders,
exact 4-site M-site placement and chain-rule force redistribution,
`WaterNonbondedFactor` (O-O LJ + exact/shifted/erfc/PME Coulomb with intramolecular
exclusions and exact triclinic `G`), and NIST SPC/E static oxygen dispersion helpers.

Conventions match `FoundationCore`:
* `q, F` are `3 × N` `Matrix{Float64}`, `F = -∂U/∂q`.
* `h` columns are lattice vectors, `G = ∂U/∂h|_s`, virial `Ξ = -h * G'`.
* Units: `kJ/mol`, `nm`, `ps`, `Da`, `e`.
"""
module WaterModels

using LinearAlgebra
using Random

const _PARENT = parentmodule(@__MODULE__)
if isdefined(_PARENT, :Types) && isdefined(_PARENT, :Factors) &&
   isdefined(_PARENT, :Constraints) && isdefined(_PARENT, :PME)
    using ..Types
    using ..Factors
    using ..Constraints
    using ..PME
    const _HAS_RS = isdefined(_PARENT, :ResolvedSystem)
    const _HAS_PG = isdefined(_PARENT, :ParameterGradients)
    if _HAS_RS
        import ..ResolvedSystem
        import ..ResolvedSystem: accumulate_box_derivative!
    end
    if _HAS_PG
        import ..ParameterGradients: evaluate_parameter_gradients!
    end
else
    using FoundationCore.Types
    using FoundationCore.Factors
    using FoundationCore.Constraints
    using FoundationCore.PME
    import FoundationCore.ResolvedSystem
    import FoundationCore.ResolvedSystem: accumulate_box_derivative!
    import FoundationCore.ParameterGradients: evaluate_parameter_gradients!
    const _HAS_RS = true
    const _HAS_PG = true
end

if !@isdefined(accumulate_box_derivative!)
    function accumulate_box_derivative! end
end
if !@isdefined(evaluate_parameter_gradients!)
    function evaluate_parameter_gradients! end
end

export COULOMB_PREFACTOR, KB_KJ_MOL_K, AVOGADRO,
       WaterModelSpec, WATER_MODELS, water_model, monomer_coordinates_nm,
       MSiteSpec, place_water_msites!, place_water_msites, redistribute_water_msite_forces!,
       build_water_box_model,
       WaterNonbondedFactor, accumulate_box_derivative!, evaluate_parameter_gradients!,
       NIST_SPCE_SIGMA_NM, NIST_SPCE_EPSILON_K, NIST_SPCE_EPSILON_KJ_MOL, NIST_KCOUL_K_A,
       nist_spce_oxygen_dispersion, nist_spce_static_dispersion

const COULOMB_PREFACTOR = 138.93545764438198
const KB_KJ_MOL_K = 0.00831446261815324
const AVOGADRO = 6.02214076e23

# NIST SPC/E verification constants (matching julia/experiments/verification/nist_spce.jl)
const NIST_SPCE_SIGMA_NM = 0.316555789
const NIST_SPCE_EPSILON_K = 78.19743111
const NIST_SPCE_EPSILON_KJ_MOL = 78.19743111 * KB_KJ_MOL_K
const NIST_KCOUL_K_A = 1.0e10 * (1.602176565e-19)^2 / (4pi * 8.854187817e-12 * 1.3806488e-23)

_erfc(x::Float64) = ccall(:erfc, Cdouble, (Cdouble,), x)

# ---------------------------------------------------------------------------
# 1. Rigid Water Model Specifications
# ---------------------------------------------------------------------------

"""
    WaterModelSpec

Immutable parameter record for a rigid 3-site or 4-site water model in `(nm, kJ/mol, Da, e)`.
For 4-site models, the M-site sits at `r_M = r_O + hydrogen_weight * (d_{OH1} + d_{OH2})`.
"""
struct WaterModelSpec
    name::Symbol
    label::String
    openmm_xml::String
    oh_nm::Float64
    angle_rad::Float64
    hh_nm::Float64
    hydrogen_charge_e::Float64
    oxygen_charge_e::Float64
    sigma_nm::Float64
    epsilon_kj_mol::Float64
    oxygen_mass_da::Float64
    hydrogen_mass_da::Float64
    hydrogen_weight::Float64
    is_four_site::Bool

    function WaterModelSpec(name::Symbol, label::String, openmm_xml::String,
                            oh_nm::Real, angle_rad::Real, hydrogen_charge_e::Real,
                            sigma_nm::Real, epsilon_kj_mol::Real,
                            oxygen_mass_da::Real, hydrogen_mass_da::Real,
                            hydrogen_weight::Real = 0.0)
        oh  = Float64(oh_nm)
        ang = Float64(angle_rad)
        qh  = Float64(hydrogen_charge_e)
        sig = Float64(sigma_nm)
        eps = Float64(epsilon_kj_mol)
        mo  = Float64(oxygen_mass_da)
        mh  = Float64(hydrogen_mass_da)
        hw  = Float64(hydrogen_weight)
        vals = (oh, ang, qh, sig, eps, mo, mh)
        (all(isfinite, vals) && minimum(vals) > 0.0 && ang < pi &&
         isfinite(hw) && 0.0 <= hw < 0.5) ||
            throw(ArgumentError("invalid rigid water model parameters for $name"))
        hh = 2.0 * oh * sin(0.5 * ang)
        qo = -2.0 * qh
        return new(name, label, openmm_xml, oh, ang, hh, qh, qo, sig, eps, mo, mh, hw, hw > 0.0)
    end
end

const WATER_MODELS = Dict{Symbol,WaterModelSpec}(
    :tip3p => WaterModelSpec(
        :tip3p, "TIP3P", "tip3p.xml",
        0.09572, 1.82421813418, 0.417,
        0.31507524065751241, 0.635968,
        15.99943, 1.007947, 0.0
    ),
    :spce => WaterModelSpec(
        :spce, "SPC/E", "spce.xml",
        0.1, 1.91061193216, 0.4238,
        0.31657195050398818, 0.6497752,
        15.99943, 1.007947, 0.0
    ),
    :tip4p_ew => WaterModelSpec(
        :tip4p_ew, "TIP4P-Ew", "tip4pew.xml",
        0.09572, 1.82421813418, 0.52422,
        0.316435, 0.680946,
        15.99943, 1.007947, 0.106676721
    ),
    :tip4p_2005 => WaterModelSpec(
        :tip4p_2005, "TIP4P/2005", "charmm36/tip4p2005.xml",
        0.09572, 1.8242181341844732, 0.5564,
        0.3158414135551131, 0.7748768,
        15.9994, 1.008,
        0.01546 / (2.0 * 0.09572 * cos(1.8242181341844732 / 2.0))
    ),
    :opc => WaterModelSpec(
        :opc, "OPC", "opc.xml",
        0.087243313, 1.8081424254418306, 0.679142,
        0.3166552081964338, 0.8903586015920001,
        16.0, 1.008, 0.1477206094707121
    ),
)

const _MODEL_ALIASES = Dict{String,Symbol}(
    "tip3p"      => :tip3p,
    "spce"       => :spce,
    "tip4pew"    => :tip4p_ew,
    "tip4p2005"  => :tip4p_2005,
    "opc"        => :opc,
)

"""
    water_model(name::Union{Symbol,AbstractString}) -> WaterModelSpec

Look up one of the 5 standard rigid water models: `:tip3p`, `:spce`, `:tip4p_ew`,
`:tip4p_2005`, `:opc`.
"""
function water_model(name::Symbol)
    haskey(WATER_MODELS, name) && return WATER_MODELS[name]
    return water_model(String(name))
end

function water_model(name::AbstractString)
    key = replace(lowercase(strip(name)), r"[-/_ ]" => "")
    sym = get(_MODEL_ALIASES, key, nothing)
    sym === nothing && throw(ArgumentError("unknown water model '$name'; supported: :tip3p, :spce, :tip4p_ew, :tip4p_2005, :opc"))
    return WATER_MODELS[sym]
end

"""
    monomer_coordinates_nm(spec::WaterModelSpec) -> Matrix{Float64} (3×3)

Return an `(O, H1, H2)` monomer with `O` at the origin and bisector along `+x`.
"""
function monomer_coordinates_nm(spec::WaterModelSpec)
    x = spec.oh_nm * cos(0.5 * spec.angle_rad)
    y = spec.oh_nm * sin(0.5 * spec.angle_rad)
    return [0.0 x x;
            0.0 y -y;
            0.0 0.0 0.0]
end

# ---------------------------------------------------------------------------
# 2. 4-Site M-Site Placement & Exact Chain-Rule Force Redistribution
# ---------------------------------------------------------------------------

"""
    MSiteSpec(oxygen, h1, h2, msite, weight)

4-site water virtual M-site specification:
`r_M = r_O + weight * (d_{OH1} + d_{OH2}) = (1 - 2*weight) r_O + weight * r_H1 + weight * r_H2`
(with `d_{OH1}`, `d_{OH2}` minimum-imaged).
"""
struct MSiteSpec
    oxygen::Int
    h1::Int
    h2::Int
    msite::Int
    weight::Float64
end

"""
    place_water_msites!(q::AbstractMatrix{Float64}, specs::AbstractVector{MSiteSpec},
                        box::Types.AbstractBox = Types.NoBox()) -> q

Compute and write M-site coordinates in place into `q[:, spec.msite]` using
minimum-imaged O-H vectors.
"""
function place_water_msites!(q::AbstractMatrix{Float64},
                             specs::AbstractVector{MSiteSpec},
                             box::Types.AbstractBox = Types.NoBox())
    size(q, 1) == 3 || throw(ArgumentError("q must be 3×N, got $(size(q))"))
    @inbounds for s in specs
        d1 = Types.unwrap_displacement(box, q, s.h1, s.oxygen)
        d2 = Types.unwrap_displacement(box, q, s.h2, s.oxygen)
        w = s.weight
        q[1, s.msite] = q[1, s.oxygen] + w * (d1.x + d2.x)
        q[2, s.msite] = q[2, s.oxygen] + w * (d1.y + d2.y)
        q[3, s.msite] = q[3, s.oxygen] + w * (d1.z + d2.z)
    end
    return q
end

function place_water_msites(q_real::AbstractMatrix{Float64},
                            specs::AbstractVector{MSiteSpec},
                            box::Types.AbstractBox = Types.NoBox())
    size(q_real, 1) == 3 || throw(ArgumentError("q_real must be 3×N"))
    n_max = isempty(specs) ? size(q_real, 2) : max(size(q_real, 2), maximum(s -> s.msite, specs))
    q_all = zeros(Float64, 3, n_max)
    q_all[:, 1:size(q_real, 2)] .= q_real
    place_water_msites!(q_all, specs, box)
    return q_all
end

"""
    redistribute_water_msite_forces!(F::AbstractMatrix{Float64}, specs::AbstractVector{MSiteSpec}) -> F

Apply the exact transpose Jacobian of `r_M = (1 - 2w) r_O + w r_H1 + w r_H2`:
`F_O += (1 - 2w) F_M`, `F_H1 += w F_M`, `F_H2 += w F_M`, and zeros `F_M`.
"""
function redistribute_water_msite_forces!(F::AbstractMatrix{Float64},
                                          specs::AbstractVector{MSiteSpec})
    size(F, 1) == 3 || throw(ArgumentError("F must be 3×N, got $(size(F))"))
    @inbounds for s in specs
        w = s.weight
        wo = 1.0 - 2.0 * w
        fx = F[1, s.msite]
        fy = F[2, s.msite]
        fz = F[3, s.msite]
        F[1, s.oxygen] += wo * fx; F[2, s.oxygen] += wo * fy; F[3, s.oxygen] += wo * fz
        F[1, s.h1]     += w * fx;  F[2, s.h1]     += w * fy;  F[3, s.h1]     += w * fz
        F[1, s.h2]     += w * fx;  F[2, s.h2]     += w * fy;  F[3, s.h2]     += w * fz
        F[1, s.msite]   = 0.0;     F[2, s.msite]   = 0.0;     F[3, s.msite]   = 0.0
    end
    return F
end

# ---------------------------------------------------------------------------
# 3. Water Box Builder
# ---------------------------------------------------------------------------

function _random_rotation(rng::AbstractRNG)
    w, x, y, z = randn(rng, 4)
    n = sqrt(w * w + x * x + y * y + z * z)
    w /= n; x /= n; y /= n; z /= n
    return [1.0 - 2.0*(y*y + z*z)  2.0*(x*y - w*z)        2.0*(x*z + w*y);
            2.0*(x*y + w*z)        1.0 - 2.0*(x*x + z*z)  2.0*(y*z - w*x);
            2.0*(x*z - w*y)        2.0*(y*z + w*x)        1.0 - 2.0*(x*x + y*y)]
end

"""
    build_water_box_model(name::Union{Symbol,AbstractString}, n_side::Int;
                          density_g_cm3::Real=1.0, seed::Integer=1)
        -> (q, masses, charges, sigma, epsilon, water_triples, m_site_specs, constraints, box)

Build an `n_side × n_side × n_side` cubic periodic water box for model `name` at
`density_g_cm3`. Real `(O, H1, H2)` triplets occupy columns `1:(3*N_mol)`, and for
4-site models, massless M-sites occupy `(3*N_mol + 1):(4*N_mol)` with positions placed
via `place_water_msites!`.
"""
function build_water_box_model(name::Union{Symbol,AbstractString}, n_side::Int;
                               density_g_cm3::Real = 1.0,
                               seed::Integer = 1)
    n_side >= 1 || throw(ArgumentError("n_side must be >= 1, got $n_side"))
    rho = Float64(density_g_cm3)
    (isfinite(rho) && rho > 0.0) || throw(ArgumentError("density_g_cm3 must be positive"))
    spec = water_model(name)

    n_mol = n_side^3
    m_mol = spec.oxygen_mass_da + 2.0 * spec.hydrogen_mass_da
    v_mol = m_mol / (rho * AVOGADRO) * 1.0e21 # nm^3
    a = cbrt(v_mol)
    L = n_side * a
    box = Types.OrthorhombicBox((L, L, L))

    n_real = 3 * n_mol
    n_total = spec.is_four_site ? 4 * n_mol : n_real

    q = zeros(Float64, 3, n_total)
    masses  = zeros(Float64, n_total)
    charges = zeros(Float64, n_total)
    sigma   = zeros(Float64, n_total)
    epsilon = zeros(Float64, n_total)
    water_triples = Vector{NTuple{3,Int}}(undef, n_mol)
    m_site_specs  = MSiteSpec[]
    raw_constraints = Tuple{Int,Int,Float64}[]
    sizehint!(raw_constraints, 3 * n_mol)

    rng = MersenneTwister(Int(seed))
    mono = monomer_coordinates_nm(spec)

    mol_idx = 0
    for iz in 0:(n_side - 1), iy in 0:(n_side - 1), ix in 0:(n_side - 1)
        mol_idx += 1
        o_pos = Float64[(ix + 0.5) * a, (iy + 0.5) * a, (iz + 0.5) * a]
        R = _random_rotation(rng)
        pts = o_pos .+ R * mono

        iO  = 3 * mol_idx - 2
        iH1 = 3 * mol_idx - 1
        iH2 = 3 * mol_idx

        q[:, iO]  .= pts[:, 1]
        q[:, iH1] .= pts[:, 2]
        q[:, iH2] .= pts[:, 3]

        masses[iO]  = spec.oxygen_mass_da
        masses[iH1] = spec.hydrogen_mass_da
        masses[iH2] = spec.hydrogen_mass_da

        sigma[iO]   = spec.sigma_nm
        epsilon[iO] = spec.epsilon_kj_mol

        charges[iH1] = spec.hydrogen_charge_e
        charges[iH2] = spec.hydrogen_charge_e
        if spec.is_four_site
            iM = n_real + mol_idx
            charges[iO] = 0.0
            charges[iM] = spec.oxygen_charge_e
            push!(m_site_specs, MSiteSpec(iO, iH1, iH2, iM, spec.hydrogen_weight))
        else
            charges[iO] = spec.oxygen_charge_e
        end

        water_triples[mol_idx] = (iO, iH1, iH2)
        push!(raw_constraints, (iO, iH1, spec.oh_nm))
        push!(raw_constraints, (iO, iH2, spec.oh_nm))
        push!(raw_constraints, (iH1, iH2, spec.hh_nm))
    end

    if spec.is_four_site
        place_water_msites!(q, m_site_specs, box)
    end
    constraints = Constraints.CoupledConstraintSet(n_total, raw_constraints)

    return (
        spec          = spec,
        q             = q,
        masses        = masses,
        charges       = charges,
        sigma         = sigma,
        epsilon       = epsilon,
        water_triples = water_triples,
        m_site_specs  = m_site_specs,
        constraints   = constraints,
        box           = box,
    )
end

# ---------------------------------------------------------------------------
# 4. WaterNonbondedFactor (O-O LJ + Exact / Shifted / Erfc / PME Coulomb)
# ---------------------------------------------------------------------------

"""
    WaterNonbondedFactor(spec::WaterModelSpec, water_triples, m_site_specs=MSiteSpec[];
                         lj_mode=:none, coulomb_mode=:none, rcut=Inf, alpha=0.0,
                         coulomb_prefactor=COULOMB_PREFACTOR, pme_factor=nothing)

Intermolecular nonbonded water factor with exact intramolecular exclusions:
* O-O Lennard-Jones 12-6 with `lj_mode in (:none, :trunc, :shift, :lfs)`.
* Site-site Coulomb with `coulomb_mode in (:none, :trunc, :shifted, :erfc, :pme, :lj_only)`.
  - `:none`: bare `k * q_i * q_j / r` (all-pairs MIC or non-periodic)
  - `:shifted`: C1 force-shifted `k * q_i * q_j * (1/r - 1/rcut + (r - rcut)/rcut^2)` for `r < rcut`
  - `:erfc`: damped Ewald real-space `k * q_i * q_j * erfc(alpha * r) / r` for `r < rcut`
  - `:pme`: delegates Coulomb to `PME.PMEFactor` (with intramolecular `PairCorrections`)
  - `:lj_only`: O-O LJ only (when caller evaluates PME separately).

Accepts either `3 * n_mol` real-atom coordinates (automatically placing 4-site M-sites
and redistributing forces back to `(O, H1, H2)`) or `4 * n_mol` full-site coordinates.
"""
struct WaterNonbondedFactor <: Factors.AbstractFactor
    spec::WaterModelSpec
    water_triples::Vector{NTuple{3,Int}}
    m_site_specs::Vector{MSiteSpec}
    charged_triples::Vector{NTuple{3,Int}}
    lj_mode::Symbol
    coulomb_mode::Symbol
    rcut::Float64
    alpha::Float64
    coulomb_prefactor::Float64
    pme_factor::Union{Nothing,PME.PMEFactor}
    n_real::Int
    n_sites::Int

    function WaterNonbondedFactor(spec::WaterModelSpec,
                                  water_triples::AbstractVector{NTuple{3,Int}},
                                  m_site_specs::AbstractVector{MSiteSpec} = MSiteSpec[];
                                  lj_mode::Symbol = :none,
                                  coulomb_mode::Symbol = :none,
                                  rcut::Real = Inf,
                                  alpha::Real = 0.0,
                                  coulomb_prefactor::Real = COULOMB_PREFACTOR,
                                  pme_factor::Union{Nothing,PME.PMEFactor} = nothing)
        n_mol = length(water_triples)
        n_mol >= 1 || throw(ArgumentError("water_triples must be non-empty"))
        lj_mode in (:none, :trunc, :shift, :lfs) ||
            throw(ArgumentError("unknown lj_mode :$lj_mode"))
        coulomb_mode in (:none, :trunc, :shifted, :erfc, :pme, :lj_only) ||
            throw(ArgumentError("unknown coulomb_mode :$coulomb_mode"))
        rc = Float64(rcut)
        alp = Float64(alpha)
        k_c = Float64(coulomb_prefactor)
        isfinite(k_c) && k_c >= 0.0 || throw(ArgumentError("coulomb_prefactor must be non-negative"))
        if lj_mode !== :none || coulomb_mode in (:trunc, :shifted, :erfc)
            (isfinite(rc) && rc > 0.0) || throw(ArgumentError("rcut must be finite and positive for mode $lj_mode / $coulomb_mode"))
        end
        if coulomb_mode === :erfc
            (isfinite(alp) && alp > 0.0) || throw(ArgumentError("alpha must be positive for :erfc"))
        end
        if coulomb_mode === :pme && pme_factor === nothing
            throw(ArgumentError("coulomb_mode=:pme requires a PME.PMEFactor via pme_factor=..."))
        end

        triples = NTuple{3,Int}[t for t in water_triples]
        mspecs  = MSiteSpec[s for s in m_site_specs]
        if spec.is_four_site && length(mspecs) != n_mol
            throw(ArgumentError("4-site model $(spec.name) requires $(n_mol) MSiteSpecs, got $(length(mspecs))"))
        end
        n_real = 3 * n_mol
        n_sites = spec.is_four_site ? 4 * n_mol : n_real

        charged = Vector{NTuple{3,Int}}(undef, n_mol)
        if spec.is_four_site
            for m in 1:n_mol
                t = triples[m]
                ms = mspecs[m]
                charged[m] = (ms.msite, t[2], t[3])
            end
        else
            copyto!(charged, triples)
        end

        return new(spec, triples, mspecs, charged, lj_mode, coulomb_mode, rc, alp, k_c,
                   pme_factor, n_real, n_sites)
    end
end

function WaterNonbondedFactor(spec::WaterModelSpec, n_waters::Int; kwargs...)
    n_waters >= 1 || throw(ArgumentError("n_waters must be >= 1"))
    triples = [(3m - 2, 3m - 1, 3m) for m in 1:n_waters]
    mspecs = spec.is_four_site ?
             [MSiteSpec(3m - 2, 3m - 1, 3m, 3 * n_waters + m, spec.hydrogen_weight) for m in 1:n_waters] :
             MSiteSpec[]
    return WaterNonbondedFactor(spec, triples, mspecs; kwargs...)
end

Factors.factor_support_size(f::WaterNonbondedFactor) = f.n_sites
Factors.read_support(f::WaterNonbondedFactor) = Tuple(1:f.n_sites)
Factors.is_local(::WaterNonbondedFactor) = false
Factors.force_consistent(f::WaterNonbondedFactor) =
    (f.lj_mode in (:none, :lfs)) && (f.coulomb_mode in (:none, :shifted, :pme, :lj_only))

@inline function _frac_disp(::Types.NoBox, ::Float64, ::Float64, ::Float64)
    throw(Types.UnsupportedGeometry("box derivative requires a periodic box"))
end

@inline function _frac_disp(b::Types.OrthorhombicBox, dx::Float64, dy::Float64, dz::Float64)
    L = b.L
    return (dx / L[1], dy / L[2], dz / L[3])
end

@inline function _frac_disp(b::Types.TriclinicBox, dx::Float64, dy::Float64, dz::Float64)
    M = b.Hinv
    return (M[1, 1] * dx + M[1, 2] * dy + M[1, 3] * dz,
            M[2, 1] * dx + M[2, 2] * dy + M[2, 3] * dz,
            M[3, 1] * dx + M[3, 2] * dy + M[3, 3] * dz)
end

@inline function _outer_add!(G::AbstractMatrix{Float64}, c::Float64,
                             dx::Float64, dy::Float64, dz::Float64,
                             w::NTuple{3,Float64})
    gx = c * dx; gy = c * dy; gz = c * dz
    @inbounds begin
        G[1, 1] += gx * w[1]; G[1, 2] += gx * w[2]; G[1, 3] += gx * w[3]
        G[2, 1] += gy * w[1]; G[2, 2] += gy * w[2]; G[2, 3] += gy * w[3]
        G[3, 1] += gz * w[1]; G[3, 2] += gz * w[2]; G[3, 3] += gz * w[3]
    end
    return nothing
end

@inline function _lj_oo(eps::Float64, sig::Float64, r::Float64, mode::Symbol, rc::Float64)
    if mode !== :none && r >= rc
        return (0.0, 0.0, 0.0)
    end
    u = Factors.lj_energy(eps, sig, r)
    dudr = Factors.lj_dudr(eps, sig, r)
    s6 = (sig / r)^6
    dsig = 24.0 * eps * (2.0 * s6 - 1.0) * s6 / sig
    if mode === :lfs
        uc = Factors.lj_energy(eps, sig, rc)
        duc = Factors.lj_dudr(eps, sig, rc)
        u = u - uc - duc * (r - rc)
        dudr = dudr - duc
        sc6 = (sig / rc)^6
        dsig_c = 24.0 * eps * (2.0 * sc6 - 1.0) * sc6 / sig
        dduc_dsig = 24.0 * eps * (1.0 - 4.0 * sc6) * 6.0 * sc6 / (sig * rc)
        dsig -= dsig_c + dduc_dsig * (r - rc)
    elseif mode === :shift
        u = u - Factors.lj_energy(eps, sig, rc)
        sc6 = (sig / rc)^6
        dsig -= 24.0 * eps * (2.0 * sc6 - 1.0) * sc6 / sig
    end
    return (u, dudr, dsig)
end

@inline function _coul_pair(pref_qij::Float64, r::Float64, r2::Float64,
                            mode::Symbol, rc::Float64, alpha::Float64)
    if mode === :none
        u = pref_qij / r
        dudr_over_r = -u / r2
        return (u, dudr_over_r)
    elseif mode === :trunc
        r >= rc && return (0.0, 0.0)
        u = pref_qij / r
        dudr_over_r = -u / r2
        return (u, dudr_over_r)
    elseif mode === :shifted
        r >= rc && return (0.0, 0.0)
        inv_rc = 1.0 / rc
        inv_rc2 = inv_rc * inv_rc
        u = pref_qij * (1.0 / r - inv_rc + (r - rc) * inv_rc2)
        dudr_over_r = pref_qij * (-1.0 / (r2 * r) + inv_rc2 / r)
        return (u, dudr_over_r)
    elseif mode === :erfc
        r >= rc && return (0.0, 0.0)
        z = alpha * r
        er = _erfc(z)
        er_over_r = er / r
        u = pref_qij * er_over_r
        two_a_sqrtpi = 2.0 * alpha / sqrt(pi)
        dudr_over_r = pref_qij * (-two_a_sqrtpi * exp(-z * z) - er_over_r) / r2
        return (u, dudr_over_r)
    end
    return (0.0, 0.0)
end

function _water_eval_site_core!(F::Union{Nothing,AbstractMatrix{Float64}},
                                G::Union{Nothing,AbstractMatrix{Float64}},
                                f::WaterNonbondedFactor,
                                q_sites::AbstractMatrix{Float64},
                                box::Types.AbstractBox)
    n_mol = length(f.water_triples)
    spec = f.spec
    eps = spec.epsilon_kj_mol
    sig = spec.sigma_nm
    qH = spec.hydrogen_charge_e
    pref = f.coulomb_prefactor * qH * qH
    # 3x3 charge multiplier signs for (M/O, H1, H2) = (-2, +1, +1)
    q_signs = (-2.0, 1.0, 1.0)

    u_lj = 0.0
    u_coul = 0.0
    d_sigma = 0.0

    do_pair_coul = f.coulomb_mode in (:none, :trunc, :shifted, :erfc)

    @inbounds for a in 1:(n_mol - 1)
        iO = f.water_triples[a][1]
        ca = f.charged_triples[a]
        for b in (a + 1):n_mol
            jO = f.water_triples[b][1]
            # O-O Lennard-Jones
            d_oo = Types.unwrap_displacement(box, q_sites, iO, jO)
            r2_oo = Types.norm2(d_oo)
            r2_oo < 1e-24 && return (Inf, 0.0, 0.0)
            r_oo = sqrt(r2_oo)
            ulj, dudr_lj, dsig_pair = _lj_oo(eps, sig, r_oo, f.lj_mode, f.rcut)
            u_lj += ulj
            d_sigma += dsig_pair
            if dudr_lj != 0.0
                c_lj = dudr_lj / r_oo
                if F !== nothing
                    fx = c_lj * d_oo.x; fy = c_lj * d_oo.y; fz = c_lj * d_oo.z
                    F[1, iO] -= fx; F[2, iO] -= fy; F[3, iO] -= fz
                    F[1, jO] += fx; F[2, jO] += fy; F[3, jO] += fz
                end
                if G !== nothing
                    w = _frac_disp(box, d_oo.x, d_oo.y, d_oo.z)
                    _outer_add!(G, c_lj, d_oo.x, d_oo.y, d_oo.z, w)
                end
            end

            # 3x3 Site-site intermolecular Coulomb
            if do_pair_coul
                cb = f.charged_triples[b]
                for p1 in 1:3
                    ia = ca[p1]
                    sa = q_signs[p1]
                    for p2 in 1:3
                        ib = cb[p2]
                        d_c = Types.unwrap_displacement(box, q_sites, ia, ib)
                        r2_c = Types.norm2(d_c)
                        r2_c < 1e-24 && return (Inf, 0.0, 0.0)
                        r_c = sqrt(r2_c)
                        uc, c_coul = _coul_pair(pref * sa * q_signs[p2], r_c, r2_c,
                                                f.coulomb_mode, f.rcut, f.alpha)
                        u_coul += uc
                        if c_coul != 0.0
                            if F !== nothing
                                fx = c_coul * d_c.x; fy = c_coul * d_c.y; fz = c_coul * d_c.z
                                F[1, ia] -= fx; F[2, ia] -= fy; F[3, ia] -= fz
                                F[1, ib] += fx; F[2, ib] += fy; F[3, ib] += fz
                            end
                            if G !== nothing
                                w = _frac_disp(box, d_c.x, d_c.y, d_c.z)
                                _outer_add!(G, c_coul, d_c.x, d_c.y, d_c.z, w)
                            end
                        end
                    end
                end
            end
        end
    end

    if f.coulomb_mode === :pme
        pf = f.pme_factor::PME.PMEFactor
        ctx_pme = Factors.Context(box, Types.Units("water", 1e-9, 1000.0/AVOGADRO,
                                                 1.66053906660e-27, 1.602176634e-19,
                                                 f.coulomb_prefactor, KB_KJ_MOL_K), pf.N)
        if F !== nothing && G !== nothing
            Fp = zeros(Float64, 3, pf.N)
            Gp = zeros(Float64, 3, 3)
            u_coul = PME.pme_factor_energy_forces_box_derivative!(Fp, Gp, pf, q_sites, ctx_pme)
            F .+= Fp
            G .+= Gp
        elseif F !== nothing
            u_coul = Factors.evaluate!(F, pf, q_sites, ctx_pme)
        elseif G !== nothing
            u_coul = PME.pme_factor_energy(pf, q_sites, ctx_pme)
            PME.pme_factor_box_derivative!(G, pf, q_sites, ctx_pme; accumulate=true)
        else
            u_coul = PME.pme_factor_energy(pf, q_sites, ctx_pme)
        end
    end

    return (u_lj, u_coul, d_sigma)
end

function _water_dispatch!(F::Union{Nothing,AbstractMatrix{Float64}},
                          G::Union{Nothing,AbstractMatrix{Float64}},
                          f::WaterNonbondedFactor,
                          q::AbstractMatrix{Float64},
                          ctx::Factors.Context)
    size(q, 1) == 3 || throw(ArgumentError("q must be 3×N, got $(size(q))"))
    N = size(q, 2)
    N == ctx.N || throw(ArgumentError("q atom count $N != ctx.N=$(ctx.N)"))
    all(isfinite, q) || throw(ArgumentError("coordinates must be finite"))

    if f.spec.is_four_site && N == f.n_real
        q_sites = place_water_msites(q, f.m_site_specs, ctx.box)
        F_sites = F === nothing ? nothing : zeros(Float64, 3, f.n_sites)
        u_lj, u_coul, d_sig = _water_eval_site_core!(F_sites, G, f, q_sites, ctx.box)
        if F !== nothing
            redistribute_water_msite_forces!(F_sites, f.m_site_specs)
            F .+= view(F_sites, :, 1:f.n_real)
        end
        return (u_lj, u_coul, d_sig)
    elseif N == f.n_sites
        return _water_eval_site_core!(F, G, f, q, ctx.box)
    else
        throw(ArgumentError("expected $(f.n_sites) sites (or $(f.n_real) real atoms for 4-site), got $N"))
    end
end

function Factors.evaluate!(F::AbstractMatrix{Float64}, f::WaterNonbondedFactor,
                           q::AbstractMatrix{Float64}, ctx::Factors.Context)
    size(F) == size(q) || throw(ArgumentError("F must match q shape $(size(q))"))
    Base.mightalias(F, q) && throw(ArgumentError("force accumulator must not alias q"))
    u_lj, u_coul, _ = _water_dispatch!(F, nothing, f, q, ctx)
    return u_lj + u_coul
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::WaterNonbondedFactor,
                                    q::AbstractMatrix{Float64}, ctx::Factors.Context)
    ctx.box isa Types.NoBox && throw(Types.UnsupportedGeometry("box derivative requires a periodic box"))
    Factors.force_consistent(f) ||
        throw(ArgumentError("WaterNonbondedFactor mode ($(f.lj_mode), $(f.coulomb_mode)) is not force-consistent"))
    size(G) == (3, 3) || throw(ArgumentError("G must be 3×3"))
    _water_dispatch!(nothing, G, f, q, ctx)
    return G
end

function evaluate_parameter_gradients!(F::AbstractMatrix{Float64},
                                       gradients::AbstractDict{Symbol},
                                       f::WaterNonbondedFactor,
                                       q::AbstractMatrix{Float64},
                                       ctx::Factors.Context)
    size(F) == size(q) || throw(ArgumentError("F must match q shape $(size(q))"))
    Base.mightalias(F, q) && throw(ArgumentError("force accumulator must not alias q"))
    fill!(F, 0.0)
    empty!(gradients)
    u_lj, u_coul, d_sig = _water_dispatch!(F, nothing, f, q, ctx)
    gradients[:hydrogen_charge_e] = 2.0 * u_coul / f.spec.hydrogen_charge_e
    gradients[:sigma_nm]          = d_sig
    gradients[:epsilon_kj_mol]    = u_lj / f.spec.epsilon_kj_mol
    return u_lj + u_coul
end

function evaluate_parameter_gradients!(f::WaterNonbondedFactor,
                                       q::AbstractMatrix{Float64},
                                       ctx::Factors.Context)
    F = zeros(Float64, 3, size(q, 2))
    G = ctx.box isa Types.NoBox ? nothing : zeros(Float64, 3, 3)
    grads = Dict{Symbol,Float64}()
    u_lj, u_coul, d_sig = _water_dispatch!(F, G, f, q, ctx)
    grads[:hydrogen_charge_e] = 2.0 * u_coul / f.spec.hydrogen_charge_e
    grads[:sigma_nm]          = d_sig
    grads[:epsilon_kj_mol]    = u_lj / f.spec.epsilon_kj_mol
    return (energy = u_lj + u_coul, forces = F, box_derivative = G, gradients = grads)
end

if _HAS_RS
    ResolvedSystem.box_derivative_support(f::WaterNonbondedFactor) =
        Factors.force_consistent(f) ? nothing : "WaterNonbondedFactor mode ($(f.lj_mode), $(f.coulomb_mode)) is not force-consistent"
end
if isdefined(Factors, :accumulate_box_derivative!)
    Factors.accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::WaterNonbondedFactor,
                                       q::AbstractMatrix{Float64}, ctx::Factors.Context) =
        accumulate_box_derivative!(G, f, q, ctx)
end

# ---------------------------------------------------------------------------
# 5. NIST SPC/E Static Oxygen Dispersion Helper
# ---------------------------------------------------------------------------

"""
    nist_spce_oxygen_dispersion(q::AbstractMatrix{Float64}, box::Types.AbstractBox;
                                oxygen_indices=1:3:size(q,2),
                                rcut_nm::Real=1.0,
                                unit::Symbol=:kj_mol)
        -> (dispersion, lrc, total)

Compute the exact NIST SPC/E static oxygen Lennard-Jones dispersion energy and long-range
isotropic tail correction (`lrc`), matching `julia/experiments/verification/nist_spce.jl`:
* `sigma = 0.316555789 nm` (`3.16555789 Å`),
* `epsilon = 78.19743111 K` (`78.19743111 * KB_KJ_MOL_K kJ/mol`),
* `lrc = 8π * N_w^2 * ε * (σ^12 / (9 r_c^9) - σ^6 / (3 r_c^3)) / V`.

Set `unit = :kelvin` when passing Ångström coordinates (`rcut_nm` interpreted in Å if passed,
or default `rcut_nm=1.0` -> `10.0 Å`), or `unit = :kj_mol` (default) for `nm` coordinates.
"""
function nist_spce_oxygen_dispersion(q::AbstractMatrix{Float64},
                                     box::Types.AbstractBox;
                                     oxygen_indices = 1:3:size(q, 2),
                                     rcut_nm::Real = 1.0,
                                     unit::Symbol = :kj_mol)
    size(q, 1) == 3 || throw(ArgumentError("q must be 3×N"))
    !(box isa Types.NoBox) || throw(Types.UnsupportedGeometry("NIST SPC/E dispersion LRC requires a periodic box"))
    unit in (:kj_mol, :kelvin) || throw(ArgumentError("unit must be :kj_mol or :kelvin"))

    rc = unit === :kelvin && rcut_nm == 1.0 ? 10.0 : Float64(rcut_nm)
    sig = unit === :kelvin ? 3.16555789 : NIST_SPCE_SIGMA_NM
    eps = unit === :kelvin ? NIST_SPCE_EPSILON_K : NIST_SPCE_EPSILON_KJ_MOL

    oxy = collect(Int, oxygen_indices)
    nw = length(oxy)
    nw >= 1 || throw(ArgumentError("oxygen_indices must be non-empty"))

    u_disp = 0.0
    @inbounds for a in 1:(nw - 1)
        ia = oxy[a]
        for b in (a + 1):nw
            ib = oxy[b]
            d = Types.unwrap_displacement(box, q, ia, ib)
            r2 = Types.norm2(d)
            r2 < 1e-24 && throw(ArgumentError("coincident oxygen atoms ($ia, $ib)"))
            r = sqrt(r2)
            r < rc || continue
            sr6 = (sig / r)^6
            u_disp += 4.0 * eps * (sr6 * sr6 - sr6)
        end
    end

    V = Types.box_volume(box)
    u_lrc = 8.0 * pi * (nw * nw) * eps * (sig^12 / (9.0 * rc^9) - sig^6 / (3.0 * rc^3)) / V
    return (dispersion = u_disp, lrc = u_lrc, total = u_disp + u_lrc)
end

const nist_spce_static_dispersion = nist_spce_oxygen_dispersion

end # module WaterModels
