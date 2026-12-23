"""
EnsemblePhysics — Canonical Stochastic Velocity Rescaling (CSVR), matrix-free
LINCS bond constraints, equilibrium Green–Kubo transport estimators, Yeh–Hummer
finite-size diffusion correction, virial pressure tensor, charge current, affine
cell deformation, and Lees–Edwards shear boundary wrapping.

Conventions match `FoundationCore`:
- `q`, `p`, `F` are `3 × N` `Matrix{Float64}` (positions in `nm`, momenta in
  `Da·nm/ps`, forces in `kJ/(mol·nm)`).
- Lattice matrices `h` (`3 × 3`) have lattice vectors as columns; `G = ∂U/∂h|_s`.
- Units: `kJ/mol`, `nm`, `ps`, `Da`, `e`.
"""
module EnsemblePhysics

using FFTW
using LinearAlgebra
using Random
using Statistics

const _PARENT = parentmodule(@__MODULE__)
const _HAS_TYPES = isdefined(_PARENT, :Types) || isdefined(_PARENT, :FoundationCore)
if isdefined(_PARENT, :Types)
    using ..Types
elseif isdefined(_PARENT, :FoundationCore)
    using ..FoundationCore: Types
end

export CSVRThermostat, kinetic_temperature, apply_csvr!,
       LINCSConstraintSet, project_lincs_positions!, project_lincs_velocities!,
       autocorrelation, GreenKuboResult, green_kubo,
       yeh_hummer_diffusion, pressure_tensor_bar, charge_current,
       affine_deform!, lees_edwards_wrap!

const _R_KJ_MOL_K = 0.00831446261815324  # kJ / (mol · K)
const _KB_SI = 1.380649e-23              # J / K
const _NA = 6.02214076e23                # mol⁻¹
const _E_SI = 1.602176634e-19            # C

# ==============================================================================
# 1. CSVR Thermostat (Bussi–Donadio–Parrinello 2007)
# ==============================================================================

"""
    CSVRThermostat(temperature_k, tau_ps; remove_com=true, n_constraints=0)

Exact canonical sampling through velocity rescaling (Bussi, Donadio, &
Parrinello, J. Chem. Phys. 126, 014101, 2007).
"""
struct CSVRThermostat
    temperature_k::Float64
    tau_ps::Float64
    remove_com::Bool
    n_constraints::Int
    function CSVRThermostat(temperature_k::Real, tau_ps::Real;
                            remove_com::Bool = true,
                            n_constraints::Integer = 0,
                            constraints::Union{Nothing,Integer} = nothing)
        T = Float64(temperature_k)
        tau = Float64(tau_ps)
        nc = constraints === nothing ? Int(n_constraints) : Int(constraints)
        (isfinite(T) && T >= 0.0) ||
            throw(ArgumentError("temperature_k must be finite and non-negative, got $T"))
        (isfinite(tau) && tau > 0.0) ||
            throw(ArgumentError("tau_ps must be finite and positive, got $tau"))
        nc >= 0 || throw(ArgumentError("n_constraints must be non-negative, got $nc"))
        new(T, tau, remove_com, nc)
    end
end

@inline function _validate_momenta_masses(p::AbstractMatrix{<:Real},
                                          masses::AbstractVector{<:Real})
    size(p, 1) == 3 || throw(DimensionMismatch("p must be 3 × N, got $(size(p))"))
    N = size(p, 2)
    N >= 1 || throw(ArgumentError("system must have at least 1 particle"))
    length(masses) == N ||
        throw(DimensionMismatch("masses length $(length(masses)) != N=$N"))
    all(isfinite, p) || throw(ArgumentError("momenta must be finite"))
    all(m -> isfinite(m) && m > 0.0, masses) ||
        throw(ArgumentError("masses must be positive and finite"))
    return N
end

function _remove_com_momenta!(p::AbstractMatrix{Float64}, masses::AbstractVector{<:Real})
    N = size(p, 2)
    # Subtract atom 1's velocity first so roundoff in a uniform boost never leaks
    # into internal thermal kinetic energy.
    @inbounds begin
        v1x = p[1, 1] / masses[1]
        v1y = p[2, 1] / masses[1]
        v1z = p[3, 1] / masses[1]
        mx = 0.0; my = 0.0; mz = 0.0; mtot = 0.0
        for i in 1:N
            mi = Float64(masses[i])
            mtot += mi
            mx += p[1, i] - mi * v1x
            my += p[2, i] - mi * v1y
            mz += p[3, i] - mi * v1z
        end
        vcmx = v1x + mx / mtot
        vcmy = v1y + my / mtot
        vcmz = v1z + mz / mtot
        for i in 1:N
            mi = Float64(masses[i])
            p[1, i] -= mi * vcmx
            p[2, i] -= mi * vcmy
            p[3, i] -= mi * vcmz
        end
    end
    return p
end

function _twice_kinetic(p::AbstractMatrix{<:Real}, masses::AbstractVector{<:Real})::Float64
    s = 0.0
    @inbounds for i in axes(p, 2)
        px = Float64(p[1, i]); py = Float64(p[2, i]); pz = Float64(p[3, i])
        s += (px * px + py * py + pz * pz) / Float64(masses[i])
    end
    return s
end

function _twice_kinetic_com_removed(p::AbstractMatrix{<:Real},
                                    masses::AbstractVector{<:Real})::Float64
    N = size(p, 2)
    @inbounds begin
        v1x = Float64(p[1, 1]) / Float64(masses[1])
        v1y = Float64(p[2, 1]) / Float64(masses[1])
        v1z = Float64(p[3, 1]) / Float64(masses[1])
        mx = 0.0; my = 0.0; mz = 0.0; mtot = 0.0
        for i in 1:N
            mi = Float64(masses[i])
            mtot += mi
            mx += Float64(p[1, i]) - mi * v1x
            my += Float64(p[2, i]) - mi * v1y
            mz += Float64(p[3, i]) - mi * v1z
        end
        vcmx = mx / mtot
        vcmy = my / mtot
        vcmz = mz / mtot
        s = 0.0
        for i in 1:N
            mi = Float64(masses[i])
            vx = (Float64(p[1, i]) / mi - v1x) - vcmx
            vy = (Float64(p[2, i]) / mi - v1y) - vcmy
            vz = (Float64(p[3, i]) / mi - v1z) - vcmz
            s += mi * (vx * vx + vy * vy + vz * vz)
        end
        return s
    end
end

"""
    kinetic_temperature(p, masses; dof=nothing, remove_com=nothing, n_constraints=0) -> Float64

Instantaneous kinetic temperature in Kelvin from `3 × N` momenta `p` (`Da·nm/ps`)
and particle `masses` (`Da`).
"""
function kinetic_temperature(p::AbstractMatrix{<:Real},
                             masses::AbstractVector{<:Real};
                             dof::Union{Nothing,Integer} = nothing,
                             remove_com::Union{Nothing,Bool} = nothing,
                             n_constraints::Integer = 0)::Float64
    N = _validate_momenta_masses(p, masses)
    n_constraints >= 0 || throw(ArgumentError("n_constraints must be non-negative"))
    do_com = remove_com === nothing ? (dof === nothing) : remove_com
    eff_dof = dof === nothing ? (3 * N - 3 * Int(do_com) - Int(n_constraints)) : Int(dof)
    eff_dof > 0 || throw(ArgumentError("no thermal degrees of freedom remain (dof=$eff_dof)"))
    twice_k = do_com ? _twice_kinetic_com_removed(p, masses) : _twice_kinetic(p, masses)
    return twice_k / (eff_dof * _R_KJ_MOL_K)
end

# Exact Gamma(alpha, 1) draw for alpha >= 1 via Marsaglia–Tsang (2000)
@inline function _rand_gamma_ge1(rng::AbstractRNG, alpha::Float64)::Float64
    d = alpha - 1.0 / 3.0
    c = 1.0 / sqrt(9.0 * d)
    while true
        x = randn(rng)
        v = 1.0 + c * x
        v <= 0.0 && continue
        v3 = v * v * v
        u = rand(rng)
        x2 = x * x
        if u < 1.0 - 0.0331 * x2 * x2 || log(u) < 0.5 * x2 + d * (1.0 - v3 + log(v3))
            return d * v3
        end
    end
end

# Exact chi-square variate with `df` integer degrees of freedom (no external deps)
@inline function _rand_chisquare(rng::AbstractRNG, df::Int)::Float64
    df <= 0 && return 0.0
    if df == 1
        z = randn(rng)
        return z * z
    elseif df == 2
        return 2.0 * randexp(rng)
    elseif df <= 16
        s = 0.0
        for _ in 1:df
            z = randn(rng)
            s += z * z
        end
        return s
    else
        return 2.0 * _rand_gamma_ge1(rng, 0.5 * df)
    end
end

"""
    apply_csvr!(p, masses, therm::CSVRThermostat, dt, rng) -> Float64

Apply one Bussi–Donadio–Parrinello (2007) global stochastic velocity rescaling
step of duration `dt` (`ps`) in place on `3 × N` momenta `p`. Preserves the exact
canonical kinetic energy distribution and momentum direction (with signed
rescaling when `parallel < 0`), returning `K_after` in `kJ/mol`.
"""
function apply_csvr!(p::AbstractMatrix{Float64},
                     masses::AbstractVector{<:Real},
                     therm::CSVRThermostat,
                     dt::Real,
                     rng::AbstractRNG)::Float64
    N = _validate_momenta_masses(p, masses)
    dt_f = Float64(dt)
    (isfinite(dt_f) && dt_f > 0.0) ||
        throw(ArgumentError("dt must be finite and positive, got $dt_f"))
    dof = 3 * N - 3 * Int(therm.remove_com) - therm.n_constraints
    dof > 0 || throw(ArgumentError("no thermal degrees of freedom remain (dof=$dof)"))

    if therm.remove_com
        _remove_com_momenta!(p, masses)
    end

    twice_k = _twice_kinetic(p, masses)
    rate = dt_f / therm.tau_ps
    decay = exp(-0.5 * rate)

    if therm.temperature_k == 0.0
        p .*= decay
        return 0.5 * _twice_kinetic(p, masses)
    end

    var = -expm1(-rate) * _R_KJ_MOL_K * therm.temperature_k
    if twice_k == 0.0
        therm.n_constraints > 0 &&
            throw(ArgumentError("a constrained cold start requires nonzero tangent momenta"))
        # Draw isotropic Maxwell momenta p_i = sqrt(var * m_i) * N(0, I_3)
        @inbounds for i in 1:N
            s = sqrt(var * Float64(masses[i]))
            p[1, i] = s * randn(rng)
            p[2, i] = s * randn(rng)
            p[3, i] = s * randn(rng)
        end
        if therm.remove_com
            _remove_com_momenta!(p, masses)
        end
        return 0.5 * _twice_kinetic(p, masses)
    end

    sqrt_2k = sqrt(twice_k)
    parallel = decay * sqrt_2k + sqrt(var) * randn(rng)
    perp_sq = dof > 1 ? var * _rand_chisquare(rng, dof - 1) : 0.0
    radius = hypot(parallel, sqrt(perp_sq))
    scale = copysign(radius, parallel) / sqrt_2k
    p .*= scale
    return 0.5 * _twice_kinetic(p, masses)
end

# ==============================================================================
# 2. Matrix-Free LINCS Constraint Solver (Hess et al. 1997)
# ==============================================================================

"""
    LINCSConstraintSet(bonds, lengths_nm; order=4, tol=1e-12, max_iter=20)

Matrix-free LINCS (Hess et al., J. Comput. Chem. 18, 1463, 1997) holonomic bond
constraint set using truncated Neumann series `I + A + ... + A^order` with
rotational correction on `iter > 0`.
"""
struct LINCSConstraintSet
    bonds::Vector{Tuple{Int,Int}}
    lengths_nm::Vector{Float64}
    order::Int
    tol::Float64
    max_iter::Int
    function LINCSConstraintSet(bonds::AbstractVector{Tuple{Int,Int}},
                                lengths_nm::AbstractVector{<:Real};
                                order::Integer = 4,
                                tol::Real = 1e-12,
                                max_iter::Integer = 20)
        M = length(bonds)
        M >= 1 || throw(ArgumentError("at least one bond constraint is required"))
        length(lengths_nm) == M ||
            throw(DimensionMismatch("lengths_nm length $(length(lengths_nm)) != bond count $M"))
        seen = Set{Tuple{Int,Int}}()
        clean_bonds = Vector{Tuple{Int,Int}}(undef, M)
        clean_lens = Vector{Float64}(undef, M)
        for k in 1:M
            i, j = bonds[k]
            (i >= 1 && j >= 1 && i != j) ||
                throw(ArgumentError("invalid bond ($i, $j) at index $k"))
            key = i < j ? (i, j) : (j, i)
            key in seen && throw(ArgumentError("duplicate bond constraint $key"))
            push!(seen, key)
            l = Float64(lengths_nm[k])
            (isfinite(l) && l > 0.0) ||
                throw(ArgumentError("bond length must be positive and finite, got $l"))
            clean_bonds[k] = (Int(i), Int(j))
            clean_lens[k] = l
        end
        ord = Int(order)
        mi = Int(max_iter)
        t = Float64(tol)
        ord >= 1 || throw(ArgumentError("order must be >= 1"))
        mi >= 1 || throw(ArgumentError("max_iter must be >= 1"))
        (isfinite(t) && t > 0.0) || throw(ArgumentError("tol must be positive and finite"))
        new(clean_bonds, clean_lens, ord, t, mi)
    end
end

function LINCSConstraintSet(bonds::AbstractMatrix{<:Integer},
                            lengths_nm::AbstractVector{<:Real};
                            kwargs...)
    size(bonds, 2) == 2 ||
        throw(DimensionMismatch("bond matrix must be M × 2, got $(size(bonds))"))
    pairs = [(Int(bonds[k, 1]), Int(bonds[k, 2])) for k in axes(bonds, 1)]
    return LINCSConstraintSet(pairs, lengths_nm; kwargs...)
end

function LINCSConstraintSet(triples::AbstractVector{<:Tuple{Integer,Integer,Real}};
                            kwargs...)
    pairs = [(Int(t[1]), Int(t[2])) for t in triples]
    lens = [Float64(t[3]) for t in triples]
    return LINCSConstraintSet(pairs, lens; kwargs...)
end

@inline function _lincs_disp(::Nothing, q::AbstractMatrix{<:Real}, i::Int, j::Int)
    @inbounds return (Float64(q[1, i] - q[1, j]),
                      Float64(q[2, i] - q[2, j]),
                      Float64(q[3, i] - q[3, j]))
end

@inline function _lincs_disp(box::AbstractMatrix{<:Real}, q::AbstractMatrix{<:Real}, i::Int, j::Int)
    H = Matrix{Float64}(box)
    size(H) == (3, 3) || throw(DimensionMismatch("box matrix must be 3 × 3"))
    Hinv = inv(H)
    @inbounds begin
        dx = Float64(q[1, i] - q[1, j])
        dy = Float64(q[2, i] - q[2, j])
        dz = Float64(q[3, i] - q[3, j])
    end
    f1 = Hinv[1, 1] * dx + Hinv[1, 2] * dy + Hinv[1, 3] * dz
    f2 = Hinv[2, 1] * dx + Hinv[2, 2] * dy + Hinv[2, 3] * dz
    f3 = Hinv[3, 1] * dx + Hinv[3, 2] * dy + Hinv[3, 3] * dz
    n01 = round(Int, f1); n02 = round(Int, f2); n03 = round(Int, f3)
    bx = dx - (H[1, 1] * n01 + H[1, 2] * n02 + H[1, 3] * n03)
    by = dy - (H[2, 1] * n01 + H[2, 2] * n02 + H[2, 3] * n03)
    bz = dz - (H[3, 1] * n01 + H[3, 2] * n02 + H[3, 3] * n03)
    best2 = bx * bx + by * by + bz * bz
    b0 = sqrt(best2)
    b1 = sqrt(Hinv[1, 1]^2 + Hinv[1, 2]^2 + Hinv[1, 3]^2) * b0
    b2 = sqrt(Hinv[2, 1]^2 + Hinv[2, 2]^2 + Hinv[2, 3]^2) * b0
    b3 = sqrt(Hinv[3, 1]^2 + Hinv[3, 2]^2 + Hinv[3, 3]^2) * b0
    for c in ceil(Int, f3 - b3):floor(Int, f3 + b3),
        b in ceil(Int, f2 - b2):floor(Int, f2 + b2),
        a in ceil(Int, f1 - b1):floor(Int, f1 + b1)
        rx = dx - (H[1, 1] * a + H[1, 2] * b + H[1, 3] * c)
        ry = dy - (H[2, 1] * a + H[2, 2] * b + H[2, 3] * c)
        rz = dz - (H[3, 1] * a + H[3, 2] * b + H[3, 3] * c)
        r2 = rx * rx + ry * ry + rz * rz
        if r2 < best2
            bx, by, bz, best2 = rx, ry, rz, r2
        end
    end
    return (bx, by, bz)
end

if _HAS_TYPES
    @inline function _lincs_disp(box::Types.AbstractBox, q::AbstractMatrix{Float64}, i::Int, j::Int)
        d = Types.unwrap_displacement(box, q, i, j)
        return (d.x, d.y, d.z)
    end
end

function _lincs_prepare(ref::AbstractMatrix{Float64}, masses::AbstractVector{<:Real},
                        lincs::LINCSConstraintSet, box)
    N = _validate_momenta_masses(ref, masses)
    M = length(lincs.bonds)
    inv_m = Vector{Float64}(undef, N)
    @inbounds for a in 1:N
        inv_m[a] = 1.0 / Float64(masses[a])
    end
    u = Matrix{Float64}(undef, 3, M)
    S = Vector{Float64}(undef, M)
    @inbounds for k in 1:M
        i, j = lincs.bonds[k]
        (1 <= i <= N && 1 <= j <= N) ||
            throw(BoundsError("bond ($i, $j) exceeds atom count $N"))
        dx, dy, dz = _lincs_disp(box, ref, i, j)
        nrm = sqrt(dx * dx + dy * dy + dz * dz)
        nrm > 0.0 || throw(ArgumentError("coincident reference atoms ($i, $j) have no bond direction"))
        inv_n = 1.0 / nrm
        u[1, k] = dx * inv_n
        u[2, k] = dy * inv_n
        u[3, k] = dz * inv_n
        S[k] = 1.0 / sqrt(inv_m[i] + inv_m[j])
    end
    return u, S, inv_m
end

# Matrix-free application of M^-1 B^T S * weights into 3×N workspace
function _lincs_scatter!(out::Matrix{Float64}, weights::Vector{Float64},
                        u::Matrix{Float64}, S::Vector{Float64},
                        inv_m::Vector{Float64}, bonds::Vector{Tuple{Int,Int}})
    fill!(out, 0.0)
    @inbounds for k in eachindex(bonds)
        i, j = bonds[k]
        w = weights[k] * S[k]
        wx = w * u[1, k]; wy = w * u[2, k]; wz = w * u[3, k]
        out[1, i] += wx; out[2, i] += wy; out[3, i] += wz
        out[1, j] -= wx; out[2, j] -= wy; out[3, j] -= wz
    end
    @inbounds for a in axes(out, 2)
        im = inv_m[a]
        out[1, a] *= im
        out[2, a] *= im
        out[3, a] *= im
    end
    return out
end

# Matrix-free projection (B * vec)_k = u_k ⋅ (vec_i - vec_j)
function _lincs_project!(out::Vector{Float64}, vec::AbstractMatrix{Float64},
                         u::Matrix{Float64}, bonds::Vector{Tuple{Int,Int}})
    @inbounds for k in eachindex(bonds)
        i, j = bonds[k]
        out[k] = u[1, k] * (vec[1, i] - vec[1, j]) +
                 u[2, k] * (vec[2, i] - vec[2, j]) +
                 u[3, k] * (vec[3, i] - vec[3, j])
    end
    return out
end

# Neumann series (I + A + ... + A^order) where A = I - S (B M^-1 B^T) S
function _lincs_correction!(corr_vec::Matrix{Float64}, residual::Vector{Float64},
                            u::Matrix{Float64}, S::Vector{Float64},
                            inv_m::Vector{Float64}, bonds::Vector{Tuple{Int,Int}},
                            order::Int, term::Vector{Float64},
                            total::Vector{Float64}, proj::Vector{Float64})
    @inbounds for k in eachindex(residual)
        t = S[k] * residual[k]
        term[k] = t
        total[k] = t
    end
    for _ in 1:order
        _lincs_scatter!(corr_vec, term, u, S, inv_m, bonds)
        _lincs_project!(proj, corr_vec, u, bonds)
        @inbounds for k in eachindex(term)
            t = term[k] - S[k] * proj[k]
            term[k] = t
            total[k] += t
        end
    end
    return _lincs_scatter!(corr_vec, total, u, S, inv_m, bonds)
end

"""
    project_lincs_positions!(q, masses, lincs; q_ref=nothing, box=nothing, tol=lincs.tol, max_iter=lincs.max_iter) -> Float64

Project `3 × N` coordinates `q` in place onto the bond constraints in `lincs`
using matrix-free LINCS with rotational refinement. If `q_ref === nothing`, uses
the initial `q` as reference bond directions. Restores `q` and throws if
constraints rotate ≥ 90° or fail to converge. Returns final max bond-length
residual (`nm`).
"""
function project_lincs_positions!(q::AbstractMatrix{Float64},
                                  masses::AbstractVector{<:Real},
                                  lincs::LINCSConstraintSet;
                                  q_ref::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
                                  box = nothing,
                                  tol::Real = lincs.tol,
                                  max_iter::Integer = lincs.max_iter)::Float64
    N = _validate_momenta_masses(q, masses)
    t_f = Float64(tol)
    mi = Int(max_iter)
    (isfinite(t_f) && t_f > 0.0) || throw(ArgumentError("tol must be positive and finite"))
    mi >= 1 || throw(ArgumentError("max_iter must be >= 1"))
    ref = q_ref === nothing ? copy(q) : Matrix{Float64}(q_ref)
    size(ref) == size(q) || throw(DimensionMismatch("q_ref shape $(size(ref)) != $(size(q))"))
    all(isfinite, ref) || throw(ArgumentError("q_ref must be finite"))

    box_parsed = box isa AbstractMatrix ? Matrix{Float64}(box) : box
    u, S, inv_m = _lincs_prepare(ref, masses, lincs, box_parsed)
    M = length(lincs.bonds)
    q0 = copy(q)

    rhs = Vector{Float64}(undef, M)
    term = Vector{Float64}(undef, M)
    total = Vector{Float64}(undef, M)
    proj = Vector{Float64}(undef, M)
    corr = Matrix{Float64}(undef, 3, N)

    try
        max_err = Inf
        for iter in 0:mi
            max_err = 0.0
            @inbounds for k in 1:M
                i, j = lincs.bonds[k]
                dx, dy, dz = _lincs_disp(box_parsed, q, i, j)
                par = u[1, k] * dx + u[2, k] * dy + u[3, k] * dz
                par > 0.0 || error("LINCS bond ($i, $j) turned by at least 90 degrees; reduce timestep")
                d2 = dx * dx + dy * dy + dz * dz
                lk = lincs.lengths_nm[k]
                err = abs(sqrt(d2) - lk)
                err > max_err && (max_err = err)
                if iter == 0
                    rhs[k] = lk - par
                else
                    px = dx - par * u[1, k]
                    py = dy - par * u[2, k]
                    pz = dz - par * u[3, k]
                    sq = lk * lk - (px * px + py * py + pz * pz)
                    sq > 0.0 || error("LINCS excessive rotation on bond ($i, $j); reduce timestep")
                    rhs[k] = sqrt(sq) - par
                end
            end
            max_err <= t_f && return max_err
            iter == mi && break
            _lincs_correction!(corr, rhs, u, S, inv_m, lincs.bonds, lincs.order, term, total, proj)
            q .+= corr
        end
        error("LINCS position projection did not converge within $mi iterations (max error $max_err nm)")
    catch
        copyto!(q, q0)
        rethrow()
    end
end

"""
    project_lincs_velocities!(q, p, masses, lincs; box=nothing, tol=lincs.tol, max_iter=lincs.max_iter) -> Float64

Project `3 × N` momenta `p` in place onto the tangent space of `lincs` bond
constraints at coordinates `q` (`u_k ⋅ (v_i - v_j) = 0`). Restores `p` and
throws on failure. Returns final max radial speed (`nm/ps`).
"""
function project_lincs_velocities!(q::AbstractMatrix{Float64},
                                   p::AbstractMatrix{Float64},
                                   masses::AbstractVector{<:Real},
                                   lincs::LINCSConstraintSet;
                                   box = nothing,
                                   tol::Real = lincs.tol,
                                   max_iter::Integer = lincs.max_iter)::Float64
    N = _validate_momenta_masses(q, masses)
    size(p) == size(q) || throw(DimensionMismatch("p shape $(size(p)) != q shape $(size(q))"))
    all(isfinite, p) || throw(ArgumentError("momenta must be finite"))
    t_f = Float64(tol)
    mi = Int(max_iter)
    (isfinite(t_f) && t_f > 0.0) || throw(ArgumentError("tol must be positive and finite"))
    mi >= 1 || throw(ArgumentError("max_iter must be >= 1"))

    box_parsed = box isa AbstractMatrix ? Matrix{Float64}(box) : box
    u, S, inv_m = _lincs_prepare(q, masses, lincs, box_parsed)
    M = length(lincs.bonds)
    p0 = copy(p)
    v = Matrix{Float64}(undef, 3, N)
    @inbounds for a in 1:N
        im = inv_m[a]
        v[1, a] = p[1, a] * im
        v[2, a] = p[2, a] * im
        v[3, a] = p[3, a] * im
    end

    residual = Vector{Float64}(undef, M)
    term = Vector{Float64}(undef, M)
    total = Vector{Float64}(undef, M)
    proj = Vector{Float64}(undef, M)
    corr = Matrix{Float64}(undef, 3, N)

    try
        max_err = Inf
        for iter in 0:mi
            _lincs_project!(residual, v, u, lincs.bonds)
            max_err = maximum(abs, residual)
            if max_err <= t_f
                @inbounds for a in 1:N
                    ma = Float64(masses[a])
                    p[1, a] = ma * v[1, a]
                    p[2, a] = ma * v[2, a]
                    p[3, a] = ma * v[3, a]
                end
                return max_err
            end
            iter == mi && break
            _lincs_correction!(corr, residual, u, S, inv_m, lincs.bonds, lincs.order, term, total, proj)
            v .-= corr
        end
        error("LINCS velocity projection did not converge within $mi iterations (max error $max_err nm/ps)")
    catch
        copyto!(p, p0)
        rethrow()
    end
end

# ==============================================================================
# 3. Transport & Deformation Physics
# ==============================================================================

"""
    autocorrelation(signal; max_lag=nothing, demean=false, dims=1)

Exact linear FFT autocorrelation normalized by the number of overlapping pairs
`N - k` at lag `k`. Accepts a 1D vector or a 2D array (with time along `dims`).
"""
function autocorrelation(signal::AbstractVector{<:Real};
                         max_lag::Union{Nothing,Integer} = nothing,
                         demean::Bool = false)::Vector{Float64}
    n = length(signal)
    n >= 1 || throw(ArgumentError("signal must be non-empty"))
    x = Float64.(signal)
    all(isfinite, x) || throw(ArgumentError("signal must be finite"))
    ml = max_lag === nothing ? (n - 1) : Int(max_lag)
    (0 <= ml < n) || throw(ArgumentError("max_lag must satisfy 0 <= max_lag < $n"))
    if demean
        x .-= mean(x)
    end
    nfft = nextpow(2, max(1, 2 * n - 1))
    padded = zeros(Float64, nfft)
    copyto!(view(padded, 1:n), x)
    f = rfft(padded)
    sums = irfft(abs2.(f), nfft)
    out = Vector{Float64}(undef, ml + 1)
    @inbounds for k in 0:ml
        out[k + 1] = sums[k + 1] / (n - k)
    end
    return out
end

function autocorrelation(signal::AbstractMatrix{<:Real};
                         max_lag::Union{Nothing,Integer} = nothing,
                         demean::Bool = false,
                         dims::Integer = 1)::Matrix{Float64}
    dims in (1, 2) || throw(ArgumentError("dims must be 1 or 2"))
    all(isfinite, signal) || throw(ArgumentError("signal must be finite"))
    isempty(signal) && throw(ArgumentError("signal must be non-empty"))
    if dims == 1
        n, c = size(signal)
        ml = max_lag === nothing ? (n - 1) : Int(max_lag)
        (0 <= ml < n) || throw(ArgumentError("max_lag must satisfy 0 <= max_lag < $n"))
        out = Matrix{Float64}(undef, ml + 1, c)
        for j in 1:c
            out[:, j] .= autocorrelation(view(signal, :, j); max_lag = ml, demean = demean)
        end
        return out
    else
        c, n = size(signal)
        ml = max_lag === nothing ? (n - 1) : Int(max_lag)
        (0 <= ml < n) || throw(ArgumentError("max_lag must satisfy 0 <= max_lag < $n"))
        out = Matrix{Float64}(undef, c, ml + 1)
        for i in 1:c
            out[i, :] .= autocorrelation(view(signal, i, :); max_lag = ml, demean = demean)
        end
        return out
    end
end

"""
    GreenKuboResult(lags_ps, acf, integral, estimate, [units])

Running Green–Kubo integral result in SI units (`Pa·s` for `:shear`,
`W/(m·K)` for `:thermal`, `S/m` for `:ionic`).
"""
struct GreenKuboResult
    lags_ps::Vector{Float64}
    acf::Vector{Float64}
    integral::Vector{Float64}
    estimate::Float64
    units::String
end

GreenKuboResult(lags_ps::AbstractVector{<:Real}, acf::AbstractVector{<:Real},
                integral::AbstractVector{<:Real}, estimate::Real) =
    GreenKuboResult(Float64.(lags_ps), Float64.(acf), Float64.(integral), Float64(estimate), "")

function _gk_scale_units(kind::Symbol, temperature_k::Float64, volume_nm3::Float64)
    vol_si = volume_nm3 * 1e-27
    kt_si = _KB_SI * temperature_k
    if kind === :shear
        return vol_si * 1e10 / kt_si, "Pa s"
    elseif kind === :thermal
        return (1e6 / _NA)^2 / (vol_si * kt_si * temperature_k), "W/(m K)"
    elseif kind === :ionic
        return (_E_SI * 1e3)^2 / (vol_si * kt_si), "S/m"
    else
        throw(ArgumentError("kind must be :shear, :thermal, or :ionic; got :$kind"))
    end
end

"""
    green_kubo(flux, dt_ps, temperature_k, volume_nm3; kind=:shear, max_lag=nothing, demean=false, dims=nothing) -> GreenKuboResult

Compute mean component autocorrelation and running trapezoidal Green–Kubo
integral in SI units for equilibrium flux time series.
"""
function green_kubo(flux::AbstractMatrix{<:Real},
                    dt_ps::Real,
                    temperature_k::Real,
                    volume_nm3::Real;
                    kind::Symbol = :shear,
                    max_lag::Union{Nothing,Integer} = nothing,
                    demean::Bool = false,
                    dims::Union{Nothing,Integer} = nothing)::GreenKuboResult
    dt_f = Float64(dt_ps)
    T_f = Float64(temperature_k)
    V_f = Float64(volume_nm3)
    (isfinite(dt_f) && dt_f > 0.0) || throw(ArgumentError("dt_ps must be positive and finite"))
    (isfinite(T_f) && T_f > 0.0) || throw(ArgumentError("temperature_k must be positive and finite"))
    (isfinite(V_f) && V_f > 0.0) || throw(ArgumentError("volume_nm3 must be positive and finite"))

    d = if dims === nothing
        if size(flux, 2) == 3
            1
        elseif size(flux, 1) == 3
            2
        else
            throw(DimensionMismatch("expected 3 components along one axis of flux, got $(size(flux))"))
        end
    else
        Int(dims)
    end
    d in (1, 2) || throw(ArgumentError("dims must be 1 or 2"))
    size(flux, d == 1 ? 2 : 1) == 3 ||
        throw(DimensionMismatch("expected 3 components along axis $(d == 1 ? 2 : 1)"))

    acfs = autocorrelation(flux; max_lag = max_lag, demean = demean, dims = d)
    acf = vec(mean(acfs; dims = (d == 1 ? 2 : 1)))
    return _green_kubo_from_acf(acf, dt_f, T_f, V_f, kind)
end

function green_kubo(flux::AbstractVector{<:Real},
                    dt_ps::Real,
                    temperature_k::Real,
                    volume_nm3::Real;
                    kind::Symbol = :shear,
                    max_lag::Union{Nothing,Integer} = nothing,
                    demean::Bool = false)::GreenKuboResult
    dt_f = Float64(dt_ps)
    T_f = Float64(temperature_k)
    V_f = Float64(volume_nm3)
    (isfinite(dt_f) && dt_f > 0.0) || throw(ArgumentError("dt_ps must be positive and finite"))
    (isfinite(T_f) && T_f > 0.0) || throw(ArgumentError("temperature_k must be positive and finite"))
    (isfinite(V_f) && V_f > 0.0) || throw(ArgumentError("volume_nm3 must be positive and finite"))
    acf = autocorrelation(flux; max_lag = max_lag, demean = demean)
    return _green_kubo_from_acf(acf, dt_f, T_f, V_f, kind)
end

function green_kubo(flux::AbstractVector{<:AbstractVector{<:Real}},
                    dt_ps::Real,
                    temperature_k::Real,
                    volume_nm3::Real;
                    kwargs...)::GreenKuboResult
    isempty(flux) && throw(ArgumentError("flux must be non-empty"))
    C = length(flux[1])
    mat = Matrix{Float64}(undef, C, length(flux))
    for t in eachindex(flux)
        length(flux[t]) == C || throw(DimensionMismatch("inconsistent flux vector length at index $t"))
        mat[:, t] .= Float64.(flux[t])
    end
    return green_kubo(mat, dt_ps, temperature_k, volume_nm3; dims = 2, kwargs...)
end

function _green_kubo_from_acf(acf::Vector{Float64}, dt_ps::Float64,
                              temperature_k::Float64, volume_nm3::Float64,
                              kind::Symbol)::GreenKuboResult
    scale, units = _gk_scale_units(kind, temperature_k, volume_nm3)
    L = length(acf)
    lags_ps = Float64[k * dt_ps for k in 0:(L - 1)]
    integral = Vector{Float64}(undef, L)
    integral[1] = 0.0
    pref = 0.5 * dt_ps * 1e-12 * scale
    acc = 0.0
    @inbounds for k in 1:(L - 1)
        acc += (acf[k] + acf[k + 1]) * pref
        integral[k + 1] = acc
    end
    return GreenKuboResult(lags_ps, acf, integral, integral[end], units)
end

"""
    yeh_hummer_diffusion(D_sim, temperature_k, viscosity_pa_s, box_length_nm) -> Float64

Yeh–Hummer (2004) cubic periodic finite-size self-diffusion correction in `nm²/ps`.
"""
function yeh_hummer_diffusion(D_sim::Real, temperature_k::Real,
                              viscosity_pa_s::Real, box_length_nm::Real)::Float64
    d0 = Float64(D_sim)
    T = Float64(temperature_k)
    eta = Float64(viscosity_pa_s)
    L = Float64(box_length_nm)
    (isfinite(d0) && d0 >= 0.0) || throw(ArgumentError("D_sim must be non-negative and finite"))
    (isfinite(T) && T > 0.0) || throw(ArgumentError("temperature_k must be positive and finite"))
    (isfinite(eta) && eta > 0.0) || throw(ArgumentError("viscosity_pa_s must be positive and finite"))
    (isfinite(L) && L > 0.0) || throw(ArgumentError("box_length_nm must be positive and finite"))
    corr_si = 2.837297 * _KB_SI * T / (6.0 * pi * eta * L * 1e-9)
    return d0 + corr_si * 1e6
end

@inline function _box_matrix(box_nm::AbstractMatrix{<:Real})::Matrix{Float64}
    size(box_nm) == (3, 3) || throw(DimensionMismatch("box matrix must be 3 × 3, got $(size(box_nm))"))
    H = Matrix{Float64}(box_nm)
    all(isfinite, H) || throw(ArgumentError("box matrix must be finite"))
    det(H) > 0.0 || throw(ArgumentError("box matrix must have positive determinant"))
    return H
end

@inline function _box_matrix(box_nm::Union{NTuple{3,<:Real},AbstractVector{<:Real}})::Matrix{Float64}
    length(box_nm) == 3 || throw(DimensionMismatch("box lengths must have length 3"))
    L1, L2, L3 = Float64(box_nm[1]), Float64(box_nm[2]), Float64(box_nm[3])
    (isfinite(L1) && L1 > 0.0 && isfinite(L2) && L2 > 0.0 && isfinite(L3) && L3 > 0.0) ||
        throw(ArgumentError("box lengths must be positive and finite"))
    return [L1 0.0 0.0; 0.0 L2 0.0; 0.0 0.0 L3]
end

if _HAS_TYPES
    @inline _box_matrix(b::Types.OrthorhombicBox) =
        [b.L[1] 0.0 0.0; 0.0 b.L[2] 0.0; 0.0 0.0 b.L[3]]
    @inline _box_matrix(b::Types.TriclinicBox) = copy(b.H)
    @inline _box_matrix(::Types.NoBox) =
        throw(ArgumentError("pressure_tensor_bar requires a periodic cell"))
end

"""
    pressure_tensor_bar(p, masses, cell_gradient, box_nm; extra_virial=nothing) -> Matrix{Float64}

Compute the `3 × 3` instantaneous pressure tensor in `bar` (positive for
compression): `(K_tensor + W) / V * (1e25 / N_A)`, where `K_ab = ∑_i p_{a,i} p_{b,i} / m_i`
and `W = -G * hᵀ` (`G = ∂U/∂h|_s`, `h` columns = lattice vectors).
"""
function pressure_tensor_bar(p::AbstractMatrix{<:Real},
                             masses::AbstractVector{<:Real},
                             cell_gradient::AbstractMatrix{<:Real},
                             box_nm;
                             extra_virial::Union{Nothing,AbstractMatrix{<:Real}} = nothing)::Matrix{Float64}
    N = _validate_momenta_masses(p, masses)
    size(cell_gradient) == (3, 3) ||
        throw(DimensionMismatch("cell_gradient must be 3 × 3, got $(size(cell_gradient))"))
    all(isfinite, cell_gradient) || throw(ArgumentError("cell_gradient must be finite"))
    H = _box_matrix(box_nm)
    V = det(H)
    G = Matrix{Float64}(cell_gradient)
    W = -G * transpose(H)
    if extra_virial !== nothing
        size(extra_virial) == (3, 3) ||
            throw(DimensionMismatch("extra_virial must be 3 × 3"))
        all(isfinite, extra_virial) || throw(ArgumentError("extra_virial must be finite"))
        W .+= extra_virial
    end
    K = zeros(Float64, 3, 3)
    @inbounds for i in 1:N
        inv_m = 1.0 / Float64(masses[i])
        p1 = Float64(p[1, i]); p2 = Float64(p[2, i]); p3 = Float64(p[3, i])
        K[1, 1] += p1 * p1 * inv_m; K[1, 2] += p1 * p2 * inv_m; K[1, 3] += p1 * p3 * inv_m
        K[2, 1] += p2 * p1 * inv_m; K[2, 2] += p2 * p2 * inv_m; K[2, 3] += p2 * p3 * inv_m
        K[3, 1] += p3 * p1 * inv_m; K[3, 2] += p3 * p2 * inv_m; K[3, 3] += p3 * p3 * inv_m
    end
    return (K .+ W) .* (1e25 / (_NA * V))
end

"""
    charge_current(p, masses, charges) -> Vector{Float64}

Total charge current `∑_i q_i (p_i / m_i)` in `e·nm/ps` (before volume division).
"""
function charge_current(p::AbstractMatrix{<:Real},
                        masses::AbstractVector{<:Real},
                        charges::AbstractVector{<:Real})::Vector{Float64}
    N = _validate_momenta_masses(p, masses)
    length(charges) == N ||
        throw(DimensionMismatch("charges length $(length(charges)) != N=$N"))
    all(isfinite, charges) || throw(ArgumentError("charges must be finite"))
    J = zeros(Float64, 3)
    @inbounds for i in 1:N
        w = Float64(charges[i]) / Float64(masses[i])
        J[1] += w * Float64(p[1, i])
        J[2] += w * Float64(p[2, i])
        J[3] += w * Float64(p[3, i])
    end
    return J
end

"""
    affine_deform!(q, h, F_strain) -> (q, h)

Apply deformation gradient `F_strain` (`3 × 3`, `det > 0`) in place to `3 × N`
coordinates `q` and `3 × 3` column-lattice matrix `h`, holding fractional
coordinates `s = h⁻¹ q` fixed (`q ← F_strain * q`, `h ← F_strain * h`).
"""
function affine_deform!(q::AbstractMatrix{Float64},
                        h::AbstractMatrix{Float64},
                        F_strain::AbstractMatrix{<:Real})
    size(q, 1) == 3 || throw(DimensionMismatch("q must be 3 × N, got $(size(q))"))
    all(isfinite, q) || throw(ArgumentError("q must be finite"))
    size(h) == (3, 3) || throw(DimensionMismatch("h must be 3 × 3, got $(size(h))"))
    all(isfinite, h) || throw(ArgumentError("h must be finite"))
    det(h) > 0.0 || throw(ArgumentError("h must have positive determinant"))
    size(F_strain) == (3, 3) ||
        throw(DimensionMismatch("F_strain must be 3 × 3, got $(size(F_strain))"))
    Fm = Matrix{Float64}(F_strain)
    all(isfinite, Fm) || throw(ArgumentError("F_strain must be finite"))
    det(Fm) > 0.0 || throw(ArgumentError("F_strain must be orientation-preserving (det > 0)"))
    q_new = Fm * q
    h_new = Fm * h
    copyto!(q, q_new)
    copyto!(h, h_new)
    return q, h
end

"""
    lees_edwards_wrap!(q, p, box_lengths, shear_rate, time_ps; masses=nothing) -> (q, p)

Wrap `3 × N` coordinates `q` and momenta/velocities `p` into a `[0, L)`
Lees–Edwards sliding-brick cell under simple shear along axis 1 (`x`) with
velocity gradient along axis 2 (`y`). If `masses` is provided, shifts `p[1, i]`
by `masses[i] * image_speed`; otherwise shifts `p[1, i]` directly by `image_speed`.
"""
function lees_edwards_wrap!(q::AbstractMatrix{Float64},
                            p::AbstractMatrix{Float64},
                            box_lengths::Union{NTuple{3,<:Real},AbstractVector{<:Real}},
                            shear_rate::Real,
                            time_ps::Real;
                            masses::Union{Nothing,AbstractVector{<:Real}} = nothing)
    size(q, 1) == 3 || throw(DimensionMismatch("q must be 3 × N"))
    size(p) == size(q) || throw(DimensionMismatch("p shape $(size(p)) != q shape $(size(q))"))
    all(isfinite, q) && all(isfinite, p) ||
        throw(ArgumentError("coordinates and momenta must be finite"))
    length(box_lengths) == 3 || throw(DimensionMismatch("box_lengths must have length 3"))
    Lx = Float64(box_lengths[1]); Ly = Float64(box_lengths[2]); Lz = Float64(box_lengths[3])
    (isfinite(Lx) && Lx > 0.0 && isfinite(Ly) && Ly > 0.0 && isfinite(Lz) && Lz > 0.0) ||
        throw(ArgumentError("box_lengths must be positive and finite"))
    sr = Float64(shear_rate)
    tp = Float64(time_ps)
    (isfinite(sr) && isfinite(tp)) ||
        throw(ArgumentError("shear_rate and time_ps must be finite"))
    if masses !== nothing
        length(masses) == size(q, 2) ||
            throw(DimensionMismatch("masses length != $(size(q, 2))"))
        all(m -> isfinite(m) && m > 0.0, masses) ||
            throw(ArgumentError("masses must be positive and finite"))
    end

    @inbounds for j in axes(q, 2)
        img_speed = floor(q[2, j] / Ly) * Ly * sr
        x = q[1, j] - img_speed * tp
        q[1, j] = mod(x, Lx)
        q[2, j] = mod(q[2, j], Ly)
        q[3, j] = mod(q[3, j], Lz)
        if masses === nothing
            p[1, j] -= img_speed
        else
            p[1, j] -= Float64(masses[j]) * img_speed
        end
    end
    return q, p
end

end # module EnsemblePhysics
