"""
`AdvancedChemistryFactors` — analytic Class-I/Class-II bonded cross terms,
Ryckaert-Bellemans torsions, FENE springs, Mie / Halgren Buffered 14-7 /
LJ 12-6-4 nonbonded potentials with quintic C2 switching and Waldman-Hagler /
Lorentz-Berthelot mixing, Yeh-Berkowitz slab dipole correction, and
differentiable out-of-plane virtual sites.

Every factor implements the `Factors.AbstractFactor` protocol (`evaluate!`,
`read_support`, `factor_support_size`, `is_local`, `force_consistent`), exact
fixed-fractional triclinic box derivatives `accumulate_box_derivative!`, and
exact parameter gradients `evaluate_parameter_gradients!`.
"""
module AdvancedChemistryFactors

using LinearAlgebra
using ..Types
using ..Types: AbstractBox, NoBox, OrthorhombicBox, TriclinicBox, SVector3,
               norm2, unwrap_displacement, box_volume
using ..Factors
using ..Neighbors

import ..ResolvedSystem: accumulate_box_derivative!
import ..ParameterGradients: evaluate_parameter_gradients!

export COULOMB_KJ_NM_MOL_E2,
       quintic_switch, waldman_hagler, lorentz_berthelot,
       MiePairFactor, Buffered147Factor, LJ1264Factor,
       SlabDipoleCorrectionFactor,
       FENEBondFactor, RyckaertBellemansFactor,
       BondBondFactor, BondAngleFactor, AngleAngleFactor,
       BondTorsionFactor, AngleTorsionFactor,
       OutOfPlaneVirtualSite, place_out_of_plane_sites!, place_out_of_plane_sites,
       redistribute_out_of_plane_forces!, VirtualSiteFactor,
       accumulate_box_derivative!, evaluate_parameter_gradients!

const COULOMB_KJ_NM_MOL_E2 = 138.93545764438198

# ---------------------------------------------------------------------------
# Internal vector, box, and mixing helpers
# ---------------------------------------------------------------------------

@inline _dot3(a::SVector3, b::SVector3) = a.x * b.x + a.y * b.y + a.z * b.z
@inline _cross3(a::SVector3, b::SVector3) =
    SVector3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
@inline _scale3(a::SVector3, c::Float64) = SVector3(c * a.x, c * a.y, c * a.z)

@inline function _frac_disp(b::OrthorhombicBox, d::SVector3)
    L = b.L
    return (d.x / L[1], d.y / L[2], d.z / L[3])
end

@inline function _frac_disp(b::TriclinicBox, d::SVector3)
    M = b.Hinv
    return (M[1, 1] * d.x + M[1, 2] * d.y + M[1, 3] * d.z,
            M[2, 1] * d.x + M[2, 2] * d.y + M[2, 3] * d.z,
            M[3, 1] * d.x + M[3, 2] * d.y + M[3, 3] * d.z)
end

@inline function _frac_disp(::NoBox, ::SVector3)
    throw(Types.UnsupportedGeometry("no periodic box: box derivative requires lattice vectors"))
end

@inline function _outer_add!(G::AbstractMatrix{Float64}, c::Float64,
                             d::SVector3, w::NTuple{3,Float64})
    gx = c * d.x; gy = c * d.y; gz = c * d.z
    @inbounds begin
        G[1, 1] += gx * w[1]; G[1, 2] += gx * w[2]; G[1, 3] += gx * w[3]
        G[2, 1] += gy * w[1]; G[2, 2] += gy * w[2]; G[2, 3] += gy * w[3]
        G[3, 1] += gz * w[1]; G[3, 2] += gz * w[2]; G[3, 3] += gz * w[3]
    end
    return G
end

@inline function _box_inv_transpose(b::OrthorhombicBox)
    L = b.L
    return Float64[1.0/L[1] 0.0 0.0; 0.0 1.0/L[2] 0.0; 0.0 0.0 1.0/L[3]]
end

@inline function _box_inv_transpose(b::TriclinicBox)
    return Matrix{Float64}(transpose(b.Hinv))
end

@inline function _box_inv_transpose(::NoBox)
    throw(Types.UnsupportedGeometry("no periodic box: box derivative requires lattice vectors"))
end

@inline _pair_key(i::Int, j::Int) =
    i < j ? ((UInt64(i) << 32) | UInt64(j)) : ((UInt64(j) << 32) | UInt64(i))

@inline function _is_excluded(excl_keys::Vector{UInt64}, k::UInt64)
    isempty(excl_keys) && return false
    idx = searchsortedfirst(excl_keys, k)
    return idx <= length(excl_keys) && @inbounds excl_keys[idx] == k
end

@inline function _pair_scale(scale_keys::Vector{UInt64}, scale_vals::Vector{Float64}, k::UInt64)
    isempty(scale_keys) && return 1.0
    idx = searchsortedfirst(scale_keys, k)
    if idx <= length(scale_keys) && @inbounds scale_keys[idx] == k
        return @inbounds scale_vals[idx]
    end
    return 1.0
end

# ---------------------------------------------------------------------------
# Quintic C2 switch & combining rules
# ---------------------------------------------------------------------------

"""
    quintic_switch(r, rs, rc) -> (S, dS_dr)

C2 quintic energy switching function:
`S = 1` for `r < rs`, `S = (1 - t)^3 (1 + 3t + 6t^2)` with `t = (r - rs)/(rc - rs)`
for `rs <= r < rc`, and `S = 0` for `r >= rc`.
"""
@inline function quintic_switch(r::Real, rs::Real, rc::Real)
    rf = Float64(r); rsf = Float64(rs); rcf = Float64(rc)
    (isfinite(rsf) && isfinite(rcf) && 0.0 <= rsf < rcf) ||
        throw(ArgumentError("quintic_switch requires 0 <= rs < rc, got rs=$rs, rc=$rc"))
    rf < rsf && return (1.0, 0.0)
    rf >= rcf && return (0.0, 0.0)
    span = rcf - rsf
    t = max((rf - rsf) / span, 0.0)
    omt = 1.0 - t
    S = omt * omt * omt * (1.0 + 3.0 * t + 6.0 * t * t)
    tomt = t * omt
    dS_dr = -30.0 * tomt * tomt / span
    return (S, dS_dr)
end

"""
    waldman_hagler(sigma_i, eps_i, sigma_j, eps_j) -> (sigma_ij, eps_ij)

Waldman-Hagler 6th-power combining rule:
`sigma_ij = ((sigma_i^6 + sigma_j^6)/2)^(1/6)`,
`eps_ij = 2 * sqrt(eps_i * eps_j) * (sigma_i * sigma_j)^3 / (sigma_i^6 + sigma_j^6)`.
"""
@inline function waldman_hagler(sigma_i::Real, eps_i::Real, sigma_j::Real, eps_j::Real)
    si = Float64(sigma_i); ei = Float64(eps_i)
    sj = Float64(sigma_j); ej = Float64(eps_j)
    (si > 0.0 && sj > 0.0 && ei >= 0.0 && ej >= 0.0) ||
        throw(ArgumentError("waldman_hagler requires positive sigma and non-negative epsilon"))
    si3 = si * si * si; sj3 = sj * sj * sj
    si6 = si3 * si3; sj6 = sj3 * sj3
    total = si6 + sj6
    sig = (0.5 * total)^(1.0 / 6.0)
    eps = 2.0 * sqrt(ei * ej) * (si3 * sj3) / total
    return (sig, eps)
end

function waldman_hagler(sigma_i::AbstractVector{<:Real}, eps_i::AbstractVector{<:Real},
                        sigma_j::AbstractVector{<:Real}, eps_j::AbstractVector{<:Real})
    n = length(sigma_i)
    (length(eps_i) == n && length(sigma_j) == n && length(eps_j) == n) ||
        throw(DimensionMismatch("waldman_hagler vectors must have equal length"))
    sig = Vector{Float64}(undef, n)
    eps = Vector{Float64}(undef, n)
    @inbounds for k in 1:n
        sig[k], eps[k] = waldman_hagler(sigma_i[k], eps_i[k], sigma_j[k], eps_j[k])
    end
    return (sig, eps)
end

"""
    lorentz_berthelot(sigma_i, eps_i, sigma_j, eps_j) -> (sigma_ij, eps_ij)

Lorentz-Berthelot combining rule: arithmetic mean for `sigma`, geometric mean for `eps`.
"""
@inline function lorentz_berthelot(sigma_i::Real, eps_i::Real, sigma_j::Real, eps_j::Real)
    si = Float64(sigma_i); ei = Float64(eps_i)
    sj = Float64(sigma_j); ej = Float64(eps_j)
    (si > 0.0 && sj > 0.0 && ei >= 0.0 && ej >= 0.0) ||
        throw(ArgumentError("lorentz_berthelot requires positive sigma and non-negative epsilon"))
    return (0.5 * (si + sj), sqrt(ei * ej))
end

# ---------------------------------------------------------------------------
# Pair list, exclusions, scales, and tile-cache helpers
# ---------------------------------------------------------------------------

function _normalize_pairs(pairs)
    pairs === nothing && return (nothing, nothing, Int[])
    pi = Int[]; pj = Int[]
    seen = Set{Tuple{Int,Int}}()
    if pairs isa AbstractMatrix{<:Integer}
        if size(pairs, 2) == 2
            for k in axes(pairs, 1)
                a = Int(pairs[k, 1]); b = Int(pairs[k, 2])
                (a >= 1 && b >= 1 && a != b) || throw(ArgumentError("invalid pair ($a, $b)"))
                key = a < b ? (a, b) : (b, a)
                key in seen && throw(ArgumentError("duplicate unordered pair $key"))
                push!(seen, key); push!(pi, a); push!(pj, b)
            end
        elseif size(pairs, 1) == 2
            for k in axes(pairs, 2)
                a = Int(pairs[1, k]); b = Int(pairs[2, k])
                (a >= 1 && b >= 1 && a != b) || throw(ArgumentError("invalid pair ($a, $b)"))
                key = a < b ? (a, b) : (b, a)
                key in seen && throw(ArgumentError("duplicate unordered pair $key"))
                push!(seen, key); push!(pi, a); push!(pj, b)
            end
        else
            throw(ArgumentError("pairs matrix must have shape (M, 2) or (2, M)"))
        end
    else
        for pr in pairs
            a = Int(pr[1]); b = Int(pr[2])
            (a >= 1 && b >= 1 && a != b) || throw(ArgumentError("invalid pair ($a, $b)"))
            key = a < b ? (a, b) : (b, a)
            key in seen && throw(ArgumentError("duplicate unordered pair $key"))
            push!(seen, key); push!(pi, a); push!(pj, b)
        end
    end
    supp = sort!(unique!(vcat(pi, pj)))
    return (pi, pj, supp)
end

function _normalize_exclusions(exclusions)
    keys = UInt64[]
    for pr in exclusions
        a = Int(pr[1]); b = Int(pr[2])
        (a >= 1 && b >= 1 && a != b) || throw(ArgumentError("invalid exclusion ($a, $b)"))
        push!(keys, _pair_key(a, b))
    end
    sort!(keys); unique!(keys)
    return keys
end

function _normalize_scales(scales, excl_keys::Vector{UInt64})
    skeys = UInt64[]
    svals = Float64[]
    if scales !== nothing
        pairs_vals = Tuple{UInt64,Float64}[]
        for (k, v) in scales
            a = Int(k[1]); b = Int(k[2])
            (a >= 1 && b >= 1 && a != b) || throw(ArgumentError("invalid scaled pair ($a, $b)"))
            pk = _pair_key(a, b)
            _is_excluded(excl_keys, pk) && throw(ArgumentError("cannot scale an excluded pair ($a, $b)"))
            sv = v isa Tuple ? Float64(v[1]) : Float64(v)
            isfinite(sv) || throw(ArgumentError("pair scale must be finite"))
            push!(pairs_vals, (pk, sv))
        end
        sort!(pairs_vals; by = first)
        for idx in 1:length(pairs_vals)
            if idx > 1 && pairs_vals[idx][1] == pairs_vals[idx - 1][1]
                throw(ArgumentError("duplicate unordered pair in scales"))
            end
            push!(skeys, pairs_vals[idx][1])
            push!(svals, pairs_vals[idx][2])
        end
    end
    return skeys, svals
end

const _ParamVal = Union{Float64,Vector{Float64}}

function _normalize_param(v, name::String; is_site::Bool, npairs::Union{Nothing,Int}, allow_zero::Bool, allow_neg::Bool = false)
    if v isa Real
        vf = Float64(v)
        isfinite(vf) || throw(ArgumentError("$name must be finite"))
        if !allow_neg
            (allow_zero ? vf >= 0.0 : vf > 0.0) || throw(ArgumentError("invalid $name=$vf"))
        end
        return vf
    elseif v isa AbstractVector{<:Real}
        vv = Float64[Float64(x) for x in v]
        all(isfinite, vv) || throw(ArgumentError("$name contains non-finite values"))
        if !allow_neg
            if allow_zero
                all(>=(0.0), vv) || throw(ArgumentError("$name must be non-negative"))
            else
                all(>(0.0), vv) || throw(ArgumentError("$name must be positive"))
            end
        end
        if !is_site && npairs !== nothing && length(vv) != npairs
            throw(DimensionMismatch("$name vector length $(length(vv)) != number of pairs $npairs"))
        end
        if !is_site && npairs === nothing
            throw(ArgumentError("$name cannot be a vector when pairs=nothing without site mixing"))
        end
        return vv
    else
        throw(ArgumentError("$name must be a Real or AbstractVector{<:Real}"))
    end
end

@inline _get_param(v::Float64, idx::Int) = v
@inline _get_param(v::Vector{Float64}, idx::Int) = @inbounds v[idx]

@inline function _mix_pair(mixing::Symbol, si::Float64, ei::Float64, sj::Float64, ej::Float64)
    if mixing === :waldman_hagler
        return waldman_hagler(si, ei, sj, ej)
    else
        return lorentz_berthelot(si, ei, sj, ej)
    end
end

@inline function _mix_pullback(mixing::Symbol, si::Float64, ei::Float64, sj::Float64, ej::Float64,
                               sig_ij::Float64, eps_ij::Float64, dsig::Float64, deps::Float64)
    if mixing === :waldman_hagler
        wi = 0.5 * (si / sig_ij)^6
        wj = 1.0 - wi
        dsi = (dsig * sig_ij * wi + deps * eps_ij * 3.0 * (1.0 - 2.0 * wi)) / si
        dsj = (dsig * sig_ij * wj + deps * eps_ij * 3.0 * (1.0 - 2.0 * wj)) / sj
        dei = (ei > 0.0 && ej > 0.0) ? 0.5 * deps * eps_ij / ei : 0.0
        dej = (ei > 0.0 && ej > 0.0) ? 0.5 * deps * eps_ij / ej : 0.0
        return dsi, dei, dsj, dej
    else
        dsi = 0.5 * dsig
        dsj = 0.5 * dsig
        dei = (ei > 0.0 && ej > 0.0) ? 0.5 * deps * eps_ij / ei : 0.0
        dej = (ei > 0.0 && ej > 0.0) ? 0.5 * deps * eps_ij / ej : 0.0
        return dsi, dei, dsj, dej
    end
end

function _can_use_tile_cache(box::AbstractBox, rcut::Union{Nothing,Float64}, skin::Float64)
    rcut === nothing && return false
    isfinite(rcut) || return false
    rsearch = rcut + skin
    if box isa OrthorhombicBox
        return 2.0 * rsearch < min(box.L[1], box.L[2], box.L[3])
    elseif box isa TriclinicBox
        return 2.0 * rsearch < min(box.widths[1], box.widths[2], box.widths[3])
    elseif box isa NoBox
        return true
    end
    return false
end

function _unwrap_tile_cache(ext_cache, internal_ref::Base.RefValue{Union{Nothing,Neighbors.TilePairCache}},
                            q::AbstractMatrix{Float64}, box::AbstractBox, rcut::Float64, skin::Float64)
    if ext_cache !== nothing
        tc = hasproperty(ext_cache, :tile_cache) ? getproperty(ext_cache, :tile_cache) : ext_cache
        if tc isa Neighbors.TilePairCache && tc.n_atoms == size(q, 2) && tc.rcut >= rcut
            Neighbors.refresh_tile_cache!(tc, q, box)
            return tc
        end
    end
    tc_int = internal_ref[]
    if tc_int === nothing || tc_int.n_atoms != size(q, 2) || tc_int.rcut != rcut || tc_int.skin != skin
        tc_new = Neighbors.TilePairCache(Matrix{Float64}(q), box, rcut, skin)
        internal_ref[] = tc_new
        return tc_new
    else
        Neighbors.refresh_tile_cache!(tc_int, q, box)
        return tc_int
    end
end

@inline function _validate_cutoffs(switch_nm, cutoff_nm)
    rc = cutoff_nm === nothing ? nothing : Float64(cutoff_nm)
    rs = switch_nm === nothing ? nothing : Float64(switch_nm)
    if rc !== nothing && !(isfinite(rc) && rc > 0.0)
        throw(ArgumentError("cutoff_nm must be positive and finite, got $rc"))
    end
    if rs !== nothing
        (rc !== nothing && isfinite(rs) && 0.0 <= rs < rc) ||
            throw(ArgumentError("switch_nm requires 0 <= switch_nm < cutoff_nm"))
    end
    return rs, rc
end

# ---------------------------------------------------------------------------
# Radial kernels (value, dU/dr, and local parameter partials)
# ---------------------------------------------------------------------------

@inline function _mie_eval(r::Float64, sig::Float64, eps::Float64, n::Float64, m::Float64)
    gap = n - m
    log_ratio = log1p(gap / m)
    log_x = log(sig / r)
    factor = n * exp((m / gap) * log_ratio + m * log_x)
    diff = expm1(gap * log_x) / gap
    shape = factor * diff
    u = eps * shape
    slope = eps * factor * (1.0 + n * diff)
    dudr = -slope / r
    return u, dudr, shape, slope, factor, diff, log_ratio, log_x, gap
end

@inline function _mie_param_partials(sig::Float64, eps::Float64, n::Float64, m::Float64,
                                     shape::Float64, slope::Float64, factor::Float64,
                                     diff::Float64, log_ratio::Float64, log_x::Float64, gap::Float64)
    dsig = slope / sig
    deps = shape
    if gap < 0.001 * m
        q = gap / m
        dn = (0.5 - q / 3.0 + q * q / 4.0 - q * q * q / 5.0 + q * q * q * q / 6.0) / m
        dm = (0.5 - q / 6.0 + q * q / 12.0 - q * q * q / 20.0 + q * q * q * q / 30.0) / m
    else
        g2 = gap * gap
        dn = (gap - m * log_ratio) / g2
        dm = (n * log_ratio - gap) / g2
    end
    z = gap * log_x
    if abs(z) < 0.001
        dd = log_x * log_x * (0.5 + z / 3.0 + z * z / 8.0 + z * z * z / 30.0 + z * z * z * z / 144.0)
    else
        dd = (log_x * exp(z) - diff) / gap
    end
    d_n = eps * factor * (dn * diff + dd)
    d_m = eps * factor * ((dm + log_x) * diff - dd)
    return dsig, deps, d_n, d_m
end

@inline function _buf147_eval(r::Float64, rmin::Float64, eps::Float64, delta::Float64, gamma::Float64)
    x = r / rmin
    t1 = (1.0 + delta) / (x + delta)
    t1_2 = t1 * t1
    a = t1_2 * t1_2 * t1_2 * t1
    x2 = x * x
    x6 = x2 * x2 * x2
    x7 = x6 * x
    denom = x7 + gamma
    b = (1.0 + gamma) / denom
    u = eps * a * (b - 2.0)
    dudx = -7.0 * (u / (x + delta) + eps * a * b * x6 / denom)
    dudr = dudx / rmin
    return u, dudr, a, b, x, denom, dudx
end

@inline function _lj1264_eval(r::Float64, sig::Float64, eps::Float64, c4::Float64)
    s2 = (sig / r)^2
    s6 = s2 * s2 * s2
    lj = 4.0 * s6 * (s6 - 1.0)
    r2 = r * r
    r4 = r2 * r2
    ion = c4 / r4
    u = eps * lj - ion
    slope = 24.0 * eps * s6 * (2.0 * s6 - 1.0)
    dudr = (4.0 * ion - slope) / r
    return u, dudr, lj, slope, r4
end

# ---------------------------------------------------------------------------
# 1. MiePairFactor
# ---------------------------------------------------------------------------

"""
    MiePairFactor(; pairs=nothing, sigma_nm, epsilon_kj_mol, n=12.0, m=6.0,
                  exclusions=(), scales=nothing, switch_nm=nothing, cutoff_nm=nothing,
                  mixing=:none, skin_nm=0.2, tile_cache=nothing)

Generalized `(n, m)` Mie pair potential with exact analytical forces,
triclinic fixed-fractional box derivatives, quintic C2 switching, Lorentz-Berthelot
or Waldman-Hagler mixing, and continuous exponent derivatives `(∂U/∂n, ∂U/∂m)`.
"""
struct MiePairFactor <: Factors.AbstractFactor
    pairs_i::Union{Nothing,Vector{Int}}
    pairs_j::Union{Nothing,Vector{Int}}
    sigma_nm::_ParamVal
    epsilon_kj_mol::_ParamVal
    n::_ParamVal
    m::_ParamVal
    excl_keys::Vector{UInt64}
    scale_keys::Vector{UInt64}
    scale_vals::Vector{Float64}
    switch_nm::Union{Nothing,Float64}
    cutoff_nm::Union{Nothing,Float64}
    mixing::Symbol
    skin_nm::Float64
    tile_cache::Any
    _internal_cache::Base.RefValue{Union{Nothing,Neighbors.TilePairCache}}
    support::Vector{Int}
end

function MiePairFactor(; pairs = nothing,
                       sigma_nm,
                       epsilon_kj_mol,
                       n = 12.0,
                       m = 6.0,
                       exclusions = Tuple{Int,Int}[],
                       scales = nothing,
                       switch_nm = nothing,
                       cutoff_nm = nothing,
                       mixing::Union{Nothing,Symbol} = nothing,
                       skin_nm::Real = 0.2,
                       tile_cache = nothing)
    pi, pj, supp = _normalize_pairs(pairs)
    np = pi === nothing ? nothing : length(pi)
    rs, rc = _validate_cutoffs(switch_nm, cutoff_nm)
    skin = Float64(skin_nm)
    (isfinite(skin) && skin >= 0.0) || throw(ArgumentError("skin_nm must be finite and non-negative"))

    mix_sym = if mixing === nothing
        (sigma_nm isa AbstractVector || epsilon_kj_mol isa AbstractVector) && pi === nothing ? :lorentz_berthelot : :none
    else
        mixing
    end
    mix_sym in (:none, :lorentz_berthelot, :waldman_hagler) ||
        throw(ArgumentError("mixing must be :none, :lorentz_berthelot, or :waldman_hagler; got :$mix_sym"))
    is_site = mix_sym !== :none

    sig_v = _normalize_param(sigma_nm, "sigma_nm"; is_site = is_site, npairs = np, allow_zero = false)
    eps_v = _normalize_param(epsilon_kj_mol, "epsilon_kj_mol"; is_site = is_site, npairs = np, allow_zero = !is_site)
    if is_site && sig_v isa Vector && eps_v isa Vector && length(sig_v) != length(eps_v)
        throw(DimensionMismatch("site sigma_nm and epsilon_kj_mol must have the same atom count"))
    end
    n_v = _normalize_param(n, "n"; is_site = false, npairs = np, allow_zero = false)
    m_v = _normalize_param(m, "m"; is_site = false, npairs = np, allow_zero = false)

    if np !== nothing
        for k in 1:np
            _get_param(n_v, k) > _get_param(m_v, k) ||
                throw(ArgumentError("Mie exponents must satisfy n > m > 0 at pair $k"))
        end
    else
        Float64(n_v) > Float64(m_v) || throw(ArgumentError("Mie exponents must satisfy n > m > 0"))
    end

    excl_keys = _normalize_exclusions(exclusions)
    scale_keys, scale_vals = _normalize_scales(scales, excl_keys)
    return MiePairFactor(pi, pj, sig_v, eps_v, n_v, m_v, excl_keys, scale_keys, scale_vals,
                         rs, rc, mix_sym, skin, tile_cache, Ref{Union{Nothing,Neighbors.TilePairCache}}(nothing), supp)
end

Factors.factor_support_size(f::MiePairFactor) = length(f.support)
Factors.read_support(f::MiePairFactor) = f.support
Factors.is_local(f::MiePairFactor) = f.pairs_i !== nothing && f.cutoff_nm === nothing
Factors.force_consistent(f::MiePairFactor) = f.cutoff_nm === nothing || f.switch_nm !== nothing

@inline function _eval_mie_pair!(F, G, f::MiePairFactor, q::AbstractMatrix{Float64},
                                 box::AbstractBox, i::Int, j::Int, row_idx::Int,
                                 g_out::Union{Nothing,Dict{String,Any}})
    pk = _pair_key(i, j)
    _is_excluded(f.excl_keys, pk) && return 0.0
    d = unwrap_displacement(box, q, i, j)
    r2 = norm2(d)
    r2 < 1e-24 && return Inf
    r = sqrt(r2)
    rc = f.cutoff_nm
    (rc !== nothing && r >= rc) && return 0.0

    if f.mixing === :none
        sig = _get_param(f.sigma_nm, row_idx)
        eps = _get_param(f.epsilon_kj_mol, row_idx)
        si = sig; ei = eps; sj = sig; ej = eps
    else
        si = _get_param(f.sigma_nm, i)
        ei = _get_param(f.epsilon_kj_mol, i)
        sj = _get_param(f.sigma_nm, j)
        ej = _get_param(f.epsilon_kj_mol, j)
        sig, eps = _mix_pair(f.mixing, si, ei, sj, ej)
    end
    n = _get_param(f.n, row_idx)
    m = _get_param(f.m, row_idx)

    u_raw, dudr_raw, shape, slope, factor, diff, log_ratio, log_x, gap = _mie_eval(r, sig, eps, n, m)
    S = 1.0
    dS = 0.0
    rs = f.switch_nm
    if rs !== nothing
        S, dS = quintic_switch(r, rs, rc::Float64)
    end
    sc = _pair_scale(f.scale_keys, f.scale_vals, pk)
    u = sc * S * u_raw
    dudr = sc * (dudr_raw * S + u_raw * dS)

    if F !== nothing
        c = -dudr / r
        @inbounds begin
            fx = c * d.x; fy = c * d.y; fz = c * d.z
            F[1, i] += fx; F[2, i] += fy; F[3, i] += fz
            F[1, j] -= fx; F[2, j] -= fy; F[3, j] -= fz
        end
    end
    if G !== nothing
        _outer_add!(G, dudr / r, d, _frac_disp(box, d))
    end
    if g_out !== nothing
        dsig, deps, dn, dm = _mie_param_partials(sig, eps, n, m, shape, slope, factor, diff, log_ratio, log_x, gap)
        wt = sc * S
        dsig *= wt; deps *= wt; dn *= wt; dm *= wt
        if f.mixing === :none
            _accum_param!(g_out, "sigma_nm", f.sigma_nm, row_idx, dsig)
            _accum_param!(g_out, "epsilon_kj_mol", f.epsilon_kj_mol, row_idx, deps)
        else
            dsi, dei, dsj, dej = _mix_pullback(f.mixing, si, ei, sj, ej, sig, eps, dsig, deps)
            _accum_param!(g_out, "sigma_nm", f.sigma_nm, i, dsi)
            _accum_param!(g_out, "sigma_nm", f.sigma_nm, j, dsj)
            _accum_param!(g_out, "epsilon_kj_mol", f.epsilon_kj_mol, i, dei)
            _accum_param!(g_out, "epsilon_kj_mol", f.epsilon_kj_mol, j, dej)
        end
        _accum_param!(g_out, "n", f.n, row_idx, dn)
        _accum_param!(g_out, "m", f.m, row_idx, dm)
        if rs !== nothing && r >= rs
            t = (r - rs) / (rc::Float64 - rs)
            g_out["switch_nm"] = get(g_out, "switch_nm", 0.0) - sc * u_raw * dS * (1.0 - t)
            g_out["cutoff_nm"] = get(g_out, "cutoff_nm", 0.0) - sc * u_raw * dS * t
        end
        if !isempty(f.scale_keys)
            idx_sc = searchsortedfirst(f.scale_keys, pk)
            if idx_sc <= length(f.scale_keys) && @inbounds f.scale_keys[idx_sc] == pk
                sk_str = "scale.$i.$j"
                g_out[sk_str] = get(g_out, sk_str, 0.0) + S * u_raw
            end
        end
    end
    return u
end

# ---------------------------------------------------------------------------
# 2. Buffered147Factor
# ---------------------------------------------------------------------------

"""
    Buffered147Factor(; pairs=nothing, rmin_nm, epsilon_kj_mol, delta=0.07, gamma=0.12,
                      exclusions=(), scales=nothing, switch_nm=nothing, cutoff_nm=nothing,
                      mixing=:none, skin_nm=0.2, tile_cache=nothing)

Halgren's Buffered 14-7 van der Waals potential:
`U = epsilon * ((1 + delta)/(r/rmin + delta))^7 * ((1 + gamma)/((r/rmin)^7 + gamma) - 2)`.
"""
struct Buffered147Factor <: Factors.AbstractFactor
    pairs_i::Union{Nothing,Vector{Int}}
    pairs_j::Union{Nothing,Vector{Int}}
    rmin_nm::_ParamVal
    epsilon_kj_mol::_ParamVal
    delta::_ParamVal
    gamma::_ParamVal
    excl_keys::Vector{UInt64}
    scale_keys::Vector{UInt64}
    scale_vals::Vector{Float64}
    switch_nm::Union{Nothing,Float64}
    cutoff_nm::Union{Nothing,Float64}
    mixing::Symbol
    skin_nm::Float64
    tile_cache::Any
    _internal_cache::Base.RefValue{Union{Nothing,Neighbors.TilePairCache}}
    support::Vector{Int}
end

function Buffered147Factor(; pairs = nothing,
                           rmin_nm,
                           epsilon_kj_mol,
                           delta = 0.07,
                           gamma = 0.12,
                           exclusions = Tuple{Int,Int}[],
                           scales = nothing,
                           switch_nm = nothing,
                           cutoff_nm = nothing,
                           mixing::Union{Nothing,Symbol} = nothing,
                           skin_nm::Real = 0.2,
                           tile_cache = nothing)
    pi, pj, supp = _normalize_pairs(pairs)
    np = pi === nothing ? nothing : length(pi)
    rs, rc = _validate_cutoffs(switch_nm, cutoff_nm)
    skin = Float64(skin_nm)
    (isfinite(skin) && skin >= 0.0) || throw(ArgumentError("skin_nm must be finite and non-negative"))

    mix_sym = if mixing === nothing
        (rmin_nm isa AbstractVector || epsilon_kj_mol isa AbstractVector) && pi === nothing ? :lorentz_berthelot : :none
    else
        mixing
    end
    mix_sym in (:none, :lorentz_berthelot, :waldman_hagler) ||
        throw(ArgumentError("mixing must be :none, :lorentz_berthelot, or :waldman_hagler; got :$mix_sym"))
    is_site = mix_sym !== :none

    rmin_v = _normalize_param(rmin_nm, "rmin_nm"; is_site = is_site, npairs = np, allow_zero = false)
    eps_v = _normalize_param(epsilon_kj_mol, "epsilon_kj_mol"; is_site = is_site, npairs = np, allow_zero = !is_site)
    del_v = _normalize_param(delta, "delta"; is_site = false, npairs = np, allow_zero = true)
    gam_v = _normalize_param(gamma, "gamma"; is_site = false, npairs = np, allow_zero = true)

    excl_keys = _normalize_exclusions(exclusions)
    scale_keys, scale_vals = _normalize_scales(scales, excl_keys)
    return Buffered147Factor(pi, pj, rmin_v, eps_v, del_v, gam_v, excl_keys, scale_keys, scale_vals,
                             rs, rc, mix_sym, skin, tile_cache, Ref{Union{Nothing,Neighbors.TilePairCache}}(nothing), supp)
end

Factors.factor_support_size(f::Buffered147Factor) = length(f.support)
Factors.read_support(f::Buffered147Factor) = f.support
Factors.is_local(f::Buffered147Factor) = f.pairs_i !== nothing && f.cutoff_nm === nothing
Factors.force_consistent(f::Buffered147Factor) = f.cutoff_nm === nothing || f.switch_nm !== nothing

@inline function _eval_buf147_pair!(F, G, f::Buffered147Factor, q::AbstractMatrix{Float64},
                                    box::AbstractBox, i::Int, j::Int, row_idx::Int,
                                    g_out::Union{Nothing,Dict{String,Any}})
    pk = _pair_key(i, j)
    _is_excluded(f.excl_keys, pk) && return 0.0
    d = unwrap_displacement(box, q, i, j)
    r2 = norm2(d)
    r2 < 1e-24 && return Inf
    r = sqrt(r2)
    rc = f.cutoff_nm
    (rc !== nothing && r >= rc) && return 0.0

    if f.mixing === :none
        rmin = _get_param(f.rmin_nm, row_idx)
        eps = _get_param(f.epsilon_kj_mol, row_idx)
        ri = rmin; ei = eps; rj = rmin; ej = eps
    else
        ri = _get_param(f.rmin_nm, i)
        ei = _get_param(f.epsilon_kj_mol, i)
        rj = _get_param(f.rmin_nm, j)
        ej = _get_param(f.epsilon_kj_mol, j)
        rmin, eps = _mix_pair(f.mixing, ri, ei, rj, ej)
    end
    delta = _get_param(f.delta, row_idx)
    gamma = _get_param(f.gamma, row_idx)

    u_raw, dudr_raw, a, b, x, denom, dudx = _buf147_eval(r, rmin, eps, delta, gamma)
    S = 1.0; dS = 0.0
    rs = f.switch_nm
    if rs !== nothing
        S, dS = quintic_switch(r, rs, rc::Float64)
    end
    sc = _pair_scale(f.scale_keys, f.scale_vals, pk)
    u = sc * S * u_raw
    dudr = sc * (dudr_raw * S + u_raw * dS)

    if F !== nothing
        c = -dudr / r
        @inbounds begin
            fx = c * d.x; fy = c * d.y; fz = c * d.z
            F[1, i] += fx; F[2, i] += fy; F[3, i] += fz
            F[1, j] -= fx; F[2, j] -= fy; F[3, j] -= fz
        end
    end
    if G !== nothing
        _outer_add!(G, dudr / r, d, _frac_disp(box, d))
    end
    if g_out !== nothing
        wt = sc * S
        drmin = wt * (-dudx * x / rmin)
        deps = wt * (a * (b - 2.0))
        ddel = wt * (7.0 * u_raw * (1.0 / (1.0 + delta) - 1.0 / (x + delta)))
        dgam = wt * (eps * a * (1.0 - b) / denom)
        if f.mixing === :none
            _accum_param!(g_out, "rmin_nm", f.rmin_nm, row_idx, drmin)
            _accum_param!(g_out, "epsilon_kj_mol", f.epsilon_kj_mol, row_idx, deps)
        else
            dri, dei, drj, dej = _mix_pullback(f.mixing, ri, ei, rj, ej, rmin, eps, drmin, deps)
            _accum_param!(g_out, "rmin_nm", f.rmin_nm, i, dri)
            _accum_param!(g_out, "rmin_nm", f.rmin_nm, j, drj)
            _accum_param!(g_out, "epsilon_kj_mol", f.epsilon_kj_mol, i, dei)
            _accum_param!(g_out, "epsilon_kj_mol", f.epsilon_kj_mol, j, dej)
        end
        _accum_param!(g_out, "delta", f.delta, row_idx, ddel)
        _accum_param!(g_out, "gamma", f.gamma, row_idx, dgam)
        if rs !== nothing && r >= rs
            t = (r - rs) / (rc::Float64 - rs)
            g_out["switch_nm"] = get(g_out, "switch_nm", 0.0) - sc * u_raw * dS * (1.0 - t)
            g_out["cutoff_nm"] = get(g_out, "cutoff_nm", 0.0) - sc * u_raw * dS * t
        end
        if !isempty(f.scale_keys)
            idx_sc = searchsortedfirst(f.scale_keys, pk)
            if idx_sc <= length(f.scale_keys) && @inbounds f.scale_keys[idx_sc] == pk
                sk_str = "scale.$i.$j"
                g_out[sk_str] = get(g_out, sk_str, 0.0) + S * u_raw
            end
        end
    end
    return u
end

# ---------------------------------------------------------------------------
# 3. LJ1264Factor
# ---------------------------------------------------------------------------

"""
    LJ1264Factor(; pairs=nothing, sigma_nm, epsilon_kj_mol, c4_kj_nm4_mol=0.0,
                 exclusions=(), scales=nothing, switch_nm=nothing, cutoff_nm=nothing,
                 mixing=:none, skin_nm=0.2, tile_cache=nothing)

12-6-4 Lennard-Jones plus ion-induced dipole potential:
`U = 4 * epsilon * ((sigma/r)^12 - (sigma/r)^6) - c4 / r^4`.
"""
struct LJ1264Factor <: Factors.AbstractFactor
    pairs_i::Union{Nothing,Vector{Int}}
    pairs_j::Union{Nothing,Vector{Int}}
    sigma_nm::_ParamVal
    epsilon_kj_mol::_ParamVal
    c4_kj_nm4_mol::_ParamVal
    excl_keys::Vector{UInt64}
    scale_keys::Vector{UInt64}
    scale_vals::Vector{Float64}
    switch_nm::Union{Nothing,Float64}
    cutoff_nm::Union{Nothing,Float64}
    mixing::Symbol
    skin_nm::Float64
    tile_cache::Any
    _internal_cache::Base.RefValue{Union{Nothing,Neighbors.TilePairCache}}
    support::Vector{Int}
end

function LJ1264Factor(; pairs = nothing,
                      sigma_nm,
                      epsilon_kj_mol,
                      c4_kj_nm4_mol = 0.0,
                      exclusions = Tuple{Int,Int}[],
                      scales = nothing,
                      switch_nm = nothing,
                      cutoff_nm = nothing,
                      mixing::Union{Nothing,Symbol} = nothing,
                      skin_nm::Real = 0.2,
                      tile_cache = nothing)
    pi, pj, supp = _normalize_pairs(pairs)
    np = pi === nothing ? nothing : length(pi)
    rs, rc = _validate_cutoffs(switch_nm, cutoff_nm)
    skin = Float64(skin_nm)
    (isfinite(skin) && skin >= 0.0) || throw(ArgumentError("skin_nm must be finite and non-negative"))

    mix_sym = if mixing === nothing
        (sigma_nm isa AbstractVector || epsilon_kj_mol isa AbstractVector) && pi === nothing ? :lorentz_berthelot : :none
    else
        mixing
    end
    mix_sym in (:none, :lorentz_berthelot, :waldman_hagler) ||
        throw(ArgumentError("mixing must be :none, :lorentz_berthelot, or :waldman_hagler; got :$mix_sym"))
    is_site = mix_sym !== :none

    sig_v = _normalize_param(sigma_nm, "sigma_nm"; is_site = is_site, npairs = np, allow_zero = false)
    eps_v = _normalize_param(epsilon_kj_mol, "epsilon_kj_mol"; is_site = is_site, npairs = np, allow_zero = !is_site)
    c4_v = _normalize_param(c4_kj_nm4_mol, "c4_kj_nm4_mol"; is_site = false, npairs = np, allow_zero = true)

    excl_keys = _normalize_exclusions(exclusions)
    scale_keys, scale_vals = _normalize_scales(scales, excl_keys)
    return LJ1264Factor(pi, pj, sig_v, eps_v, c4_v, excl_keys, scale_keys, scale_vals,
                        rs, rc, mix_sym, skin, tile_cache, Ref{Union{Nothing,Neighbors.TilePairCache}}(nothing), supp)
end

Factors.factor_support_size(f::LJ1264Factor) = length(f.support)
Factors.read_support(f::LJ1264Factor) = f.support
Factors.is_local(f::LJ1264Factor) = f.pairs_i !== nothing && f.cutoff_nm === nothing
Factors.force_consistent(f::LJ1264Factor) = f.cutoff_nm === nothing || f.switch_nm !== nothing

@inline function _eval_lj1264_pair!(F, G, f::LJ1264Factor, q::AbstractMatrix{Float64},
                                    box::AbstractBox, i::Int, j::Int, row_idx::Int,
                                    g_out::Union{Nothing,Dict{String,Any}})
    pk = _pair_key(i, j)
    _is_excluded(f.excl_keys, pk) && return 0.0
    d = unwrap_displacement(box, q, i, j)
    r2 = norm2(d)
    r2 < 1e-24 && return Inf
    r = sqrt(r2)
    rc = f.cutoff_nm
    (rc !== nothing && r >= rc) && return 0.0

    if f.mixing === :none
        sig = _get_param(f.sigma_nm, row_idx)
        eps = _get_param(f.epsilon_kj_mol, row_idx)
        si = sig; ei = eps; sj = sig; ej = eps
    else
        si = _get_param(f.sigma_nm, i)
        ei = _get_param(f.epsilon_kj_mol, i)
        sj = _get_param(f.sigma_nm, j)
        ej = _get_param(f.epsilon_kj_mol, j)
        sig, eps = _mix_pair(f.mixing, si, ei, sj, ej)
    end
    c4 = _get_param(f.c4_kj_nm4_mol, row_idx)

    u_raw, dudr_raw, lj, slope, r4 = _lj1264_eval(r, sig, eps, c4)
    S = 1.0; dS = 0.0
    rs = f.switch_nm
    if rs !== nothing
        S, dS = quintic_switch(r, rs, rc::Float64)
    end
    sc = _pair_scale(f.scale_keys, f.scale_vals, pk)
    u = sc * S * u_raw
    dudr = sc * (dudr_raw * S + u_raw * dS)

    if F !== nothing
        c = -dudr / r
        @inbounds begin
            fx = c * d.x; fy = c * d.y; fz = c * d.z
            F[1, i] += fx; F[2, i] += fy; F[3, i] += fz
            F[1, j] -= fx; F[2, j] -= fy; F[3, j] -= fz
        end
    end
    if G !== nothing
        _outer_add!(G, dudr / r, d, _frac_disp(box, d))
    end
    if g_out !== nothing
        wt = sc * S
        dsig = wt * (slope / sig)
        deps = wt * lj
        dc4 = wt * (-1.0 / r4)
        if f.mixing === :none
            _accum_param!(g_out, "sigma_nm", f.sigma_nm, row_idx, dsig)
            _accum_param!(g_out, "epsilon_kj_mol", f.epsilon_kj_mol, row_idx, deps)
        else
            dsi, dei, dsj, dej = _mix_pullback(f.mixing, si, ei, sj, ej, sig, eps, dsig, deps)
            _accum_param!(g_out, "sigma_nm", f.sigma_nm, i, dsi)
            _accum_param!(g_out, "sigma_nm", f.sigma_nm, j, dsj)
            _accum_param!(g_out, "epsilon_kj_mol", f.epsilon_kj_mol, i, dei)
            _accum_param!(g_out, "epsilon_kj_mol", f.epsilon_kj_mol, j, dej)
        end
        _accum_param!(g_out, "c4_kj_nm4_mol", f.c4_kj_nm4_mol, row_idx, dc4)
        if rs !== nothing && r >= rs
            t = (r - rs) / (rc::Float64 - rs)
            g_out["switch_nm"] = get(g_out, "switch_nm", 0.0) - sc * u_raw * dS * (1.0 - t)
            g_out["cutoff_nm"] = get(g_out, "cutoff_nm", 0.0) - sc * u_raw * dS * t
        end
        if !isempty(f.scale_keys)
            idx_sc = searchsortedfirst(f.scale_keys, pk)
            if idx_sc <= length(f.scale_keys) && @inbounds f.scale_keys[idx_sc] == pk
                sk_str = "scale.$i.$j"
                g_out[sk_str] = get(g_out, sk_str, 0.0) + S * u_raw
            end
        end
    end
    return u
end

# Shared parameter-gradient accumulator & loop driver for all 3 pair factors

@inline function _accum_param!(g::Dict{String,Any}, key::String, ::Float64, ::Int, val::Float64)
    g[key] = Float64(get(g, key, 0.0)) + val
    return nothing
end

@inline function _accum_param!(g::Dict{String,Any}, key::String, v::Vector{Float64}, idx::Int, val::Float64)
    arr = g[key]::Vector{Float64}
    @inbounds arr[idx] += val
    return nothing
end

function _init_pair_param_grads!(g::AbstractDict{String}, f::MiePairFactor, N::Int)
    g["sigma_nm"] = f.sigma_nm isa Vector ? zeros(Float64, length(f.sigma_nm)) : 0.0
    g["epsilon_kj_mol"] = f.epsilon_kj_mol isa Vector ? zeros(Float64, length(f.epsilon_kj_mol)) : 0.0
    g["n"] = f.n isa Vector ? zeros(Float64, length(f.n)) : 0.0
    g["m"] = f.m isa Vector ? zeros(Float64, length(f.m)) : 0.0
    if f.switch_nm !== nothing
        g["switch_nm"] = 0.0
        g["cutoff_nm"] = 0.0
    end
    return nothing
end

function _init_pair_param_grads!(g::AbstractDict{String}, f::Buffered147Factor, N::Int)
    g["rmin_nm"] = f.rmin_nm isa Vector ? zeros(Float64, length(f.rmin_nm)) : 0.0
    g["epsilon_kj_mol"] = f.epsilon_kj_mol isa Vector ? zeros(Float64, length(f.epsilon_kj_mol)) : 0.0
    g["delta"] = f.delta isa Vector ? zeros(Float64, length(f.delta)) : 0.0
    g["gamma"] = f.gamma isa Vector ? zeros(Float64, length(f.gamma)) : 0.0
    if f.switch_nm !== nothing
        g["switch_nm"] = 0.0
        g["cutoff_nm"] = 0.0
    end
    return nothing
end

function _init_pair_param_grads!(g::AbstractDict{String}, f::LJ1264Factor, N::Int)
    g["sigma_nm"] = f.sigma_nm isa Vector ? zeros(Float64, length(f.sigma_nm)) : 0.0
    g["epsilon_kj_mol"] = f.epsilon_kj_mol isa Vector ? zeros(Float64, length(f.epsilon_kj_mol)) : 0.0
    g["c4_kj_nm4_mol"] = f.c4_kj_nm4_mol isa Vector ? zeros(Float64, length(f.c4_kj_nm4_mol)) : 0.0
    if f.switch_nm !== nothing
        g["switch_nm"] = 0.0
        g["cutoff_nm"] = 0.0
    end
    return nothing
end

const _AnyPairFactor = Union{MiePairFactor,Buffered147Factor,LJ1264Factor}

@inline _eval_one_pair!(F, G, f::MiePairFactor, q, box, i, j, row_idx, g_out) =
    _eval_mie_pair!(F, G, f, q, box, i, j, row_idx, g_out)
@inline _eval_one_pair!(F, G, f::Buffered147Factor, q, box, i, j, row_idx, g_out) =
    _eval_buf147_pair!(F, G, f, q, box, i, j, row_idx, g_out)
@inline _eval_one_pair!(F, G, f::LJ1264Factor, q, box, i, j, row_idx, g_out) =
    _eval_lj1264_pair!(F, G, f, q, box, i, j, row_idx, g_out)

function _run_pair_factor!(F, G, f::_AnyPairFactor, q::AbstractMatrix{Float64},
                           ctx::Factors.Context, g_out::Union{Nothing,Dict{String,Any}})
    N = size(q, 2)
    box = ctx.box
    U = 0.0
    if f.pairs_i !== nothing
        pi = f.pairs_i; pj = f.pairs_j
        @inbounds for k in eachindex(pi)
            u = _eval_one_pair!(F, G, f, q, box, pi[k], pj[k], k, g_out)
            isfinite(u) || return Inf
            U += u
        end
    elseif _can_use_tile_cache(box, f.cutoff_nm, f.skin_nm)
        tc = _unwrap_tile_cache(f.tile_cache, f._internal_cache, q, box, f.cutoff_nm::Float64, f.skin_nm)
        ord = tc.order
        @inbounds for tp in 1:Neighbors.num_tile_pairs(tc)
            ti = Int(tc.tile_pairs_i[tp]); tj = Int(tc.tile_pairs_j[tp])
            si = Int(tc.tile_starts[ti]); ei = Int(tc.tile_ends[ti])
            sj = Int(tc.tile_starts[tj]); ej = Int(tc.tile_ends[tj])
            if ti == tj
                for ia in si:(ei - 1)
                    a = Int(ord[ia])
                    for ib in (ia + 1):ei
                        b = Int(ord[ib])
                        i, j = a < b ? (a, b) : (b, a)
                        u = _eval_one_pair!(F, G, f, q, box, i, j, 1, g_out)
                        isfinite(u) || return Inf
                        U += u
                    end
                end
            else
                for ia in si:ei
                    a = Int(ord[ia])
                    for ib in sj:ej
                        b = Int(ord[ib])
                        i, j = a < b ? (a, b) : (b, a)
                        u = _eval_one_pair!(F, G, f, q, box, i, j, 1, g_out)
                        isfinite(u) || return Inf
                        U += u
                    end
                end
            end
        end
    else
        @inbounds for i in 1:(N - 1)
            for j in (i + 1):N
                u = _eval_one_pair!(F, G, f, q, box, i, j, 1, g_out)
                isfinite(u) || return Inf
                U += u
            end
        end
    end
    return U
end

function Factors.evaluate!(F::AbstractMatrix{Float64}, f::_AnyPairFactor,
                           q::AbstractMatrix{Float64}, ctx::Factors.Context)
    return _run_pair_factor!(F, nothing, f, q, ctx, nothing)
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::_AnyPairFactor,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    Factors.force_consistent(f) ||
        throw(ArgumentError("$(nameof(typeof(f))) with unswitched cutoff is not force-consistent"))
    !(ctx.box isa NoBox) ||
        throw(Types.UnsupportedGeometry("no periodic box: box derivative requires lattice vectors"))
    u = _run_pair_factor!(nothing, G, f, q, ctx, nothing)
    isfinite(u) || (G .= Inf)
    return G
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, f::_AnyPairFactor,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    local_g = Dict{String,Any}()
    _init_pair_param_grads!(local_g, f, size(q, 2))
    u = _run_pair_factor!(nothing, nothing, f, q, ctx, local_g)
    for (k, v) in local_g
        if haskey(g, k) && g[k] isa AbstractArray
            g[k] .+= v
        elseif haskey(g, k)
            g[k] += v
        else
            g[k] = v
        end
    end
    return u
end

# ---------------------------------------------------------------------------
# 4. SlabDipoleCorrectionFactor
# ---------------------------------------------------------------------------

"""
    SlabDipoleCorrectionFactor(charges; coulomb_constant=COULOMB_KJ_NM_MOL_E2)

Yeh-Berkowitz 2D slab dipole correction:
`U = 2π * k_coul * (M ⋅ n̂)^2 / V`, where `n̂ = normalize(h[:, 1] × h[:, 2])`,
`M = Σ_i q_i * r_i`, and `V = det(h)`. Requires a neutral system (`Σ q_i ≈ 0`)
and a periodic box (`OrthorhombicBox` or `TriclinicBox`).
"""
struct SlabDipoleCorrectionFactor <: Factors.AbstractFactor
    charges::Vector{Float64}
    coulomb_constant::Float64
    support::Vector{Int}
    function SlabDipoleCorrectionFactor(charges::AbstractVector{<:Real};
                                        coulomb_constant::Real = COULOMB_KJ_NM_MOL_E2)
        qv = Float64[Float64(z) for z in charges]
        all(isfinite, qv) || throw(ArgumentError("charges must be finite"))
        abs(sum(qv)) <= 1e-10 || throw(ArgumentError("slab dipole correction requires a neutral charge vector, got sum=$(sum(qv))"))
        kc = Float64(coulomb_constant)
        (isfinite(kc) && kc > 0.0) || throw(ArgumentError("coulomb_constant must be positive"))
        return new(qv, kc, collect(1:length(qv)))
    end
end

Factors.factor_support_size(f::SlabDipoleCorrectionFactor) = length(f.charges)
Factors.read_support(f::SlabDipoleCorrectionFactor) = f.support
Factors.is_local(::SlabDipoleCorrectionFactor) = false
Factors.force_consistent(::SlabDipoleCorrectionFactor) = true

@inline function _slab_normal(box::OrthorhombicBox)
    return (0.0, 0.0, 1.0)
end

@inline function _slab_normal(box::TriclinicBox)
    H = box.H
    @inbounds begin
        cx = H[2, 1] * H[3, 2] - H[3, 1] * H[2, 2]
        cy = H[3, 1] * H[1, 2] - H[1, 1] * H[3, 2]
        cz = H[1, 1] * H[2, 2] - H[2, 1] * H[1, 2]
    end
    nrm = sqrt(cx * cx + cy * cy + cz * cz)
    nrm > 0.0 || throw(Types.InvalidGeometry("degenerate slab lattice vectors"))
    invn = 1.0 / nrm
    return (cx * invn, cy * invn, cz * invn)
end

@inline function _slab_normal(::NoBox)
    throw(Types.UnsupportedGeometry("SlabDipoleCorrectionFactor requires a periodic box"))
end

function Factors.evaluate!(F::AbstractMatrix{Float64}, f::SlabDipoleCorrectionFactor,
                           q::AbstractMatrix{Float64}, ctx::Factors.Context)
    N = size(q, 2)
    N == length(f.charges) || throw(Types.InvalidState("atom count $N != charges length $(length(f.charges))"))
    nx, ny, nz = _slab_normal(ctx.box)
    V = box_volume(ctx.box)
    M_n = 0.0
    @inbounds for i in 1:N
        h_i = q[1, i] * nx + q[2, i] * ny + q[3, i] * nz
        M_n += f.charges[i] * h_i
    end
    pref = 2.0 * π / V
    u = f.coulomb_constant * pref * M_n * M_n
    slope = 2.0 * f.coulomb_constant * pref * M_n
    @inbounds for i in 1:N
        sc = -slope * f.charges[i]
        F[1, i] += sc * nx
        F[2, i] += sc * ny
        F[3, i] += sc * nz
    end
    return u
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::SlabDipoleCorrectionFactor,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    N = size(q, 2)
    N == length(f.charges) || throw(Types.InvalidState("atom count $N != charges length $(length(f.charges))"))
    nx, ny, nz = _slab_normal(ctx.box)
    V = box_volume(ctx.box)
    M_n = 0.0
    @inbounds for i in 1:N
        M_n += f.charges[i] * (q[1, i] * nx + q[2, i] * ny + q[3, i] * nz)
    end
    u = f.coulomb_constant * (2.0 * π / V) * M_n * M_n
    # A = 2 n n' - I, G += u * A * inv(h)'
    nvec = Float64[nx, ny, nz]
    A = 2.0 * (nvec * transpose(nvec)) - Matrix{Float64}(I, 3, 3)
    hinvT = _box_inv_transpose(ctx.box)
    G .+= u .* (A * hinvT)
    return G
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, f::SlabDipoleCorrectionFactor,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    N = size(q, 2)
    N == length(f.charges) || throw(Types.InvalidState("atom count $N != charges length $(length(f.charges))"))
    nx, ny, nz = _slab_normal(ctx.box)
    V = box_volume(ctx.box)
    heights = Vector{Float64}(undef, N)
    M_n = 0.0
    @inbounds for i in 1:N
        hi = q[1, i] * nx + q[2, i] * ny + q[3, i] * nz
        heights[i] = hi
        M_n += f.charges[i] * hi
    end
    pref = 2.0 * π / V
    u = f.coulomb_constant * pref * M_n * M_n
    slope = 2.0 * f.coulomb_constant * pref * M_n
    dq = slope .* heights
    if haskey(g, "charges")
        g["charges"] .+= dq
    else
        g["charges"] = dq
    end
    g["coulomb_constant"] = get(g, "coulomb_constant", 0.0) + pref * M_n * M_n
    return u
end

# ---------------------------------------------------------------------------
# Internal coordinate helpers (zero-allocation, exact across cis/trans)
# ---------------------------------------------------------------------------

@inline function _bond_geom(box::AbstractBox, q::AbstractMatrix{Float64}, a::Int, b::Int)
    e = unwrap_displacement(box, q, b, a)
    r2 = norm2(e)
    r2 < 1e-24 && return nothing
    return (e, sqrt(r2))
end

@inline function _angle_geom(box::AbstractBox, q::AbstractMatrix{Float64}, a::Int, b::Int, c::Int)
    e1 = unwrap_displacement(box, q, b, a)
    e2 = unwrap_displacement(box, q, c, b)
    r1sq = norm2(e1); r2sq = norm2(e2)
    (r1sq < 1e-24 || r2sq < 1e-24) && return nothing
    r1 = sqrt(r1sq); r2 = sqrt(r2sq)
    u = _scale3(e1, -1.0 / r1)
    v = _scale3(e2, 1.0 / r2)
    nrm_vec = _cross3(u, v)
    sine = sqrt(norm2(nrm_vec))
    sine <= 1e-14 && return nothing
    nhat = _scale3(nrm_vec, 1.0 / sine)
    theta = atan(sine, _dot3(u, v))
    de1 = _scale3(_cross3(u, nhat), -1.0 / r1)
    de2 = _scale3(_cross3(nhat, v), 1.0 / r2)
    return (theta, e1, e2, de1, de2)
end

@inline function _torsion_cos_geom(box::AbstractBox, q::AbstractMatrix{Float64},
                                   a::Int, b::Int, c::Int, d::Int)
    e1 = unwrap_displacement(box, q, b, a)
    e2 = unwrap_displacement(box, q, c, b)
    e3 = unwrap_displacement(box, q, d, c)
    r1sq = norm2(e1); r2sq = norm2(e2); r3sq = norm2(e3)
    (r1sq < 1e-24 || r2sq < 1e-24 || r3sq < 1e-24) && return nothing
    r1 = sqrt(r1sq); r2 = sqrt(r2sq); r3 = sqrt(r3sq)
    axis = _scale3(e2, 1.0 / r2)
    end1 = _scale3(e1, -1.0)
    end2 = e3
    along1 = _dot3(end1, axis)
    along2 = _dot3(end2, axis)
    p1 = SVector3(end1.x - along1 * axis.x, end1.y - along1 * axis.y, end1.z - along1 * axis.z)
    p2 = SVector3(end2.x - along2 * axis.x, end2.y - along2 * axis.y, end2.z - along2 * axis.z)
    pn1 = sqrt(norm2(p1)); pn2 = sqrt(norm2(p2))
    (pn1 <= 1e-14 * r1 || pn2 <= 1e-14 * r3) && return nothing
    d1 = _scale3(p1, 1.0 / pn1)
    d2 = _scale3(p2, 1.0 / pn2)
    cosine = _dot3(d1, d2)
    part1 = SVector3((d2.x - cosine * d1.x) / pn1, (d2.y - cosine * d1.y) / pn1, (d2.z - cosine * d1.z) / pn1)
    part2 = SVector3((d1.x - cosine * d2.x) / pn2, (d1.y - cosine * d2.y) / pn2, (d1.z - cosine * d2.z) / pn2)
    # Enforce orthogonality to axis against roundoff
    ax1 = _dot3(part1, axis); ax2 = _dot3(part2, axis)
    part1 = SVector3(part1.x - ax1 * axis.x, part1.y - ax1 * axis.y, part1.z - ax1 * axis.z)
    part2 = SVector3(part2.x - ax2 * axis.x, part2.y - ax2 * axis.y, part2.z - ax2 * axis.z)
    de1 = _scale3(part1, -1.0)
    de2 = SVector3(-(along1 * part1.x + along2 * part2.x) / r2,
                   -(along1 * part1.y + along2 * part2.y) / r2,
                   -(along1 * part1.z + along2 * part2.z) / r2)
    de3 = part2
    return (cosine, e1, e2, e3, de1, de2, de3)
end

@inline function _scatter_bond!(F, G, box::AbstractBox, a::Int, b::Int,
                                e::SVector3, ge::SVector3)
    if F !== nothing
        @inbounds begin
            F[1, a] += ge.x; F[2, a] += ge.y; F[3, a] += ge.z
            F[1, b] -= ge.x; F[2, b] -= ge.y; F[3, b] -= ge.z
        end
    end
    if G !== nothing
        _outer_add!(G, 1.0, ge, _frac_disp(box, e))
    end
    return nothing
end

@inline function _scatter_angle!(F, G, box::AbstractBox, a::Int, b::Int, c::Int,
                                 e1::SVector3, e2::SVector3, ge1::SVector3, ge2::SVector3)
    if F !== nothing
        @inbounds begin
            F[1, a] += ge1.x;         F[2, a] += ge1.y;         F[3, a] += ge1.z
            F[1, b] += ge2.x - ge1.x; F[2, b] += ge2.y - ge1.y; F[3, b] += ge2.z - ge1.z
            F[1, c] -= ge2.x;         F[2, c] -= ge2.y;         F[3, c] -= ge2.z
        end
    end
    if G !== nothing
        _outer_add!(G, 1.0, ge1, _frac_disp(box, e1))
        _outer_add!(G, 1.0, ge2, _frac_disp(box, e2))
    end
    return nothing
end

@inline function _scatter_torsion!(F, G, box::AbstractBox, a::Int, b::Int, c::Int, d::Int,
                                   e1::SVector3, e2::SVector3, e3::SVector3,
                                   ge1::SVector3, ge2::SVector3, ge3::SVector3)
    if F !== nothing
        @inbounds begin
            F[1, a] += ge1.x;         F[2, a] += ge1.y;         F[3, a] += ge1.z
            F[1, b] += ge2.x - ge1.x; F[2, b] += ge2.y - ge1.y; F[3, b] += ge2.z - ge1.z
            F[1, c] += ge3.x - ge2.x; F[2, c] += ge3.y - ge2.y; F[3, c] += ge3.z - ge2.z
            F[1, d] -= ge3.x;         F[2, d] -= ge3.y;         F[3, d] -= ge3.z
        end
    end
    if G !== nothing
        _outer_add!(G, 1.0, ge1, _frac_disp(box, e1))
        _outer_add!(G, 1.0, ge2, _frac_disp(box, e2))
        _outer_add!(G, 1.0, ge3, _frac_disp(box, e3))
    end
    return nothing
end

function _vec_param(v, n::Int, name::String; allow_zero::Bool = true, positive::Bool = false)
    if v isa Real
        vf = Float64(v)
        isfinite(vf) || throw(ArgumentError("$name must be finite"))
        positive && vf <= 0.0 && throw(ArgumentError("$name must be positive"))
        !allow_zero && vf <= 0.0 && throw(ArgumentError("$name must be positive"))
        return fill(vf, n)
    elseif v isa AbstractVector{<:Real}
        length(v) == n || throw(DimensionMismatch("$name length $(length(v)) != $n"))
        out = Float64[Float64(x) for x in v]
        all(isfinite, out) || throw(ArgumentError("$name contains non-finite entries"))
        positive && (all(>(0.0), out) || throw(ArgumentError("$name must be positive")))
        return out
    else
        throw(ArgumentError("$name must be Real or AbstractVector{<:Real}"))
    end
end

function _mat_param(v, rows::Int, n::Int, name::String)
    if v isa AbstractVector{<:Real} || v isa Tuple
        length(v) == rows || throw(DimensionMismatch("$name must have $rows entries, got $(length(v))"))
        col = Float64[Float64(x) for x in v]
        all(isfinite, col) || throw(ArgumentError("$name contains non-finite entries"))
        out = Matrix{Float64}(undef, rows, n)
        @inbounds for j in 1:n, r in 1:rows
            out[r, j] = col[r]
        end
        return out
    elseif v isa AbstractMatrix{<:Real}
        if size(v) == (rows, n)
            out = Matrix{Float64}(v)
        elseif size(v) == (n, rows)
            out = Matrix{Float64}(transpose(v))
        else
            throw(DimensionMismatch("$name must have size ($rows, $n) or ($n, $rows), got $(size(v))"))
        end
        all(isfinite, out) || throw(ArgumentError("$name contains non-finite entries"))
        return out
    else
        throw(ArgumentError("$name must be a vector/tuple of length $rows or matrix of size ($rows, $n)"))
    end
end

# ---------------------------------------------------------------------------
# 5. FENEBondFactor (batched)
# ---------------------------------------------------------------------------

"""
    FENEBondFactor(i, j, k, r_max)
    FENEBondFactor(bonds, k, r_max)

Batched FENE spring factor: `U = -0.5 * k * r_max^2 * log(1 - r^2 / r_max^2)`.
"""
struct FENEBondFactor <: Factors.AbstractFactor
    i::Vector{Int}
    j::Vector{Int}
    k::Vector{Float64}
    r_max::Vector{Float64}
    support::Vector{Int}
    function FENEBondFactor(i::AbstractVector{<:Integer}, j::AbstractVector{<:Integer},
                            k, r_max)
        n = length(i)
        length(j) == n || throw(DimensionMismatch("FENE i and j lengths must match"))
        iv = Int[Int(x) for x in i]; jv = Int[Int(x) for x in j]
        @inbounds for m in 1:n
            (iv[m] >= 1 && jv[m] >= 1 && iv[m] != jv[m]) || throw(ArgumentError("invalid FENE bond ($(iv[m]), $(jv[m]))"))
        end
        kv = _vec_param(k, n, "k")
        all(>=(0.0), kv) || throw(ArgumentError("FENE k must be non-negative"))
        rv = _vec_param(r_max, n, "r_max"; positive = true)
        supp = sort!(unique!(vcat(iv, jv)))
        return new(iv, jv, kv, rv, supp)
    end
end

FENEBondFactor(bonds::AbstractVector{<:Tuple{Integer,Integer}}, k, r_max) =
    FENEBondFactor([b[1] for b in bonds], [b[2] for b in bonds], k, r_max)
FENEBondFactor(i::Integer, j::Integer, k::Real, r_max::Real) =
    FENEBondFactor(Int[i], Int[j], Float64[Float64(k)], Float64[Float64(r_max)])

Factors.factor_support_size(f::FENEBondFactor) = length(f.support)
Factors.read_support(f::FENEBondFactor) = f.support
Factors.is_local(::FENEBondFactor) = true
Factors.force_consistent(::FENEBondFactor) = true

function _run_fene!(F, G, f::FENEBondFactor, q::AbstractMatrix{Float64},
                    box::AbstractBox, dk_out::Union{Nothing,Vector{Float64}},
                    dr_out::Union{Nothing,Vector{Float64}})
    U = 0.0
    @inbounds for m in eachindex(f.i)
        bg = _bond_geom(box, q, f.i[m], f.j[m])
        bg === nothing && return Inf
        e, r = bg
        rmax = f.r_max[m]
        r >= rmax && return Inf
        ratio = r / rmax
        z = ratio * ratio
        remaining = z > 0.5 ? ((rmax - r) / rmax) * (1.0 + ratio) : 1.0 - z
        log_term = z > 0.5 ? log(remaining) : log1p(-z)
        dk = -0.5 * rmax * rmax * log_term
        km = f.k[m]
        U += km * dk
        if F !== nothing || G !== nothing
            ge = _scale3(e, km / remaining)
            _scatter_bond!(F, G, box, f.i[m], f.j[m], e, ge)
        end
        if dk_out !== nothing
            dk_out[m] = dk
            slope = z >= 1e-4 ? (log_term + z / remaining) :
                    z * z * (0.5 + z * (2.0 / 3.0 + z * (0.75 + 0.8 * z)))
            dr_out[m] = -km * rmax * slope
        end
    end
    return U
end

@inline function Factors.evaluate!(F::AbstractMatrix{Float64}, f::FENEBondFactor, q::AbstractMatrix{Float64}, ctx::Factors.Context)
    box = ctx.box
    if box isa NoBox
        return _run_fene!(F, nothing, f, q, box, nothing, nothing)
    elseif box isa OrthorhombicBox
        return _run_fene!(F, nothing, f, q, box, nothing, nothing)
    elseif box isa TriclinicBox
        return _run_fene!(F, nothing, f, q, box, nothing, nothing)
    else
        return _run_fene!(F, nothing, f, q, box, nothing, nothing)
    end
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::FENEBondFactor,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    u = _run_fene!(nothing, G, f, q, ctx.box, nothing, nothing)
    isfinite(u) || (G .= Inf)
    return G
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, f::FENEBondFactor,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    n = length(f.i)
    dk = zeros(Float64, n); drm = zeros(Float64, n)
    u = _run_fene!(nothing, nothing, f, q, ctx.box, dk, drm)
    isfinite(u) || return Inf
    g["k"] = haskey(g, "k") ? (g["k"] .+= dk) : dk
    g["r_max"] = haskey(g, "r_max") ? (g["r_max"] .+= drm) : drm
    return u
end

# ---------------------------------------------------------------------------
# 6. RyckaertBellemansFactor (batched)
# ---------------------------------------------------------------------------

"""
    RyckaertBellemansFactor(i, j, k, l, C)
    RyckaertBellemansFactor(torsions, C)

Batched Ryckaert-Bellemans dihedral: `U = sum_{n=0}^5 C_n (-cos φ)^n`, `φ=0` cis.
`C` has shape `(6, M)` (or `(M, 6)` or a 6-element vector/tuple broadcast to all terms).
"""
struct RyckaertBellemansFactor <: Factors.AbstractFactor
    i::Vector{Int}
    j::Vector{Int}
    k::Vector{Int}
    l::Vector{Int}
    C::Matrix{Float64} # 6 x M
    support::Vector{Int}
    function RyckaertBellemansFactor(i::AbstractVector{<:Integer}, j::AbstractVector{<:Integer},
                                     k::AbstractVector{<:Integer}, l::AbstractVector{<:Integer}, C)
        n = length(i)
        (length(j) == n && length(k) == n && length(l) == n) ||
            throw(DimensionMismatch("RyckaertBellemans index vectors must have equal length"))
        iv = Int[Int(x) for x in i]; jv = Int[Int(x) for x in j]
        kv = Int[Int(x) for x in k]; lv = Int[Int(x) for x in l]
        @inbounds for m in 1:n
            a, b, c, d = iv[m], jv[m], kv[m], lv[m]
            (a >= 1 && b >= 1 && c >= 1 && d >= 1 &&
             a != b && a != c && a != d && b != c && b != d && c != d) ||
                throw(ArgumentError("invalid RyckaertBellemans torsion ($a, $b, $c, $d)"))
        end
        Cmat = _mat_param(C, 6, n, "C")
        supp = sort!(unique!(vcat(iv, jv, kv, lv)))
        return new(iv, jv, kv, lv, Cmat, supp)
    end
end

RyckaertBellemansFactor(torsions::AbstractVector{<:NTuple{4,Integer}}, C) =
    RyckaertBellemansFactor([t[1] for t in torsions], [t[2] for t in torsions],
                            [t[3] for t in torsions], [t[4] for t in torsions], C)
RyckaertBellemansFactor(i::Integer, j::Integer, k::Integer, l::Integer, C) =
    RyckaertBellemansFactor(Int[i], Int[j], Int[k], Int[l], C)

Factors.factor_support_size(f::RyckaertBellemansFactor) = length(f.support)
Factors.read_support(f::RyckaertBellemansFactor) = f.support
Factors.is_local(::RyckaertBellemansFactor) = true
Factors.force_consistent(::RyckaertBellemansFactor) = true

function _run_rb!(F, G, f::RyckaertBellemansFactor, q::AbstractMatrix{Float64},
                  box::AbstractBox, dC_out::Union{Nothing,Matrix{Float64}})
    U = 0.0
    @inbounds for m in eachindex(f.i)
        tg = _torsion_cos_geom(box, q, f.i[m], f.j[m], f.k[m], f.l[m])
        tg === nothing && return Inf
        c, e1, e2, e3, de1, de2, de3 = tg
        x = -c
        p0 = 1.0
        p1 = x
        p2 = p1 * x
        p3 = p2 * x
        p4 = p3 * x
        p5 = p4 * x
        c0 = f.C[1, m]; c1 = f.C[2, m]; c2 = f.C[3, m]
        c3 = f.C[4, m]; c4 = f.C[5, m]; c5 = f.C[6, m]
        U += c0 * p0 + c1 * p1 + c2 * p2 + c3 * p3 + c4 * p4 + c5 * p5
        if F !== nothing || G !== nothing
            du_dc = -(c1 * p0 + 2.0 * c2 * p1 + 3.0 * c3 * p2 + 4.0 * c4 * p3 + 5.0 * c5 * p4)
            _scatter_torsion!(F, G, box, f.i[m], f.j[m], f.k[m], f.l[m],
                              e1, e2, e3,
                              _scale3(de1, du_dc), _scale3(de2, du_dc), _scale3(de3, du_dc))
        end
        if dC_out !== nothing
            dC_out[1, m] = p0; dC_out[2, m] = p1; dC_out[3, m] = p2
            dC_out[4, m] = p3; dC_out[5, m] = p4; dC_out[6, m] = p5
        end
    end
    return U
end

@inline function Factors.evaluate!(F::AbstractMatrix{Float64}, f::RyckaertBellemansFactor, q::AbstractMatrix{Float64}, ctx::Factors.Context)
    box = ctx.box
    if box isa NoBox
        return _run_rb!(F, nothing, f, q, box, nothing)
    elseif box isa OrthorhombicBox
        return _run_rb!(F, nothing, f, q, box, nothing)
    elseif box isa TriclinicBox
        return _run_rb!(F, nothing, f, q, box, nothing)
    else
        return _run_rb!(F, nothing, f, q, box, nothing)
    end
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::RyckaertBellemansFactor,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    u = _run_rb!(nothing, G, f, q, ctx.box, nothing)
    isfinite(u) || (G .= Inf)
    return G
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, f::RyckaertBellemansFactor,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    dC = zeros(Float64, 6, length(f.i))
    u = _run_rb!(nothing, nothing, f, q, ctx.box, dC)
    isfinite(u) || return Inf
    g["C"] = haskey(g, "C") ? (g["C"] .+= dC) : dC
    return u
end

# ---------------------------------------------------------------------------
# 7. BondBondFactor (batched)
# ---------------------------------------------------------------------------

"""
    BondBondFactor(i1, j1, i2, j2, k, r1_0, r2_0)
    BondBondFactor(bonds1, bonds2, k, r1_0, r2_0)

Batched Class-II bond-bond cross term: `U = k * (r1 - r1_0) * (r2 - r2_0)`.
"""
struct BondBondFactor <: Factors.AbstractFactor
    i1::Vector{Int}; j1::Vector{Int}
    i2::Vector{Int}; j2::Vector{Int}
    k::Vector{Float64}
    r1_0::Vector{Float64}
    r2_0::Vector{Float64}
    support::Vector{Int}
    function BondBondFactor(i1::AbstractVector{<:Integer}, j1::AbstractVector{<:Integer},
                            i2::AbstractVector{<:Integer}, j2::AbstractVector{<:Integer},
                            k, r1_0, r2_0)
        n = length(i1)
        (length(j1) == n && length(i2) == n && length(j2) == n) ||
            throw(DimensionMismatch("BondBond index vectors must have equal length"))
        v1 = Int[Int(x) for x in i1]; v2 = Int[Int(x) for x in j1]
        v3 = Int[Int(x) for x in i2]; v4 = Int[Int(x) for x in j2]
        @inbounds for m in 1:n
            (v1[m] >= 1 && v2[m] >= 1 && v1[m] != v2[m]) || throw(ArgumentError("invalid bond1"))
            (v3[m] >= 1 && v4[m] >= 1 && v3[m] != v4[m]) || throw(ArgumentError("invalid bond2"))
        end
        kv = _vec_param(k, n, "k")
        r1v = _vec_param(r1_0, n, "r1_0")
        r2v = _vec_param(r2_0, n, "r2_0")
        supp = sort!(unique!(vcat(v1, v2, v3, v4)))
        return new(v1, v2, v3, v4, kv, r1v, r2v, supp)
    end
end

BondBondFactor(b1::AbstractVector{<:Tuple{Integer,Integer}},
               b2::AbstractVector{<:Tuple{Integer,Integer}}, k, r1_0, r2_0) =
    BondBondFactor([x[1] for x in b1], [x[2] for x in b1],
                   [x[1] for x in b2], [x[2] for x in b2], k, r1_0, r2_0)
BondBondFactor(b1::Tuple{Integer,Integer}, b2::Tuple{Integer,Integer}, k::Real, r1_0::Real, r2_0::Real) =
    BondBondFactor(Int[b1[1]], Int[b1[2]], Int[b2[1]], Int[b2[2]], k, r1_0, r2_0)

Factors.factor_support_size(f::BondBondFactor) = length(f.support)
Factors.read_support(f::BondBondFactor) = f.support
Factors.is_local(::BondBondFactor) = true
Factors.force_consistent(::BondBondFactor) = true

function _run_bond_bond!(F, G, f::BondBondFactor, q::AbstractMatrix{Float64},
                         box::AbstractBox, dk_out, dr1_out, dr2_out)
    U = 0.0
    @inbounds for m in eachindex(f.i1)
        g1 = _bond_geom(box, q, f.i1[m], f.j1[m])
        g2 = _bond_geom(box, q, f.i2[m], f.j2[m])
        (g1 === nothing || g2 === nothing) && return Inf
        e1, r1 = g1; e2, r2 = g2
        dr1 = r1 - f.r1_0[m]
        dr2 = r2 - f.r2_0[m]
        km = f.k[m]
        U += km * dr1 * dr2
        if F !== nothing || G !== nothing
            _scatter_bond!(F, G, box, f.i1[m], f.j1[m], e1, _scale3(e1, km * dr2 / r1))
            _scatter_bond!(F, G, box, f.i2[m], f.j2[m], e2, _scale3(e2, km * dr1 / r2))
        end
        if dk_out !== nothing
            dk_out[m] = dr1 * dr2
            dr1_out[m] = -km * dr2
            dr2_out[m] = -km * dr1
        end
    end
    return U
end

@inline function Factors.evaluate!(F::AbstractMatrix{Float64}, f::BondBondFactor, q::AbstractMatrix{Float64}, ctx::Factors.Context)
    box = ctx.box
    if box isa NoBox
        return _run_bond_bond!(F, nothing, f, q, box, nothing, nothing, nothing)
    elseif box isa OrthorhombicBox
        return _run_bond_bond!(F, nothing, f, q, box, nothing, nothing, nothing)
    elseif box isa TriclinicBox
        return _run_bond_bond!(F, nothing, f, q, box, nothing, nothing, nothing)
    else
        return _run_bond_bond!(F, nothing, f, q, box, nothing, nothing, nothing)
    end
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::BondBondFactor,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    u = _run_bond_bond!(nothing, G, f, q, ctx.box, nothing, nothing, nothing)
    isfinite(u) || (G .= Inf)
    return G
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, f::BondBondFactor,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    n = length(f.i1)
    dk = zeros(Float64, n); dr1 = zeros(Float64, n); dr2 = zeros(Float64, n)
    u = _run_bond_bond!(nothing, nothing, f, q, ctx.box, dk, dr1, dr2)
    isfinite(u) || return Inf
    g["k"] = haskey(g, "k") ? (g["k"] .+= dk) : dk
    g["r1_0"] = haskey(g, "r1_0") ? (g["r1_0"] .+= dr1) : dr1
    g["r2_0"] = haskey(g, "r2_0") ? (g["r2_0"] .+= dr2) : dr2
    return u
end

# ---------------------------------------------------------------------------
# 8. BondAngleFactor (batched)
# ---------------------------------------------------------------------------

"""
    BondAngleFactor(bi, bj, ai, aj, ak, k, r0, theta0)
    BondAngleFactor(bonds, angles, k, r0, theta0)

Batched Class-II bond-angle cross term: `U = k * (r - r0) * (θ - θ0)`.
"""
struct BondAngleFactor <: Factors.AbstractFactor
    bi::Vector{Int}; bj::Vector{Int}
    ai::Vector{Int}; aj::Vector{Int}; ak::Vector{Int}
    k::Vector{Float64}
    r0::Vector{Float64}
    theta0::Vector{Float64}
    support::Vector{Int}
    function BondAngleFactor(bi::AbstractVector{<:Integer}, bj::AbstractVector{<:Integer},
                             ai::AbstractVector{<:Integer}, aj::AbstractVector{<:Integer}, ak::AbstractVector{<:Integer},
                             k, r0, theta0)
        n = length(bi)
        (length(bj) == n && length(ai) == n && length(aj) == n && length(ak) == n) ||
            throw(DimensionMismatch("BondAngle index vectors must have equal length"))
        vbi = Int[Int(x) for x in bi]; vbj = Int[Int(x) for x in bj]
        vai = Int[Int(x) for x in ai]; vaj = Int[Int(x) for x in aj]; vak = Int[Int(x) for x in ak]
        @inbounds for m in 1:n
            (vbi[m] >= 1 && vbj[m] >= 1 && vbi[m] != vbj[m]) || throw(ArgumentError("invalid bond"))
            (vai[m] >= 1 && vaj[m] >= 1 && vak[m] >= 1 &&
             vai[m] != vaj[m] && vai[m] != vak[m] && vaj[m] != vak[m]) || throw(ArgumentError("invalid angle"))
        end
        kv = _vec_param(k, n, "k")
        r0v = _vec_param(r0, n, "r0")
        t0v = _vec_param(theta0, n, "theta0")
        supp = sort!(unique!(vcat(vbi, vbj, vai, vaj, vak)))
        return new(vbi, vbj, vai, vaj, vak, kv, r0v, t0v, supp)
    end
end

BondAngleFactor(bonds::AbstractVector{<:Tuple{Integer,Integer}},
                angles::AbstractVector{<:NTuple{3,Integer}}, k, r0, theta0) =
    BondAngleFactor([b[1] for b in bonds], [b[2] for b in bonds],
                    [a[1] for a in angles], [a[2] for a in angles], [a[3] for a in angles],
                    k, r0, theta0)
BondAngleFactor(bond::Tuple{Integer,Integer}, angle::NTuple{3,Integer}, k::Real, r0::Real, theta0::Real) =
    BondAngleFactor(Int[bond[1]], Int[bond[2]], Int[angle[1]], Int[angle[2]], Int[angle[3]], k, r0, theta0)

Factors.factor_support_size(f::BondAngleFactor) = length(f.support)
Factors.read_support(f::BondAngleFactor) = f.support
Factors.is_local(::BondAngleFactor) = true
Factors.force_consistent(::BondAngleFactor) = true

function _run_bond_angle!(F, G, f::BondAngleFactor, q::AbstractMatrix{Float64},
                          box::AbstractBox, dk_out, dr0_out, dt0_out)
    U = 0.0
    @inbounds for m in eachindex(f.bi)
        bg = _bond_geom(box, q, f.bi[m], f.bj[m])
        ag = _angle_geom(box, q, f.ai[m], f.aj[m], f.ak[m])
        (bg === nothing || ag === nothing) && return Inf
        eb, r = bg
        th, e1, e2, de1, de2 = ag
        dr = r - f.r0[m]
        dth = th - f.theta0[m]
        km = f.k[m]
        U += km * dr * dth
        if F !== nothing || G !== nothing
            _scatter_bond!(F, G, box, f.bi[m], f.bj[m], eb, _scale3(eb, km * dth / r))
            du_dth = km * dr
            _scatter_angle!(F, G, box, f.ai[m], f.aj[m], f.ak[m],
                            e1, e2, _scale3(de1, du_dth), _scale3(de2, du_dth))
        end
        if dk_out !== nothing
            dk_out[m] = dr * dth
            dr0_out[m] = -km * dth
            dt0_out[m] = -km * dr
        end
    end
    return U
end

@inline function Factors.evaluate!(F::AbstractMatrix{Float64}, f::BondAngleFactor, q::AbstractMatrix{Float64}, ctx::Factors.Context)
    box = ctx.box
    if box isa NoBox
        return _run_bond_angle!(F, nothing, f, q, box, nothing, nothing, nothing)
    elseif box isa OrthorhombicBox
        return _run_bond_angle!(F, nothing, f, q, box, nothing, nothing, nothing)
    elseif box isa TriclinicBox
        return _run_bond_angle!(F, nothing, f, q, box, nothing, nothing, nothing)
    else
        return _run_bond_angle!(F, nothing, f, q, box, nothing, nothing, nothing)
    end
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::BondAngleFactor,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    u = _run_bond_angle!(nothing, G, f, q, ctx.box, nothing, nothing, nothing)
    isfinite(u) || (G .= Inf)
    return G
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, f::BondAngleFactor,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    n = length(f.bi)
    dk = zeros(Float64, n); dr0 = zeros(Float64, n); dt0 = zeros(Float64, n)
    u = _run_bond_angle!(nothing, nothing, f, q, ctx.box, dk, dr0, dt0)
    isfinite(u) || return Inf
    g["k"] = haskey(g, "k") ? (g["k"] .+= dk) : dk
    g["r0"] = haskey(g, "r0") ? (g["r0"] .+= dr0) : dr0
    g["theta0"] = haskey(g, "theta0") ? (g["theta0"] .+= dt0) : dt0
    return u
end

# ---------------------------------------------------------------------------
# 9. AngleAngleFactor (batched)
# ---------------------------------------------------------------------------

"""
    AngleAngleFactor(i1, j1, k1, i2, j2, k2, k, theta1_0, theta2_0)
    AngleAngleFactor(angles1, angles2, k, theta1_0, theta2_0)

Batched Class-II angle-angle cross term: `U = k * (θ1 - θ1_0) * (θ2 - θ2_0)`.
"""
struct AngleAngleFactor <: Factors.AbstractFactor
    i1::Vector{Int}; j1::Vector{Int}; k1::Vector{Int}
    i2::Vector{Int}; j2::Vector{Int}; k2::Vector{Int}
    k::Vector{Float64}
    theta1_0::Vector{Float64}
    theta2_0::Vector{Float64}
    support::Vector{Int}
    function AngleAngleFactor(i1::AbstractVector{<:Integer}, j1::AbstractVector{<:Integer}, k1::AbstractVector{<:Integer},
                              i2::AbstractVector{<:Integer}, j2::AbstractVector{<:Integer}, k2::AbstractVector{<:Integer},
                              k, theta1_0, theta2_0)
        n = length(i1)
        (length(j1) == n && length(k1) == n && length(i2) == n && length(j2) == n && length(k2) == n) ||
            throw(DimensionMismatch("AngleAngle index vectors must have equal length"))
        vi1 = Int[Int(x) for x in i1]; vj1 = Int[Int(x) for x in j1]; vk1 = Int[Int(x) for x in k1]
        vi2 = Int[Int(x) for x in i2]; vj2 = Int[Int(x) for x in j2]; vk2 = Int[Int(x) for x in k2]
        @inbounds for m in 1:n
            (vi1[m] >= 1 && vj1[m] >= 1 && vk1[m] >= 1 &&
             vi1[m] != vj1[m] && vi1[m] != vk1[m] && vj1[m] != vk1[m]) || throw(ArgumentError("invalid angle1"))
            (vi2[m] >= 1 && vj2[m] >= 1 && vk2[m] >= 1 &&
             vi2[m] != vj2[m] && vi2[m] != vk2[m] && vj2[m] != vk2[m]) || throw(ArgumentError("invalid angle2"))
        end
        kv = _vec_param(k, n, "k")
        t1v = _vec_param(theta1_0, n, "theta1_0")
        t2v = _vec_param(theta2_0, n, "theta2_0")
        supp = sort!(unique!(vcat(vi1, vj1, vk1, vi2, vj2, vk2)))
        return new(vi1, vj1, vk1, vi2, vj2, vk2, kv, t1v, t2v, supp)
    end
end

AngleAngleFactor(a1::AbstractVector{<:NTuple{3,Integer}},
                 a2::AbstractVector{<:NTuple{3,Integer}}, k, theta1_0, theta2_0) =
    AngleAngleFactor([x[1] for x in a1], [x[2] for x in a1], [x[3] for x in a1],
                     [x[1] for x in a2], [x[2] for x in a2], [x[3] for x in a2],
                     k, theta1_0, theta2_0)
AngleAngleFactor(a1::NTuple{3,Integer}, a2::NTuple{3,Integer}, k::Real, theta1_0::Real, theta2_0::Real) =
    AngleAngleFactor(Int[a1[1]], Int[a1[2]], Int[a1[3]], Int[a2[1]], Int[a2[2]], Int[a2[3]], k, theta1_0, theta2_0)

Factors.factor_support_size(f::AngleAngleFactor) = length(f.support)
Factors.read_support(f::AngleAngleFactor) = f.support
Factors.is_local(::AngleAngleFactor) = true
Factors.force_consistent(::AngleAngleFactor) = true

function _run_angle_angle!(F, G, f::AngleAngleFactor, q::AbstractMatrix{Float64},
                           box::AbstractBox, dk_out, dt1_out, dt2_out)
    U = 0.0
    @inbounds for m in eachindex(f.i1)
        ag1 = _angle_geom(box, q, f.i1[m], f.j1[m], f.k1[m])
        ag2 = _angle_geom(box, q, f.i2[m], f.j2[m], f.k2[m])
        (ag1 === nothing || ag2 === nothing) && return Inf
        th1, e11, e12, de11, de12 = ag1
        th2, e21, e22, de21, de22 = ag2
        d1 = th1 - f.theta1_0[m]
        d2 = th2 - f.theta2_0[m]
        km = f.k[m]
        U += km * d1 * d2
        if F !== nothing || G !== nothing
            g1 = km * d2; g2 = km * d1
            _scatter_angle!(F, G, box, f.i1[m], f.j1[m], f.k1[m],
                            e11, e12, _scale3(de11, g1), _scale3(de12, g1))
            _scatter_angle!(F, G, box, f.i2[m], f.j2[m], f.k2[m],
                            e21, e22, _scale3(de21, g2), _scale3(de22, g2))
        end
        if dk_out !== nothing
            dk_out[m] = d1 * d2
            dt1_out[m] = -km * d2
            dt2_out[m] = -km * d1
        end
    end
    return U
end

@inline function Factors.evaluate!(F::AbstractMatrix{Float64}, f::AngleAngleFactor, q::AbstractMatrix{Float64}, ctx::Factors.Context)
    box = ctx.box
    if box isa NoBox
        return _run_angle_angle!(F, nothing, f, q, box, nothing, nothing, nothing)
    elseif box isa OrthorhombicBox
        return _run_angle_angle!(F, nothing, f, q, box, nothing, nothing, nothing)
    elseif box isa TriclinicBox
        return _run_angle_angle!(F, nothing, f, q, box, nothing, nothing, nothing)
    else
        return _run_angle_angle!(F, nothing, f, q, box, nothing, nothing, nothing)
    end
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::AngleAngleFactor,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    u = _run_angle_angle!(nothing, G, f, q, ctx.box, nothing, nothing, nothing)
    isfinite(u) || (G .= Inf)
    return G
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, f::AngleAngleFactor,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    n = length(f.i1)
    dk = zeros(Float64, n); dt1 = zeros(Float64, n); dt2 = zeros(Float64, n)
    u = _run_angle_angle!(nothing, nothing, f, q, ctx.box, dk, dt1, dt2)
    isfinite(u) || return Inf
    g["k"] = haskey(g, "k") ? (g["k"] .+= dk) : dk
    g["theta1_0"] = haskey(g, "theta1_0") ? (g["theta1_0"] .+= dt1) : dt1
    g["theta2_0"] = haskey(g, "theta2_0") ? (g["theta2_0"] .+= dt2) : dt2
    return u
end

# ---------------------------------------------------------------------------
# 10. BondTorsionFactor (batched)
# ---------------------------------------------------------------------------

"""
    BondTorsionFactor(bi, bj, ti, tj, tk, tl, A, r0)
    BondTorsionFactor(bonds, torsions, A, r0)

Batched Class-II bond-torsion cross term: `U = (r - r0) * sum_{n=1}^3 A_n cos(n φ)`.
"""
struct BondTorsionFactor <: Factors.AbstractFactor
    bi::Vector{Int}; bj::Vector{Int}
    ti::Vector{Int}; tj::Vector{Int}; tk::Vector{Int}; tl::Vector{Int}
    A::Matrix{Float64} # 3 x M
    r0::Vector{Float64}
    support::Vector{Int}
    function BondTorsionFactor(bi::AbstractVector{<:Integer}, bj::AbstractVector{<:Integer},
                               ti::AbstractVector{<:Integer}, tj::AbstractVector{<:Integer},
                               tk::AbstractVector{<:Integer}, tl::AbstractVector{<:Integer},
                               A, r0)
        n = length(bi)
        (length(bj) == n && length(ti) == n && length(tj) == n && length(tk) == n && length(tl) == n) ||
            throw(DimensionMismatch("BondTorsion index vectors must have equal length"))
        vbi = Int[Int(x) for x in bi]; vbj = Int[Int(x) for x in bj]
        vti = Int[Int(x) for x in ti]; vtj = Int[Int(x) for x in tj]
        vtk = Int[Int(x) for x in tk]; vtl = Int[Int(x) for x in tl]
        @inbounds for m in 1:n
            (vbi[m] >= 1 && vbj[m] >= 1 && vbi[m] != vbj[m]) || throw(ArgumentError("invalid bond"))
            a, b, c, d = vti[m], vtj[m], vtk[m], vtl[m]
            (a >= 1 && b >= 1 && c >= 1 && d >= 1 &&
             a != b && a != c && a != d && b != c && b != d && c != d) || throw(ArgumentError("invalid torsion"))
        end
        Amat = _mat_param(A, 3, n, "A")
        r0v = _vec_param(r0, n, "r0")
        supp = sort!(unique!(vcat(vbi, vbj, vti, vtj, vtk, vtl)))
        return new(vbi, vbj, vti, vtj, vtk, vtl, Amat, r0v, supp)
    end
end

BondTorsionFactor(bonds::AbstractVector{<:Tuple{Integer,Integer}},
                  torsions::AbstractVector{<:NTuple{4,Integer}}, A, r0) =
    BondTorsionFactor([b[1] for b in bonds], [b[2] for b in bonds],
                      [t[1] for t in torsions], [t[2] for t in torsions],
                      [t[3] for t in torsions], [t[4] for t in torsions], A, r0)
BondTorsionFactor(bond::Tuple{Integer,Integer}, torsion::NTuple{4,Integer}, A, r0::Real) =
    BondTorsionFactor(Int[bond[1]], Int[bond[2]], Int[torsion[1]], Int[torsion[2]],
                      Int[torsion[3]], Int[torsion[4]], A, r0)

Factors.factor_support_size(f::BondTorsionFactor) = length(f.support)
Factors.read_support(f::BondTorsionFactor) = f.support
Factors.is_local(::BondTorsionFactor) = true
Factors.force_consistent(::BondTorsionFactor) = true

function _run_bond_torsion!(F, G, f::BondTorsionFactor, q::AbstractMatrix{Float64},
                            box::AbstractBox, dA_out, dr0_out)
    U = 0.0
    @inbounds for m in eachindex(f.bi)
        bg = _bond_geom(box, q, f.bi[m], f.bj[m])
        tg = _torsion_cos_geom(box, q, f.ti[m], f.tj[m], f.tk[m], f.tl[m])
        (bg === nothing || tg === nothing) && return Inf
        eb, r = bg
        c, e1, e2, e3, de1, de2, de3 = tg
        t1 = c
        t2 = 2.0 * c * c - 1.0
        t3 = c * (4.0 * c * c - 3.0)
        a1 = f.A[1, m]; a2 = f.A[2, m]; a3 = f.A[3, m]
        series = a1 * t1 + a2 * t2 + a3 * t3
        delta = r - f.r0[m]
        U += delta * series
        if F !== nothing || G !== nothing
            _scatter_bond!(F, G, box, f.bi[m], f.bj[m], eb, _scale3(eb, series / r))
            du_dc = delta * (a1 + 4.0 * a2 * c + a3 * (12.0 * c * c - 3.0))
            _scatter_torsion!(F, G, box, f.ti[m], f.tj[m], f.tk[m], f.tl[m],
                              e1, e2, e3,
                              _scale3(de1, du_dc), _scale3(de2, du_dc), _scale3(de3, du_dc))
        end
        if dA_out !== nothing
            dA_out[1, m] = delta * t1
            dA_out[2, m] = delta * t2
            dA_out[3, m] = delta * t3
            dr0_out[m] = -series
        end
    end
    return U
end

@inline function Factors.evaluate!(F::AbstractMatrix{Float64}, f::BondTorsionFactor, q::AbstractMatrix{Float64}, ctx::Factors.Context)
    box = ctx.box
    if box isa NoBox
        return _run_bond_torsion!(F, nothing, f, q, box, nothing, nothing)
    elseif box isa OrthorhombicBox
        return _run_bond_torsion!(F, nothing, f, q, box, nothing, nothing)
    elseif box isa TriclinicBox
        return _run_bond_torsion!(F, nothing, f, q, box, nothing, nothing)
    else
        return _run_bond_torsion!(F, nothing, f, q, box, nothing, nothing)
    end
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::BondTorsionFactor,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    u = _run_bond_torsion!(nothing, G, f, q, ctx.box, nothing, nothing)
    isfinite(u) || (G .= Inf)
    return G
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, f::BondTorsionFactor,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    n = length(f.bi)
    dA = zeros(Float64, 3, n); dr0 = zeros(Float64, n)
    u = _run_bond_torsion!(nothing, nothing, f, q, ctx.box, dA, dr0)
    isfinite(u) || return Inf
    g["A"] = haskey(g, "A") ? (g["A"] .+= dA) : dA
    g["r0"] = haskey(g, "r0") ? (g["r0"] .+= dr0) : dr0
    return u
end

# ---------------------------------------------------------------------------
# 11. AngleTorsionFactor (batched)
# ---------------------------------------------------------------------------

"""
    AngleTorsionFactor(ai, aj, ak, ti, tj, tk, tl, D, theta0)
    AngleTorsionFactor(angles, torsions, D, theta0)

Batched Class-II angle-torsion cross term: `U = (θ - θ0) * sum_{n=1}^3 D_n cos(n φ)`.
"""
struct AngleTorsionFactor <: Factors.AbstractFactor
    ai::Vector{Int}; aj::Vector{Int}; ak::Vector{Int}
    ti::Vector{Int}; tj::Vector{Int}; tk::Vector{Int}; tl::Vector{Int}
    D::Matrix{Float64} # 3 x M
    theta0::Vector{Float64}
    support::Vector{Int}
    function AngleTorsionFactor(ai::AbstractVector{<:Integer}, aj::AbstractVector{<:Integer}, ak::AbstractVector{<:Integer},
                                ti::AbstractVector{<:Integer}, tj::AbstractVector{<:Integer},
                                tk::AbstractVector{<:Integer}, tl::AbstractVector{<:Integer},
                                D, theta0)
        n = length(ai)
        (length(aj) == n && length(ak) == n && length(ti) == n &&
         length(tj) == n && length(tk) == n && length(tl) == n) ||
            throw(DimensionMismatch("AngleTorsion index vectors must have equal length"))
        vai = Int[Int(x) for x in ai]; vaj = Int[Int(x) for x in aj]; vak = Int[Int(x) for x in ak]
        vti = Int[Int(x) for x in ti]; vtj = Int[Int(x) for x in tj]
        vtk = Int[Int(x) for x in tk]; vtl = Int[Int(x) for x in tl]
        @inbounds for m in 1:n
            (vai[m] >= 1 && vaj[m] >= 1 && vak[m] >= 1 &&
             vai[m] != vaj[m] && vai[m] != vak[m] && vaj[m] != vak[m]) || throw(ArgumentError("invalid angle"))
            a, b, c, d = vti[m], vtj[m], vtk[m], vtl[m]
            (a >= 1 && b >= 1 && c >= 1 && d >= 1 &&
             a != b && a != c && a != d && b != c && b != d && c != d) || throw(ArgumentError("invalid torsion"))
        end
        Dmat = _mat_param(D, 3, n, "D")
        t0v = _vec_param(theta0, n, "theta0")
        supp = sort!(unique!(vcat(vai, vaj, vak, vti, vtj, vtk, vtl)))
        return new(vai, vaj, vak, vti, vtj, vtk, vtl, Dmat, t0v, supp)
    end
end

AngleTorsionFactor(angles::AbstractVector{<:NTuple{3,Integer}},
                   torsions::AbstractVector{<:NTuple{4,Integer}}, D, theta0) =
    AngleTorsionFactor([a[1] for a in angles], [a[2] for a in angles], [a[3] for a in angles],
                       [t[1] for t in torsions], [t[2] for t in torsions],
                       [t[3] for t in torsions], [t[4] for t in torsions], D, theta0)
AngleTorsionFactor(angle::NTuple{3,Integer}, torsion::NTuple{4,Integer}, D, theta0::Real) =
    AngleTorsionFactor(Int[angle[1]], Int[angle[2]], Int[angle[3]],
                       Int[torsion[1]], Int[torsion[2]], Int[torsion[3]], Int[torsion[4]], D, theta0)

Factors.factor_support_size(f::AngleTorsionFactor) = length(f.support)
Factors.read_support(f::AngleTorsionFactor) = f.support
Factors.is_local(::AngleTorsionFactor) = true
Factors.force_consistent(::AngleTorsionFactor) = true

function _run_angle_torsion!(F, G, f::AngleTorsionFactor, q::AbstractMatrix{Float64},
                             box::AbstractBox, dD_out, dt0_out)
    U = 0.0
    @inbounds for m in eachindex(f.ai)
        ag = _angle_geom(box, q, f.ai[m], f.aj[m], f.ak[m])
        tg = _torsion_cos_geom(box, q, f.ti[m], f.tj[m], f.tk[m], f.tl[m])
        (ag === nothing || tg === nothing) && return Inf
        th, ae1, ae2, ade1, ade2 = ag
        c, e1, e2, e3, de1, de2, de3 = tg
        t1 = c
        t2 = 2.0 * c * c - 1.0
        t3 = c * (4.0 * c * c - 3.0)
        d1 = f.D[1, m]; d2 = f.D[2, m]; d3 = f.D[3, m]
        series = d1 * t1 + d2 * t2 + d3 * t3
        delta = th - f.theta0[m]
        U += delta * series
        if F !== nothing || G !== nothing
            _scatter_angle!(F, G, box, f.ai[m], f.aj[m], f.ak[m],
                            ae1, ae2, _scale3(ade1, series), _scale3(ade2, series))
            du_dc = delta * (d1 + 4.0 * d2 * c + d3 * (12.0 * c * c - 3.0))
            _scatter_torsion!(F, G, box, f.ti[m], f.tj[m], f.tk[m], f.tl[m],
                              e1, e2, e3,
                              _scale3(de1, du_dc), _scale3(de2, du_dc), _scale3(de3, du_dc))
        end
        if dD_out !== nothing
            dD_out[1, m] = delta * t1
            dD_out[2, m] = delta * t2
            dD_out[3, m] = delta * t3
            dt0_out[m] = -series
        end
    end
    return U
end

@inline function Factors.evaluate!(F::AbstractMatrix{Float64}, f::AngleTorsionFactor, q::AbstractMatrix{Float64}, ctx::Factors.Context)
    box = ctx.box
    if box isa NoBox
        return _run_angle_torsion!(F, nothing, f, q, box, nothing, nothing)
    elseif box isa OrthorhombicBox
        return _run_angle_torsion!(F, nothing, f, q, box, nothing, nothing)
    elseif box isa TriclinicBox
        return _run_angle_torsion!(F, nothing, f, q, box, nothing, nothing)
    else
        return _run_angle_torsion!(F, nothing, f, q, box, nothing, nothing)
    end
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::AngleTorsionFactor,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    u = _run_angle_torsion!(nothing, G, f, q, ctx.box, nothing, nothing)
    isfinite(u) || (G .= Inf)
    return G
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, f::AngleTorsionFactor,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    n = length(f.ai)
    dD = zeros(Float64, 3, n); dt0 = zeros(Float64, n)
    u = _run_angle_torsion!(nothing, nothing, f, q, ctx.box, dD, dt0)
    isfinite(u) || return Inf
    g["D"] = haskey(g, "D") ? (g["D"] .+= dD) : dD
    g["theta0"] = haskey(g, "theta0") ? (g["theta0"] .+= dt0) : dt0
    return u
end

# ---------------------------------------------------------------------------
# 12. Out-of-Plane Virtual Sites & VirtualSiteFactor
# ---------------------------------------------------------------------------

"""
    OutOfPlaneVirtualSite(site, p1, p2, p3, w12, w13, w_cross)
    OutOfPlaneVirtualSite(p1, p2, p3, w12, w13, w_cross)

OpenMM-style out-of-plane virtual site:
`r_v = r_1 + w12 * a + w13 * b + w_cross * (a × b)`
where `a = minimum_image(r_2 - r_1)` and `b = minimum_image(r_3 - r_1)`.
If `site == 0`, `place_out_of_plane_sites` / `VirtualSiteFactor` assigns `N_real + i`.
"""
struct OutOfPlaneVirtualSite
    site::Int
    p1::Int
    p2::Int
    p3::Int
    w12::Float64
    w13::Float64
    w_cross::Float64
    function OutOfPlaneVirtualSite(site::Integer, p1::Integer, p2::Integer, p3::Integer,
                                   w12::Real, w13::Real, w_cross::Real)
        s = Int(site); a = Int(p1); b = Int(p2); c = Int(p3)
        s >= 0 || throw(ArgumentError("virtual site index must be >= 0"))
        (a >= 1 && b >= 1 && c >= 1 && a != b && a != c && b != c) ||
            throw(ArgumentError("virtual site parents ($a, $b, $c) must be positive and distinct"))
        s != 0 && (s != a && s != b && s != c || throw(ArgumentError("virtual site cannot be its own parent")))
        w1 = Float64(w12); w2 = Float64(w13); wc = Float64(w_cross)
        (isfinite(w1) && isfinite(w2) && isfinite(wc)) || throw(ArgumentError("virtual site weights must be finite"))
        return new(s, a, b, c, w1, w2, wc)
    end
end

OutOfPlaneVirtualSite(p1::Integer, p2::Integer, p3::Integer, w12::Real, w13::Real, w_cross::Real) =
    OutOfPlaneVirtualSite(0, p1, p2, p3, w12, w13, w_cross)
OutOfPlaneVirtualSite(parents::NTuple{3,Integer}, w12::Real, w13::Real, w_cross::Real) =
    OutOfPlaneVirtualSite(0, parents[1], parents[2], parents[3], w12, w13, w_cross)

@inline function _site_index(s::OutOfPlaneVirtualSite, i::Int, n_real::Int)
    return s.site > 0 ? s.site : (n_real + i)
end

"""
    place_out_of_plane_sites!(q, sites, box=NoBox(); n_real=size(q, 2)-length(sites)) -> q

Place out-of-plane virtual site positions in place into columns of `q`.
"""
function place_out_of_plane_sites!(q::AbstractMatrix{Float64},
                                   sites::AbstractVector{OutOfPlaneVirtualSite},
                                   box::AbstractBox = NoBox();
                                   n_real::Int = size(q, 2) - length(sites))
    size(q, 1) == 3 || throw(Types.InvalidState("q must be 3 x N"))
    N = size(q, 2)
    for (idx, s) in enumerate(sites)
        v = _site_index(s, idx, n_real)
        (1 <= v <= N && s.p1 < v && s.p2 < v && s.p3 < v) ||
            throw(ArgumentError("virtual site $v must satisfy parents < site <= $N"))
        a = unwrap_displacement(box, q, s.p2, s.p1)
        b = unwrap_displacement(box, q, s.p3, s.p1)
        cross = _cross3(a, b)
        @inbounds begin
            q[1, v] = q[1, s.p1] + s.w12 * a.x + s.w13 * b.x + s.w_cross * cross.x
            q[2, v] = q[2, s.p1] + s.w12 * a.y + s.w13 * b.y + s.w_cross * cross.y
            q[3, v] = q[3, s.p1] + s.w12 * a.z + s.w13 * b.z + s.w_cross * cross.z
        end
    end
    return q
end

function place_out_of_plane_sites(q_real::AbstractMatrix{<:Real},
                                  sites::AbstractVector{OutOfPlaneVirtualSite},
                                  box::AbstractBox = NoBox())
    size(q_real, 1) == 3 || throw(Types.InvalidState("q_real must be 3 x N"))
    n_real = size(q_real, 2)
    n_ext = n_real + length(sites)
    for (idx, s) in enumerate(sites)
        n_ext = max(n_ext, _site_index(s, idx, n_real))
    end
    q_ext = zeros(Float64, 3, n_ext)
    q_ext[:, 1:n_real] .= Float64.(q_real)
    place_out_of_plane_sites!(q_ext, sites, box; n_real = n_real)
    return q_ext
end

"""
    redistribute_out_of_plane_forces!(F, q, sites, box=NoBox(); G=nothing, n_real=size(q, 2)-length(sites))

Redistribute forces on virtual sites back onto real parent atoms via the exact
reverse-mode chain rule (in reverse site order), zeroing virtual site force
columns. When `G` is provided for a periodic box, also applies the exact
non-affine cross-product triclinic cell-derivative correction.
"""
function redistribute_out_of_plane_forces!(F::AbstractMatrix{Float64},
                                           q::AbstractMatrix{Float64},
                                           sites::AbstractVector{OutOfPlaneVirtualSite},
                                           box::AbstractBox = NoBox();
                                           G::Union{Nothing,AbstractMatrix{Float64}} = nothing,
                                           n_real::Int = size(q, 2) - length(sites))
    size(F) == size(q) || throw(Types.InvalidState("F and q must have identical shape"))
    hinvT = (G !== nothing && !(box isa NoBox)) ? _box_inv_transpose(box) : nothing
    for idx in reverse(eachindex(sites))
        s = sites[idx]
        v = _site_index(s, idx, n_real)
        f = @inbounds SVector3(F[1, v], F[2, v], F[3, v])
        @inbounds (F[1, v] = 0.0; F[2, v] = 0.0; F[3, v] = 0.0)
        a = unwrap_displacement(box, q, s.p2, s.p1)
        b = unwrap_displacement(box, q, s.p3, s.p1)
        fa = _cross3(b, f)
        fb = _cross3(f, a)
        @inbounds for m in 1:3
            fm = m == 1 ? f.x : (m == 2 ? f.y : f.z)
            fam = m == 1 ? fa.x : (m == 2 ? fa.y : fa.z)
            fbm = m == 1 ? fb.x : (m == 2 ? fb.y : fb.z)
            fp2 = s.w12 * fm + s.w_cross * fam
            fp3 = s.w13 * fm + s.w_cross * fbm
            fp1 = fm - fp2 - fp3
            F[m, s.p1] += fp1
            F[m, s.p2] += fp2
            F[m, s.p3] += fp3
        end
        if hinvT !== nothing && s.w_cross != 0.0
            cross = _cross3(a, b)
            corr = Float64[
                f.x*cross.x - fa.x*a.x - fb.x*b.x   f.x*cross.y - fa.x*a.y - fb.x*b.y   f.x*cross.z - fa.x*a.z - fb.x*b.z;
                f.y*cross.x - fa.y*a.x - fb.y*b.x   f.y*cross.y - fa.y*a.y - fb.y*b.y   f.y*cross.z - fa.y*a.z - fb.y*b.z;
                f.z*cross.x - fa.z*a.x - fb.z*b.x   f.z*cross.y - fa.z*a.y - fb.z*b.y   f.z*cross.z - fa.z*a.z - fb.z*b.z
            ]
            G .+= s.w_cross .* (corr * hinvT)
        end
    end
    return F
end

"""
    VirtualSiteFactor(factor, sites)

Wraps an `AbstractFactor` (or graph) evaluated on extended coordinates
`[q_real, q_sites]`, automatically placing out-of-plane sites and applying
exact chain-rule force, triclinic box-derivative, and parameter-gradient
redistribution onto the real atoms and site weights.
"""
struct VirtualSiteFactor{F} <: Factors.AbstractFactor
    factor::F
    sites::Vector{OutOfPlaneVirtualSite}
end

VirtualSiteFactor(factor, sites::AbstractVector{OutOfPlaneVirtualSite}) =
    VirtualSiteFactor{typeof(factor)}(factor, collect(OutOfPlaneVirtualSite, sites))
VirtualSiteFactor(factor, sites::Tuple) =
    VirtualSiteFactor(factor, OutOfPlaneVirtualSite[s for s in sites])

Factors.factor_support_size(f::VirtualSiteFactor) =
    isempty(f.sites) ? 0 : maximum(s -> max(s.p1, s.p2, s.p3), f.sites)
Factors.read_support(f::VirtualSiteFactor) =
    sort!(unique!(vcat([s.p1 for s in f.sites], [s.p2 for s in f.sites], [s.p3 for s in f.sites])))
Factors.is_local(::VirtualSiteFactor) = false
Factors.force_consistent(::VirtualSiteFactor) = true

@inline function _eval_inner_factor!(F_ext::Matrix{Float64}, fac, q_ext::Matrix{Float64}, ctx_ext::Factors.Context)
    return Factors.evaluate!(F_ext, fac, q_ext, ctx_ext)
end

function Factors.evaluate!(F::AbstractMatrix{Float64}, vsf::VirtualSiteFactor,
                           q::AbstractMatrix{Float64}, ctx::Factors.Context)
    n_real = size(q, 2)
    q_ext = place_out_of_plane_sites(q, vsf.sites, ctx.box)
    n_ext = size(q_ext, 2)
    F_ext = zeros(Float64, 3, n_ext)
    ctx_ext = Factors.Context(ctx.box, ctx.units, n_ext)
    u = _eval_inner_factor!(F_ext, vsf.factor, q_ext, ctx_ext)
    isfinite(u) || return Inf
    redistribute_out_of_plane_forces!(F_ext, q_ext, vsf.sites, ctx.box; n_real = n_real)
    @inbounds for j in 1:n_real, a in 1:3
        F[a, j] += F_ext[a, j]
    end
    return u
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, vsf::VirtualSiteFactor,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    !(ctx.box isa NoBox) ||
        throw(Types.UnsupportedGeometry("no periodic box: box derivative requires lattice vectors"))
    n_real = size(q, 2)
    q_ext = place_out_of_plane_sites(q, vsf.sites, ctx.box)
    n_ext = size(q_ext, 2)
    F_ext = zeros(Float64, 3, n_ext)
    ctx_ext = Factors.Context(ctx.box, ctx.units, n_ext)
    u = _eval_inner_factor!(F_ext, vsf.factor, q_ext, ctx_ext)
    if !isfinite(u)
        G .= Inf
        return G
    end
    accumulate_box_derivative!(G, vsf.factor, q_ext, ctx_ext)
    redistribute_out_of_plane_forces!(F_ext, q_ext, vsf.sites, ctx.box; G = G, n_real = n_real)
    return G
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, vsf::VirtualSiteFactor,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    n_real = size(q, 2)
    q_ext = place_out_of_plane_sites(q, vsf.sites, ctx.box)
    n_ext = size(q_ext, 2)
    F_ext = zeros(Float64, 3, n_ext)
    ctx_ext = Factors.Context(ctx.box, ctx.units, n_ext)
    u = _eval_inner_factor!(F_ext, vsf.factor, q_ext, ctx_ext)
    isfinite(u) || return Inf

    inner_g = Dict{String,Any}()
    evaluate_parameter_gradients!(inner_g, vsf.factor, q_ext, ctx_ext)
    for (k, v) in inner_g
        g["factor." * k] = v
    end

    # Reverse-order redistribution gives exact f = F_ext[:, v] even for chained sites
    for idx in reverse(eachindex(vsf.sites))
        s = vsf.sites[idx]
        v = _site_index(s, idx, n_real)
        f = @inbounds SVector3(F_ext[1, v], F_ext[2, v], F_ext[3, v])
        @inbounds (F_ext[1, v] = 0.0; F_ext[2, v] = 0.0; F_ext[3, v] = 0.0)
        a = unwrap_displacement(ctx.box, q_ext, s.p2, s.p1)
        b = unwrap_displacement(ctx.box, q_ext, s.p3, s.p1)
        cross = _cross3(a, b)
        g["sites.$idx.w12"] = -_dot3(f, a)
        g["sites.$idx.w13"] = -_dot3(f, b)
        g["sites.$idx.w_cross"] = -_dot3(f, cross)
        fa = _cross3(b, f)
        fb = _cross3(f, a)
        @inbounds for m in 1:3
            fm = m == 1 ? f.x : (m == 2 ? f.y : f.z)
            fam = m == 1 ? fa.x : (m == 2 ? fa.y : fa.z)
            fbm = m == 1 ? fb.x : (m == 2 ? fb.y : fb.z)
            fp2 = s.w12 * fm + s.w_cross * fam
            fp3 = s.w13 * fm + s.w_cross * fbm
            fp1 = fm - fp2 - fp3
            F_ext[m, s.p1] += fp1
            F_ext[m, s.p2] += fp2
            F_ext[m, s.p3] += fp3
        end
    end
    return u
end

end # module AdvancedChemistryFactors
