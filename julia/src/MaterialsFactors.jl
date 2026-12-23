"""
`MaterialsFactors` — Metallic EAM/Sutton-Chen many-body potentials, finite Ohno-screened
charge equilibration (QEq) with direct & matrix-free PCG solvers and envelope-theorem
derivatives, and pure-Julia crystal I/O and slab/interface builders.

Conventions match `FoundationCore`:
* `q, F` are `3 × N` `Matrix{Float64}`, `F = -∂U/∂q`.
* `h` columns are lattice vectors, `G = ∂U/∂h|_s`, virial `Ξ = -h * G'`.
* Units: `kJ/mol`, `nm`, `ps`, `Da`, `e`.
"""
module MaterialsFactors

using LinearAlgebra

const _PARENT = parentmodule(@__MODULE__)
if isdefined(_PARENT, :Types) && isdefined(_PARENT, :Factors) && isdefined(_PARENT, :Neighbors)
    using ..Types
    using ..Factors
    using ..Neighbors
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
    using FoundationCore.Neighbors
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

export COULOMB_KJ_NM_MOL_E2,
       SuttonChenFactor, TabulatedEAMFactor, ChargeEquilibrationFactor,
       solve_qeq, solve_qeq_direct, solve_qeq_cg, qeq_chemical_potential,
       accumulate_box_derivative!, evaluate_parameter_gradients!,
       Crystal, fractional_coordinates, crystal_box,
       read_poscar, write_poscar, read_cif,
       make_supercell, miller_slab, assemble_interface

const COULOMB_KJ_NM_MOL_E2 = 138.93545764438198

# ---------------------------------------------------------------------------
# Common geometry, taper, and TilePairCache streaming helpers
# ---------------------------------------------------------------------------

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

@inline function _min_box_width(box::Types.OrthorhombicBox)
    return minimum(box.L)
end
@inline function _min_box_width(box::Types.TriclinicBox)
    return minimum(box.widths)
end
@inline _min_box_width(::Types.NoBox) = Inf

@inline function _quintic_taper(r::Float64, sw::Union{Nothing,Float64}, rc::Union{Nothing,Float64})
    if rc === nothing
        return (1.0, 0.0, 0.0, true)
    end
    r >= rc && return (0.0, 0.0, 1.0, false)
    if sw === nothing || r <= sw
        return (1.0, 0.0, 0.0, true)
    end
    width = rc - sw
    t = (r - sw) / width
    om = 1.0 - t
    taper = om * om * om * (1.0 + 3.0 * t + 6.0 * t * t)
    slope = -30.0 * (t * om) * (t * om) / width
    return (taper, slope, t, true)
end

@inline function _can_use_tile_cache(box::Types.AbstractBox, N::Int, rc::Union{Nothing,Float64})
    rc === nothing && return false
    N <= 64 && return false
    box isa Types.NoBox && return false
    min_w = _min_box_width(box)
    return isfinite(rc) && 2.0 * rc < min_w
end

function _get_tile_cache!(ref::Base.RefValue{Union{Nothing,Neighbors.TilePairCache}},
                          q::AbstractMatrix{Float64}, box::Types.AbstractBox, rc::Float64)
    N = size(q, 2)
    min_w = _min_box_width(box)
    slack = 0.5 * min_w - rc
    skin = min(0.05, 0.25 * slack)
    tc = ref[]
    if tc === nothing || tc.n_atoms != N || tc.rcut != rc ||
       2.0 * (tc.rcut + tc.skin) >= min_w ||
       typeof(tc.build_box) !== typeof(box)
        tc = Neighbors.TilePairCache(q, box, rc, skin)
        ref[] = tc
    else
        Neighbors.refresh_tile_cache!(tc, q, box)
    end
    return tc
end

@inline function _for_each_pair(fn, q::AbstractMatrix{Float64}, box::Types.AbstractBox,
                                rc::Union{Nothing,Float64},
                                cache_ref::Union{Nothing,Base.RefValue{Union{Nothing,Neighbors.TilePairCache}}})
    N = size(q, 2)
    if cache_ref !== nothing && _can_use_tile_cache(box, N, rc)
        tc = _get_tile_cache!(cache_ref, q, box, rc::Float64)
        ord = tc.order
        starts = tc.tile_starts
        ends = tc.tile_ends
        tpi = tc.tile_pairs_i
        tpj = tc.tile_pairs_j
        @inbounds for p in eachindex(tpi)
            ti = Int(tpi[p])
            tj = Int(tpj[p])
            si = Int(starts[ti]); ei = Int(ends[ti])
            if ti == tj
                for a in si:(ei - 1)
                    ia = Int(ord[a])
                    for b in (a + 1):ei
                        ib = Int(ord[b])
                        i, j = ia < ib ? (ia, ib) : (ib, ia)
                        fn(i, j)
                    end
                end
            else
                sj = Int(starts[tj]); ej = Int(ends[tj])
                for a in si:ei
                    ia = Int(ord[a])
                    for b in sj:ej
                        ib = Int(ord[b])
                        i, j = ia < ib ? (ia, ib) : (ib, ia)
                        fn(i, j)
                    end
                end
            end
        end
    else
        @inbounds for i in 1:(N - 1)
            for j in (i + 1):N
                fn(i, j)
            end
        end
    end
    return nothing
end

@inline function _resolve_param(val::Union{Float64,Vector{Float64}}, i::Int)
    return val isa Float64 ? val : @inbounds val[i]
end

function _normalize_param(x, name::String, N_ref::Base.RefValue{Union{Nothing,Int}}; allow_nonpos::Bool=false)
    if x isa Real
        v = Float64(x)
        isfinite(v) || throw(ArgumentError("$name must be finite"))
        (!allow_nonpos && v <= 0.0) && throw(ArgumentError("$name must be positive"))
        return v
    elseif x isa AbstractVector{<:Real}
        v = Float64.(collect(x))
        !isempty(v) || throw(ArgumentError("$name must be non-empty"))
        all(isfinite, v) || throw(ArgumentError("$name must be finite"))
        (!allow_nonpos && any(<=(0.0), v)) && throw(ArgumentError("$name must be positive"))
        if N_ref[] === nothing
            N_ref[] = length(v)
        elseif N_ref[] != length(v)
            throw(ArgumentError("$name length $(length(v)) does not match $(N_ref[])"))
        end
        return v
    else
        throw(ArgumentError("$name must be a scalar or vector of reals"))
    end
end

function _check_cutoff_args(switch_nm, cutoff_nm)
    rc = cutoff_nm === nothing ? nothing : Float64(cutoff_nm)
    sw = switch_nm === nothing ? nothing : Float64(switch_nm)
    if rc !== nothing
        (isfinite(rc) && rc > 0.0) || throw(ArgumentError("cutoff_nm must be finite and positive"))
    end
    if sw !== nothing
        rc !== nothing || throw(ArgumentError("switch_nm requires cutoff_nm"))
        (isfinite(sw) && 0.0 <= sw < rc) ||
            throw(ArgumentError("require 0 <= switch_nm < cutoff_nm"))
    end
    return sw, rc
end

# ---------------------------------------------------------------------------
# 1. SuttonChenFactor
# ---------------------------------------------------------------------------

"""
    SuttonChenFactor(epsilon_kj_mol, a_nm, c, n, m;
                     switch_nm=nothing, cutoff_nm=nothing, n_atoms=nothing)

Sutton-Chen square-root embedded-atom potential:
`U = sum_{i<j} sqrt(eps_i*eps_j) * (a_ij/r)^n_ij * S(r) - sum_i eps_i * c_i * sqrt(sum_{j!=i} (a_ij/r)^m_ij * S(r)^2)`
with arithmetic mixing for `a`, `n`, `m`, geometric mixing for `epsilon`, and optional
quintic C2 taper `S(r)` over `[switch_nm, cutoff_nm]`.
"""
struct SuttonChenFactor <: Factors.AbstractFactor
    epsilon_kj_mol::Union{Float64,Vector{Float64}}
    a_nm::Union{Float64,Vector{Float64}}
    c::Union{Float64,Vector{Float64}}
    n::Union{Float64,Vector{Float64}}
    m::Union{Float64,Vector{Float64}}
    switch_nm::Union{Nothing,Float64}
    cutoff_nm::Union{Nothing,Float64}
    n_atoms::Union{Nothing,Int}
    tile_cache::Base.RefValue{Union{Nothing,Neighbors.TilePairCache}}

    function SuttonChenFactor(epsilon_kj_mol, a_nm, c, n, m;
                              switch_nm=nothing, cutoff_nm=nothing, n_atoms=nothing)
        N_ref = Base.RefValue{Union{Nothing,Int}}(n_atoms === nothing ? nothing : Int(n_atoms))
        if N_ref[] !== nothing && N_ref[] < 1
            throw(ArgumentError("n_atoms must be >= 1"))
        end
        eps_p = _normalize_param(epsilon_kj_mol, "epsilon_kj_mol", N_ref)
        a_p   = _normalize_param(a_nm, "a_nm", N_ref)
        c_p   = _normalize_param(c, "c", N_ref)
        n_p   = _normalize_param(n, "n", N_ref)
        m_p   = _normalize_param(m, "m", N_ref)
        if n_p isa Float64 && m_p isa Float64
            n_p > m_p || throw(ArgumentError("Sutton-Chen requires n > m > 0"))
        else
            k_len = N_ref[]::Int
            for i in 1:k_len
                _resolve_param(n_p, i) > _resolve_param(m_p, i) ||
                    throw(ArgumentError("Sutton-Chen requires n > m > 0"))
            end
        end
        sw, rc = _check_cutoff_args(switch_nm, cutoff_nm)
        return new(eps_p, a_p, c_p, n_p, m_p, sw, rc, N_ref[],
                   Base.RefValue{Union{Nothing,Neighbors.TilePairCache}}(nothing))
    end
end

Factors.factor_support_size(f::SuttonChenFactor) = f.n_atoms === nothing ? 0 : f.n_atoms
Factors.read_support(f::SuttonChenFactor) = f.n_atoms === nothing ? () : Tuple(1:f.n_atoms)
Factors.is_local(::SuttonChenFactor) = false
Factors.force_consistent(f::SuttonChenFactor) = !(f.cutoff_nm !== nothing && f.switch_nm === nothing)

function _check_factor_dims(f::SuttonChenFactor, q::AbstractMatrix{Float64}, ctx::Factors.Context)
    size(q, 1) == 3 || throw(ArgumentError("q must be 3×N, got $(size(q))"))
    N = size(q, 2)
    N == ctx.N || throw(ArgumentError("q atom count $N != ctx.N=$(ctx.N)"))
    if f.n_atoms !== nothing && N != f.n_atoms
        throw(ArgumentError("q atom count $N != factor n_atoms=$(f.n_atoms)"))
    end
    all(isfinite, q) || throw(ArgumentError("coordinates must be finite"))
    return N
end

function _sutton_chen_core!(F::Union{Nothing,AbstractMatrix{Float64}},
                            G::Union{Nothing,AbstractMatrix{Float64}},
                            grads::Union{Nothing,AbstractDict{Symbol}},
                            f::SuttonChenFactor,
                            q::AbstractMatrix{Float64},
                            box::Types.AbstractBox)
    N = size(q, 2)
    rho = zeros(Float64, N)
    singular = Ref(false)

    # Pass 1: accumulate local electron density rho_i
    _for_each_pair(q, box, f.cutoff_nm, f.tile_cache) do i, j
        singular[] && return
        d = Types.unwrap_displacement(box, q, i, j)
        r2 = Types.norm2(d)
        if r2 < 1e-24
            singular[] = true
            return
        end
        r = sqrt(r2)
        taper, _, _, keep = _quintic_taper(r, f.switch_nm, f.cutoff_nm)
        keep || return
        a_ij = 0.5 * (_resolve_param(f.a_nm, i) + _resolve_param(f.a_nm, j))
        m_ij = 0.5 * (_resolve_param(f.m, i) + _resolve_param(f.m, j))
        dens = (a_ij / r)^m_ij * (taper * taper)
        @inbounds begin
            rho[i] += dens
            rho[j] += dens
        end
    end
    singular[] && return Inf

    root = Vector{Float64}(undef, N)
    adj  = Vector{Float64}(undef, N)
    energy = 0.0
    @inbounds for i in 1:N
        ri = sqrt(rho[i])
        root[i] = ri
        ei = _resolve_param(f.epsilon_kj_mol, i)
        ci = _resolve_param(f.c, i)
        energy -= ei * ci * ri
        adj[i] = ri > 0.0 ? (-ei * ci / (2.0 * ri)) : 0.0
    end

    g_eps = grads === nothing ? nothing : zeros(Float64, N)
    g_a   = grads === nothing ? nothing : zeros(Float64, N)
    g_c   = grads === nothing ? nothing : zeros(Float64, N)
    g_n   = grads === nothing ? nothing : zeros(Float64, N)
    g_m   = grads === nothing ? nothing : zeros(Float64, N)
    g_sw  = 0.0
    g_rc  = 0.0

    if grads !== nothing
        @inbounds for i in 1:N
            ei = _resolve_param(f.epsilon_kj_mol, i)
            ci = _resolve_param(f.c, i)
            g_eps[i] = -ci * root[i]
            g_c[i]   = -ei * root[i]
        end
    end

    # Pass 2: pair repulsion + embedding forces/stress/parameter gradients
    pair_energy = Ref(0.0)
    _for_each_pair(q, box, f.cutoff_nm, f.tile_cache) do i, j
        d = Types.unwrap_displacement(box, q, i, j)
        r2 = Types.norm2(d)
        r = sqrt(r2)
        taper, slope, t, keep = _quintic_taper(r, f.switch_nm, f.cutoff_nm)
        keep || return

        ei = _resolve_param(f.epsilon_kj_mol, i)
        ej = _resolve_param(f.epsilon_kj_mol, j)
        a_ij = 0.5 * (_resolve_param(f.a_nm, i) + _resolve_param(f.a_nm, j))
        m_ij = 0.5 * (_resolve_param(f.m, i) + _resolve_param(f.m, j))
        n_ij = 0.5 * (_resolve_param(f.n, i) + _resolve_param(f.n, j))
        x = a_ij / r
        pair = sqrt(ei * ej) * x^n_ij
        embedding = (@inbounds(adj[i]) + @inbounds(adj[j])) * x^m_ij
        u = pair * taper
        pair_energy[] += u
        drho = embedding * (taper * taper)
        dx_log = n_ij * u + m_ij * drho
        dtaper = (pair + 2.0 * embedding * taper) * slope
        radial = -dx_log / r + dtaper
        radial_over_r = radial / r

        if F !== nothing
            fx = radial_over_r * d.x
            fy = radial_over_r * d.y
            fz = radial_over_r * d.z
            @inbounds begin
                F[1, i] -= fx; F[2, i] -= fy; F[3, i] -= fz
                F[1, j] += fx; F[2, j] += fy; F[3, j] += fz
            end
        end
        if G !== nothing
            w = _frac_disp(box, d.x, d.y, d.z)
            _outer_add!(G, radial_over_r, d.x, d.y, d.z, w)
        end
        if grads !== nothing
            half_log = 0.5 * log(x)
            da = 0.5 * dx_log / a_ij
            dn = half_log * u
            dm = half_log * drho
            @inbounds begin
                g_eps[i] += 0.5 * u / ei
                g_eps[j] += 0.5 * u / ej
                g_a[i] += da; g_a[j] += da
                g_n[i] += dn; g_n[j] += dn
                g_m[i] += dm; g_m[j] += dm
            end
            if f.switch_nm !== nothing
                g_sw -= (1.0 - t) * dtaper
                g_rc -= t * dtaper
            end
        end
    end

    energy += pair_energy[]

    if grads !== nothing
        grads[:epsilon_kj_mol] = f.epsilon_kj_mol isa Float64 ? sum(g_eps) : g_eps
        grads[:a_nm]           = f.a_nm isa Float64 ? sum(g_a) : g_a
        grads[:c]              = f.c isa Float64 ? sum(g_c) : g_c
        grads[:n]              = f.n isa Float64 ? sum(g_n) : g_n
        grads[:m]              = f.m isa Float64 ? sum(g_m) : g_m
        if f.cutoff_nm !== nothing
            grads[:cutoff_nm] = g_rc
        end
        if f.switch_nm !== nothing
            grads[:switch_nm] = g_sw
        end
    end
    return energy
end

function Factors.evaluate!(F::AbstractMatrix{Float64}, f::SuttonChenFactor,
                           q::AbstractMatrix{Float64}, ctx::Factors.Context)
    _check_factor_dims(f, q, ctx)
    size(F) == size(q) || throw(ArgumentError("F must be 3×$(size(q,2))"))
    Base.mightalias(F, q) && throw(ArgumentError("force accumulator must not alias q"))
    return _sutton_chen_core!(F, nothing, nothing, f, q, ctx.box)
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::SuttonChenFactor,
                                    q::AbstractMatrix{Float64}, ctx::Factors.Context)
    ctx.box isa Types.NoBox && throw(Types.UnsupportedGeometry("box derivative requires a periodic box"))
    Factors.force_consistent(f) ||
        throw(ArgumentError("SuttonChenFactor with hard cutoff (switch_nm === nothing) is not force-consistent"))
    size(G) == (3, 3) || throw(ArgumentError("G must be 3×3"))
    _check_factor_dims(f, q, ctx)
    _sutton_chen_core!(nothing, G, nothing, f, q, ctx.box)
    return G
end

function evaluate_parameter_gradients!(F::AbstractMatrix{Float64},
                                       gradients::AbstractDict{Symbol},
                                       f::SuttonChenFactor,
                                       q::AbstractMatrix{Float64},
                                       ctx::Factors.Context)
    _check_factor_dims(f, q, ctx)
    size(F) == size(q) || throw(ArgumentError("F must be 3×$(size(q,2))"))
    Base.mightalias(F, q) && throw(ArgumentError("force accumulator must not alias q"))
    fill!(F, 0.0)
    empty!(gradients)
    return _sutton_chen_core!(F, nothing, gradients, f, q, ctx.box)
end

function evaluate_parameter_gradients!(f::SuttonChenFactor,
                                       q::AbstractMatrix{Float64},
                                       ctx::Factors.Context)
    _check_factor_dims(f, q, ctx)
    F = zeros(Float64, 3, size(q, 2))
    G = ctx.box isa Types.NoBox ? nothing : zeros(Float64, 3, 3)
    grads = Dict{Symbol,Any}()
    U = _sutton_chen_core!(F, G, grads, f, q, ctx.box)
    return (energy = U, forces = F, box_derivative = G, gradients = grads)
end

# ---------------------------------------------------------------------------
# 2. TabulatedEAMFactor
# ---------------------------------------------------------------------------

"""
    TabulatedEAMFactor(species, pair_kj_mol, density, embedding_kj_mol, dr_nm, drho)

Multi-species tabulated EAM potential on uniform radial and density grids:
`U = sum_{i<j} phi_{s_i,s_j}(r) * S(r) + sum_i F_{s_i}(sum_{j!=i} f_{s_j}(r) * S(r))`
using cubic Hermite interpolation (centered interior tangents, 1-sided endpoint secants)
and a quintic C2 taper `S(r)` over `[(N_r - 2) * dr_nm, (N_r - 1) * dr_nm]`.
`species` is a 1-based `Vector{Int}` in `1:K`.
"""
struct TabulatedEAMFactor <: Factors.AbstractFactor
    species::Vector{Int}
    pair_kj_mol::Array{Float64,3}
    density::Matrix{Float64}
    embedding_kj_mol::Matrix{Float64}
    dr_nm::Float64
    drho::Float64
    n_types::Int
    n_r::Int
    n_rho::Int
    switch_nm::Float64
    cutoff_nm::Float64
    tile_cache::Base.RefValue{Union{Nothing,Neighbors.TilePairCache}}

    function TabulatedEAMFactor(species::AbstractVector{<:Integer},
                                pair_kj_mol::AbstractArray{<:Real,3},
                                density::AbstractMatrix{<:Real},
                                embedding_kj_mol::AbstractMatrix{<:Real},
                                dr_nm::Real, drho::Real)
        dr = Float64(dr_nm)
        drh = Float64(drho)
        (isfinite(dr) && dr > 0.0 && isfinite(drh) && drh > 0.0) ||
            throw(ArgumentError("grid spacings dr_nm and drho must be finite and positive"))
        K, nr = size(density)
        K >= 1 || throw(ArgumentError("density must have at least 1 species"))
        nr >= 2 || throw(ArgumentError("radial grid requires at least 2 knots"))
        size(pair_kj_mol) == (K, K, nr) ||
            throw(ArgumentError("pair_kj_mol must have shape ($K, $K, $nr)"))
        Ke, nd = size(embedding_kj_mol)
        Ke == K && nd >= 2 ||
            throw(ArgumentError("embedding_kj_mol must have shape ($K, >=2)"))
        dens = Float64.(Matrix(density))
        emb  = Float64.(Matrix(embedding_kj_mol))
        pair = Float64.(Array(pair_kj_mol))
        (all(isfinite, dens) && all(isfinite, emb) && all(isfinite, pair)) ||
            throw(ArgumentError("tabulated EAM grids must be finite"))
        for a in 1:K, b in (a + 1):K, k in 1:nr
            pair[a, b, k] == pair[b, a, k] ||
                throw(ArgumentError("pair_kj_mol must be symmetric in species indices"))
        end
        sp = Int.(collect(species))
        !isempty(sp) || throw(ArgumentError("species must be non-empty"))
        all(s -> 1 <= s <= K, sp) ||
            throw(ArgumentError("species IDs must be 1-based integers in 1:$K"))
        sw = (nr - 2) * dr
        rc = (nr - 1) * dr
        return new(sp, pair, dens, emb, dr, drh, K, nr, nd, sw, rc,
                   Base.RefValue{Union{Nothing,Neighbors.TilePairCache}}(nothing))
    end
end

Factors.factor_support_size(f::TabulatedEAMFactor) = length(f.species)
Factors.read_support(f::TabulatedEAMFactor) = Tuple(1:length(f.species))
Factors.is_local(::TabulatedEAMFactor) = false
Factors.force_consistent(::TabulatedEAMFactor) = true

@inline function _hermite_stencil(x::Float64, n::Int)
    k0 = clamp(floor(Int, x), 0, n - 2)
    t = x - k0
    k = k0 + 1 # 1-based left knot in 1:(n-1)
    i0 = max(k - 1, 1)
    i1 = k
    i2 = k + 1
    i3 = min(k + 2, n)
    left  = (k == 1) ? 1.0 : 0.5
    right = (k + 1 == n) ? 1.0 : 0.5
    om = 1.0 - t
    t2 = t * t
    u = t2 * (3.0 - 2.0 * t)
    v = t * om * om * left
    w = t2 * (t - 1.0) * right
    du = 6.0 * t * om
    dv = om * (1.0 - 3.0 * t) * left
    dw = t * (3.0 * t - 2.0) * right
    vals   = (-v, 1.0 - u - w, u + v, w)
    derivs = (-dv, -du - dw, du + dv, dw)
    return (i0, i1, i2, i3), vals, derivs
end

@inline function _hermite_eval_row(table::AbstractMatrix{Float64}, row::Int,
                                   idx::NTuple{4,Int}, vals::NTuple{4,Float64}, derivs::NTuple{4,Float64})
    @inbounds begin
        s0 = table[row, idx[1]]
        s1 = table[row, idx[2]]
        s2 = table[row, idx[3]]
        s3 = table[row, idx[4]]
    end
    v = s0 * vals[1] + s1 * vals[2] + s2 * vals[3] + s3 * vals[4]
    d = s0 * derivs[1] + s1 * derivs[2] + s2 * derivs[3] + s3 * derivs[4]
    return v, d
end

@inline function _hermite_eval_pair(table::Array{Float64,3}, r1::Int, r2::Int,
                                    idx::NTuple{4,Int}, vals::NTuple{4,Float64}, derivs::NTuple{4,Float64})
    @inbounds begin
        s0 = table[r1, r2, idx[1]]
        s1 = table[r1, r2, idx[2]]
        s2 = table[r1, r2, idx[3]]
        s3 = table[r1, r2, idx[4]]
    end
    v = s0 * vals[1] + s1 * vals[2] + s2 * vals[3] + s3 * vals[4]
    d = s0 * derivs[1] + s1 * derivs[2] + s2 * derivs[3] + s3 * derivs[4]
    return v, d
end

@inline function _scatter_hermite_row!(grad::Matrix{Float64}, row::Int,
                                       idx::NTuple{4,Int}, vals::NTuple{4,Float64}, mult::Float64)
    @inbounds begin
        grad[row, idx[1]] += mult * vals[1]
        grad[row, idx[2]] += mult * vals[2]
        grad[row, idx[3]] += mult * vals[3]
        grad[row, idx[4]] += mult * vals[4]
    end
    return nothing
end

@inline function _scatter_hermite_pair!(grad::Array{Float64,3}, r1::Int, r2::Int,
                                        idx::NTuple{4,Int}, vals::NTuple{4,Float64}, mult::Float64)
    @inbounds begin
        grad[r1, r2, idx[1]] += mult * vals[1]
        grad[r1, r2, idx[2]] += mult * vals[2]
        grad[r1, r2, idx[3]] += mult * vals[3]
        grad[r1, r2, idx[4]] += mult * vals[4]
    end
    return nothing
end

function _check_eam_dims(f::TabulatedEAMFactor, q::AbstractMatrix{Float64}, ctx::Factors.Context)
    size(q, 1) == 3 || throw(ArgumentError("q must be 3×N, got $(size(q))"))
    N = size(q, 2)
    N == length(f.species) || throw(ArgumentError("q atom count $N != species length $(length(f.species))"))
    N == ctx.N || throw(ArgumentError("q atom count $N != ctx.N=$(ctx.N)"))
    all(isfinite, q) || throw(ArgumentError("coordinates must be finite"))
    return N
end

function _tabulated_eam_core!(F::Union{Nothing,AbstractMatrix{Float64}},
                              G::Union{Nothing,AbstractMatrix{Float64}},
                              grads::Union{Nothing,AbstractDict{Symbol}},
                              f::TabulatedEAMFactor,
                              q::AbstractMatrix{Float64},
                              box::Types.AbstractBox)
    N = length(f.species)
    sp = f.species
    rho = zeros(Float64, N)
    singular = Ref(false)

    # Pass 1: accumulate neighbor densities
    _for_each_pair(q, box, f.cutoff_nm, f.tile_cache) do i, j
        singular[] && return
        d = Types.unwrap_displacement(box, q, i, j)
        r2 = Types.norm2(d)
        if r2 < 1e-24
            singular[] = true
            return
        end
        r = sqrt(r2)
        taper, _, _, keep = _quintic_taper(r, f.switch_nm, f.cutoff_nm)
        keep || return
        idx, vals, derivs = _hermite_stencil(r / f.dr_nm, f.n_r)
        @inbounds begin
            si = sp[i]; sj = sp[j]
            fj, _ = _hermite_eval_row(f.density, sj, idx, vals, derivs)
            fi, _ = _hermite_eval_row(f.density, si, idx, vals, derivs)
            rho[i] += taper * fj
            rho[j] += taper * fi
        end
    end
    singular[] && return Inf

    rho_max = (f.n_rho - 1) * f.drho
    adj = Vector{Float64}(undef, N)
    energy = 0.0
    g_emb  = grads === nothing ? nothing : zeros(Float64, f.n_types, f.n_rho)
    g_dens = grads === nothing ? nothing : zeros(Float64, f.n_types, f.n_r)
    g_pair = grads === nothing ? nothing : zeros(Float64, f.n_types, f.n_types, f.n_r)
    g_drho = 0.0

    @inbounds for i in 1:N
        ri = rho[i]
        (isfinite(ri) && 0.0 <= ri <= rho_max) ||
            throw(ArgumentError("total density $ri outside embedding grid [0, $rho_max]"))
        idx_r, vals_r, derivs_r = _hermite_stencil(ri / f.drho, f.n_rho)
        si = sp[i]
        emb_i, demb_i = _hermite_eval_row(f.embedding_kj_mol, si, idx_r, vals_r, derivs_r)
        energy += emb_i
        ai = demb_i / f.drho
        adj[i] = ai
        if grads !== nothing
            _scatter_hermite_row!(g_emb, si, idx_r, vals_r, 1.0)
            g_drho -= ai * ri / f.drho
        end
    end

    pair_energy = Ref(0.0)
    g_dr_acc = Ref(0.0)
    g_sw_acc = Ref(0.0)
    g_rc_acc = Ref(0.0)

    # Pass 2: pair energies, forces, stress, and table/spacing gradients
    _for_each_pair(q, box, f.cutoff_nm, f.tile_cache) do i, j
        d = Types.unwrap_displacement(box, q, i, j)
        r2 = Types.norm2(d)
        r = sqrt(r2)
        taper, slope, t, keep = _quintic_taper(r, f.switch_nm, f.cutoff_nm)
        keep || return

        idx, vals, derivs = _hermite_stencil(r / f.dr_nm, f.n_r)
        @inbounds begin
            si = sp[i]; sj = sp[j]
            ai = adj[i]; aj = adj[j]
        end
        phi_val, phi_deriv = _hermite_eval_pair(f.pair_kj_mol, si, sj, idx, vals, derivs)
        fj_val, fj_deriv   = _hermite_eval_row(f.density, sj, idx, vals, derivs)
        fi_val, fi_deriv   = _hermite_eval_row(f.density, si, idx, vals, derivs)

        pair_energy[] += taper * phi_val
        val = phi_val + ai * fj_val + aj * fi_val
        deriv = phi_deriv + ai * fj_deriv + aj * fi_deriv
        dtaper = val * slope
        radial = taper * (deriv / f.dr_nm) + dtaper
        radial_over_r = radial / r

        if F !== nothing
            fx = radial_over_r * d.x
            fy = radial_over_r * d.y
            fz = radial_over_r * d.z
            @inbounds begin
                F[1, i] -= fx; F[2, i] -= fy; F[3, i] -= fz
                F[1, j] += fx; F[2, j] += fy; F[3, j] += fz
            end
        end
        if G !== nothing
            w = _frac_disp(box, d.x, d.y, d.z)
            _outer_add!(G, radial_over_r, d.x, d.y, d.z, w)
        end
        if grads !== nothing
            if si == sj
                _scatter_hermite_pair!(g_pair, si, sj, idx, vals, taper)
            else
                _scatter_hermite_pair!(g_pair, si, sj, idx, vals, 0.5 * taper)
                _scatter_hermite_pair!(g_pair, sj, si, idx, vals, 0.5 * taper)
            end
            _scatter_hermite_row!(g_dens, sj, idx, vals, taper * ai)
            _scatter_hermite_row!(g_dens, si, idx, vals, taper * aj)
            g_dr_acc[] -= taper * deriv * r / (f.dr_nm * f.dr_nm)
            g_sw_acc[] -= (1.0 - t) * dtaper
            g_rc_acc[] -= t * dtaper
        end
    end

    energy += pair_energy[]

    if grads !== nothing
        grads[:pair_kj_mol]      = g_pair
        grads[:density]          = g_dens
        grads[:embedding_kj_mol] = g_emb
        grads[:drho]             = g_drho
        grads[:dr_nm]            = g_dr_acc[] + (f.n_r - 2) * g_sw_acc[] + (f.n_r - 1) * g_rc_acc[]
    end
    return energy
end

function Factors.evaluate!(F::AbstractMatrix{Float64}, f::TabulatedEAMFactor,
                           q::AbstractMatrix{Float64}, ctx::Factors.Context)
    _check_eam_dims(f, q, ctx)
    size(F) == size(q) || throw(ArgumentError("F must be 3×$(size(q,2))"))
    Base.mightalias(F, q) && throw(ArgumentError("force accumulator must not alias q"))
    return _tabulated_eam_core!(F, nothing, nothing, f, q, ctx.box)
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::TabulatedEAMFactor,
                                    q::AbstractMatrix{Float64}, ctx::Factors.Context)
    ctx.box isa Types.NoBox && throw(Types.UnsupportedGeometry("box derivative requires a periodic box"))
    size(G) == (3, 3) || throw(ArgumentError("G must be 3×3"))
    _check_eam_dims(f, q, ctx)
    _tabulated_eam_core!(nothing, G, nothing, f, q, ctx.box)
    return G
end

function evaluate_parameter_gradients!(F::AbstractMatrix{Float64},
                                       gradients::AbstractDict{Symbol},
                                       f::TabulatedEAMFactor,
                                       q::AbstractMatrix{Float64},
                                       ctx::Factors.Context)
    _check_eam_dims(f, q, ctx)
    size(F) == size(q) || throw(ArgumentError("F must be 3×$(size(q,2))"))
    Base.mightalias(F, q) && throw(ArgumentError("force accumulator must not alias q"))
    fill!(F, 0.0)
    empty!(gradients)
    return _tabulated_eam_core!(F, nothing, gradients, f, q, ctx.box)
end

function evaluate_parameter_gradients!(f::TabulatedEAMFactor,
                                       q::AbstractMatrix{Float64},
                                       ctx::Factors.Context)
    _check_eam_dims(f, q, ctx)
    F = zeros(Float64, 3, size(q, 2))
    G = ctx.box isa Types.NoBox ? nothing : zeros(Float64, 3, 3)
    grads = Dict{Symbol,Any}()
    U = _tabulated_eam_core!(F, G, grads, f, q, ctx.box)
    return (energy = U, forces = F, box_derivative = G, gradients = grads)
end

# ---------------------------------------------------------------------------
# 3. ChargeEquilibrationFactor (Direct & Matrix-Free PCG + Envelope Theorem)
# ---------------------------------------------------------------------------

"""
    ChargeEquilibrationFactor(electronegativity, hardness, shielding_nm;
                              total_charge_e=0.0,
                              coulomb_constant=COULOMB_KJ_NM_MOL_E2,
                              switch_nm=nothing, cutoff_nm=nothing,
                              solver=:auto, cg_tol=1e-12, cg_maxiter=0,
                              n_atoms=nothing)

Finite Ohno-screened Charge Equilibration (QEq) factor minimizing
`chi ⋅ q + 0.5 * q' * A * q` subject to `sum(q) = total_charge_e`, where
`A[i,i] = hardness[i]` and `A[i,j] = k * S(r_ij) / sqrt(r_ij^2 + (w_i + w_j)^2)`.

Supports exact dense neutral-subspace solve (`solve_qeq_direct`) and matrix-free
Jacobi-preconditioned Conjugate Gradient in the zero-sum subspace (`solve_qeq_cg`),
differentiating the optimum via the exact envelope theorem.
"""
struct ChargeEquilibrationFactor <: Factors.AbstractFactor
    electronegativity::Union{Float64,Vector{Float64}}
    hardness::Union{Float64,Vector{Float64}}
    shielding_nm::Union{Float64,Vector{Float64}}
    total_charge_e::Float64
    coulomb_constant::Float64
    switch_nm::Union{Nothing,Float64}
    cutoff_nm::Union{Nothing,Float64}
    solver::Symbol
    cg_tol::Float64
    cg_maxiter::Int
    n_atoms::Union{Nothing,Int}
    tile_cache::Base.RefValue{Union{Nothing,Neighbors.TilePairCache}}

    function ChargeEquilibrationFactor(electronegativity, hardness, shielding_nm;
                                       total_charge_e::Real = 0.0,
                                       coulomb_constant::Real = COULOMB_KJ_NM_MOL_E2,
                                       switch_nm = nothing,
                                       cutoff_nm = nothing,
                                       solver::Symbol = :auto,
                                       cg_tol::Real = 1e-12,
                                       cg_maxiter::Integer = 0,
                                       n_atoms = nothing)
        N_ref = Base.RefValue{Union{Nothing,Int}}(n_atoms === nothing ? nothing : Int(n_atoms))
        if N_ref[] !== nothing && N_ref[] < 1
            throw(ArgumentError("n_atoms must be >= 1"))
        end
        chi_p  = _normalize_param(electronegativity, "electronegativity", N_ref; allow_nonpos=true)
        hard_p = _normalize_param(hardness, "hardness", N_ref)
        w_p    = _normalize_param(shielding_nm, "shielding_nm", N_ref)
        Q_tot  = Float64(total_charge_e)
        k_coul = Float64(coulomb_constant)
        isfinite(Q_tot) || throw(ArgumentError("total_charge_e must be finite"))
        (isfinite(k_coul) && k_coul > 0.0) || throw(ArgumentError("coulomb_constant must be positive"))
        sw, rc = _check_cutoff_args(switch_nm, cutoff_nm)
        solver in (:auto, :direct, :cg) ||
            throw(ArgumentError("solver must be :auto, :direct, or :cg, got :$solver"))
        tol = Float64(cg_tol)
        (isfinite(tol) && tol > 0.0) || throw(ArgumentError("cg_tol must be positive"))
        maxit = Int(cg_maxiter)
        maxit >= 0 || throw(ArgumentError("cg_maxiter must be non-negative"))
        return new(chi_p, hard_p, w_p, Q_tot, k_coul, sw, rc, solver, tol, maxit, N_ref[],
                   Base.RefValue{Union{Nothing,Neighbors.TilePairCache}}(nothing))
    end
end

Factors.factor_support_size(f::ChargeEquilibrationFactor) = f.n_atoms === nothing ? 0 : f.n_atoms
Factors.read_support(f::ChargeEquilibrationFactor) = f.n_atoms === nothing ? () : Tuple(1:f.n_atoms)
Factors.is_local(::ChargeEquilibrationFactor) = false
Factors.force_consistent(f::ChargeEquilibrationFactor) = !(f.cutoff_nm !== nothing && f.switch_nm === nothing)

function _check_qeq_dims(f::ChargeEquilibrationFactor, q_pos::AbstractMatrix{Float64}, N_ctx::Union{Nothing,Int}=nothing)
    size(q_pos, 1) == 3 || throw(ArgumentError("q must be 3×N, got $(size(q_pos))"))
    N = size(q_pos, 2)
    N >= 1 || throw(ArgumentError("need at least 1 atom"))
    if N_ctx !== nothing && N != N_ctx
        throw(ArgumentError("q atom count $N != ctx.N=$N_ctx"))
    end
    if f.n_atoms !== nothing && N != f.n_atoms
        throw(ArgumentError("q atom count $N != factor n_atoms=$(f.n_atoms)"))
    end
    all(isfinite, q_pos) || throw(ArgumentError("coordinates must be finite"))
    return N
end

"""
    solve_qeq_direct(f::ChargeEquilibrationFactor, q_pos, box=Types.NoBox())
        -> (charges, energy, mu)

Exact dense O(N^3) neutral-subspace solve for QEq charges `charges`, minimized energy `energy`,
and common chemical potential `mu = dU/dQ`.
"""
function solve_qeq_direct(f::ChargeEquilibrationFactor, q_pos::AbstractMatrix{Float64},
                          box::Types.AbstractBox = Types.NoBox())
    N = _check_qeq_dims(f, q_pos)
    A = zeros(Float64, N, N)
    chi = Vector{Float64}(undef, N)
    @inbounds for i in 1:N
        A[i, i] = _resolve_param(f.hardness, i)
        chi[i]  = _resolve_param(f.electronegativity, i)
    end
    k = f.coulomb_constant
    _for_each_pair(q_pos, box, f.cutoff_nm, f.tile_cache) do i, j
        d = Types.unwrap_displacement(box, q_pos, i, j)
        r = sqrt(Types.norm2(d))
        taper, _, _, keep = _quintic_taper(r, f.switch_nm, f.cutoff_nm)
        keep || return
        wij = _resolve_param(f.shielding_nm, i) + _resolve_param(f.shielding_nm, j)
        val = k * taper / hypot(r, wij)
        @inbounds begin
            A[i, j] = val
            A[j, i] = val
        end
    end
    all(isfinite, A) || throw(Types.NumericalFailure("QEq charge Hessian contains non-finite entries"))

    chg = fill(f.total_charge_e / N, N)
    if N > 1
        # Neutral-subspace projection B' A B, where B = [I_{N-1}; -1']
        nm1 = N - 1
        A_proj = Matrix{Float64}(undef, nm1, nm1)
        @inbounds begin
            ann = A[N, N]
            for j in 1:nm1
                anj = A[N, j]
                for i in 1:j
                    val = A[i, j] - A[i, N] - anj + ann
                    A_proj[i, j] = val
                    A_proj[j, i] = val
                end
            end
        end
        eig = eigen(Symmetric(A_proj))
        max_abs_A = maximum(abs, A)
        tol = eps(Float64) * N * max(max_abs_A, eig.values[end])
        if eig.values[1] <= tol
            throw(Types.NumericalFailure("QEq charge Hessian is not positive definite on neutral subspace (min eig=$(eig.values[1]))"))
        end
        g0 = A * chg .+ chi
        rhs = g0[N] .- view(g0, 1:nm1)
        dq = eig.vectors * ((eig.vectors' * rhs) ./ eig.values)
        @inbounds for i in 1:nm1
            chg[i] += dq[i]
        end
        chg[N] -= sum(dq)
    end
    pot = A * chg
    tot = chi .+ pot
    U = dot(chg, chi .+ 0.5 .* pot)
    mu = sum(tot) / N
    return (charges = chg, energy = U, mu = mu)
end

function _qeq_matvec!(y::Vector{Float64}, v::Vector{Float64},
                      f::ChargeEquilibrationFactor,
                      q_pos::AbstractMatrix{Float64},
                      box::Types.AbstractBox)
    N = length(v)
    @inbounds for i in 1:N
        y[i] = _resolve_param(f.hardness, i) * v[i]
    end
    k = f.coulomb_constant
    _for_each_pair(q_pos, box, f.cutoff_nm, f.tile_cache) do i, j
        d = Types.unwrap_displacement(box, q_pos, i, j)
        r = sqrt(Types.norm2(d))
        taper, _, _, keep = _quintic_taper(r, f.switch_nm, f.cutoff_nm)
        keep || return
        wij = _resolve_param(f.shielding_nm, i) + _resolve_param(f.shielding_nm, j)
        aij = k * taper / hypot(r, wij)
        @inbounds begin
            y[i] += aij * v[j]
            y[j] += aij * v[i]
        end
    end
    return y
end

# Jacobi diagonal preconditioner in the zero-sum subspace ker(1'):
# solves P D z = r with 1' z = 0, i.e. z = D^{-1} r - (sum(r/D)/sum(1/D)) D^{-1} 1.
function _qeq_precond!(z::Vector{Float64}, r::Vector{Float64}, invD::Vector{Float64}, sum_invD::Float64)
    N = length(r)
    num = 0.0
    @inbounds for i in 1:N
        num += r[i] * invD[i]
    end
    alpha = num / sum_invD
    @inbounds for i in 1:N
        z[i] = invD[i] * (r[i] - alpha)
    end
    return z
end

"""
    solve_qeq_cg(f::ChargeEquilibrationFactor, q_pos, box=Types.NoBox();
                 tol=f.cg_tol, maxiter=f.cg_maxiter) -> (charges, energy, mu, iterations, residual)

Matrix-free preconditioned Conjugate Gradient solve in the zero-sum subspace `sum(q) = Q`,
using the subspace-projected Jacobi diagonal preconditioner `(P D P)^+` and streamed pair evaluation
(supports `TilePairCache` for periodic `N > 64`). Zero `O(N^2)` matrix storage.
"""
function solve_qeq_cg(f::ChargeEquilibrationFactor, q_pos::AbstractMatrix{Float64},
                      box::Types.AbstractBox = Types.NoBox();
                      tol::Float64 = f.cg_tol, maxiter::Int = f.cg_maxiter)
    N = _check_qeq_dims(f, q_pos)
    chg = fill(f.total_charge_e / N, N)
    chi = Vector{Float64}(undef, N)
    invD = Vector{Float64}(undef, N)
    sum_invD = 0.0
    @inbounds for i in 1:N
        chi[i] = _resolve_param(f.electronegativity, i)
        id = 1.0 / _resolve_param(f.hardness, i)
        invD[i] = id
        sum_invD += id
    end

    if N == 1
        p1 = _resolve_param(f.hardness, 1) * chg[1]
        U = chg[1] * (chi[1] + 0.5 * p1)
        mu = chi[1] + p1
        return (charges = chg, energy = U, mu = mu, iterations = 0, residual = 0.0)
    end

    # Prime TilePairCache once before CG iterations if applicable
    if _can_use_tile_cache(box, N, f.cutoff_nm)
        _get_tile_cache!(f.tile_cache, q_pos, box, f.cutoff_nm::Float64)
    end

    Ax = Vector{Float64}(undef, N)
    _qeq_matvec!(Ax, chg, f, q_pos, box)

    # r = -P (A chg + chi)
    r = Vector{Float64}(undef, N)
    mean_g = 0.0
    @inbounds for i in 1:N
        mean_g += Ax[i] + chi[i]
    end
    mean_g /= N
    res_inf = 0.0
    chi_mean = sum(chi) / N
    chi_proj_inf = 0.0
    @inbounds for i in 1:N
        ri = mean_g - (Ax[i] + chi[i])
        r[i] = ri
        res_inf = max(res_inf, abs(ri))
        chi_proj_inf = max(chi_proj_inf, abs(chi[i] - chi_mean))
    end

    tol_abs = tol * max(1.0, chi_proj_inf)
    maxit = maxiter > 0 ? maxiter : max(200, 4 * N)

    z = Vector{Float64}(undef, N)
    _qeq_precond!(z, r, invD, sum_invD)
    p = copy(z)
    Ap = Vector{Float64}(undef, N)
    rz_old = dot(r, z)

    iters = 0
    while res_inf > tol_abs && iters < maxit
        iters += 1
        _qeq_matvec!(Ap, p, f, q_pos, box)
        # Project Ap to zero-sum subspace to suppress floating-point drift
        mean_Ap = sum(Ap) / N
        @inbounds for i in 1:N
            Ap[i] -= mean_Ap
        end
        pAp = dot(p, Ap)
        if !isfinite(pAp) || pAp <= 0.0
            throw(Types.NumericalFailure("QEq PCG encountered non-positive curvature p'Ap=$pAp"))
        end
        alpha = rz_old / pAp
        @inbounds for i in 1:N
            chg[i] += alpha * p[i]
            r[i]   -= alpha * Ap[i]
        end
        # Re-project residual to zero-sum subspace
        mean_r = sum(r) / N
        res_inf = 0.0
        @inbounds for i in 1:N
            r[i] -= mean_r
            res_inf = max(res_inf, abs(r[i]))
        end
        res_inf <= tol_abs && break
        _qeq_precond!(z, r, invD, sum_invD)
        rz_new = dot(r, z)
        beta = rz_new / rz_old
        @inbounds for i in 1:N
            p[i] = z[i] + beta * p[i]
        end
        # Periodically enforce exact charge sum
        if iters % 16 == 0
            corr = (sum(chg) - f.total_charge_e) / N
            chg .-= corr
        end
        rz_old = rz_new
    end

    if res_inf > tol_abs
        throw(Types.NumericalFailure("QEq PCG did not converge in $maxit iterations (residual=$res_inf > tol=$tol_abs)"))
    end

    corr = (sum(chg) - f.total_charge_e) / N
    chg .-= corr
    _qeq_matvec!(Ax, chg, f, q_pos, box)
    U = dot(chg, chi .+ 0.5 .* Ax)
    mu = (sum(chi) + sum(Ax)) / N
    return (charges = chg, energy = U, mu = mu, iterations = iters, residual = res_inf)
end

"""
    solve_qeq(f::ChargeEquilibrationFactor, q_pos, box=Types.NoBox(); solver=f.solver)
        -> (charges, energy, mu)

Solve QEq using `:direct`, `:cg`, or `:auto` (direct for `N <= 256`, matrix-free PCG for `N > 256`).
"""
function solve_qeq(f::ChargeEquilibrationFactor, q_pos::AbstractMatrix{Float64},
                   box::Types.AbstractBox = Types.NoBox();
                   solver::Symbol = f.solver)
    N = _check_qeq_dims(f, q_pos)
    use_cg = solver === :cg || (solver === :auto && N > 256)
    if use_cg
        res = solve_qeq_cg(f, q_pos, box)
        return (charges = res.charges, energy = res.energy, mu = res.mu)
    elseif solver === :direct || solver === :auto
        return solve_qeq_direct(f, q_pos, box)
    else
        throw(ArgumentError("unknown QEq solver :$solver"))
    end
end

"""
    qeq_chemical_potential(f::ChargeEquilibrationFactor, q_pos, box=Types.NoBox()) -> Float64

Return the common chemical potential `μ = dU/dQ` at the QEq optimum.
"""
function qeq_chemical_potential(f::ChargeEquilibrationFactor, q_pos::AbstractMatrix{Float64},
                                box::Types.AbstractBox = Types.NoBox())
    return solve_qeq(f, q_pos, box).mu
end

function _qeq_envelope!(F::Union{Nothing,AbstractMatrix{Float64}},
                        G::Union{Nothing,AbstractMatrix{Float64}},
                        grads::Union{Nothing,AbstractDict{Symbol}},
                        f::ChargeEquilibrationFactor,
                        q_pos::AbstractMatrix{Float64},
                        box::Types.AbstractBox)
    res = solve_qeq(f, q_pos, box)
    chg = res.charges
    energy = res.energy
    mu = res.mu
    N = length(chg)

    g_w = grads === nothing ? nothing : zeros(Float64, N)
    g_k = Ref(0.0)
    g_sw = Ref(0.0)
    g_rc = Ref(0.0)
    k = f.coulomb_constant

    need_pair_loop = F !== nothing || G !== nothing || grads !== nothing
    if need_pair_loop
        _for_each_pair(q_pos, box, f.cutoff_nm, f.tile_cache) do i, j
            d = Types.unwrap_displacement(box, q_pos, i, j)
            r = sqrt(Types.norm2(d))
            taper, slope, t, keep = _quintic_taper(r, f.switch_nm, f.cutoff_nm)
            keep || return
            wij = _resolve_param(f.shielding_nm, i) + _resolve_param(f.shielding_nm, j)
            radius = hypot(r, wij)
            base = @inbounds(chg[i] * chg[j]) / radius
            dtaper = k * base * slope
            rad_taper_over_r = -k * base * taper / (radius * radius)
            radial_over_r = rad_taper_over_r + (r > 0.0 ? dtaper / r : 0.0)

            if F !== nothing
                fx = radial_over_r * d.x
                fy = radial_over_r * d.y
                fz = radial_over_r * d.z
                @inbounds begin
                    F[1, i] -= fx; F[2, i] -= fy; F[3, i] -= fz
                    F[1, j] += fx; F[2, j] += fy; F[3, j] += fz
                end
            end
            if G !== nothing
                w = _frac_disp(box, d.x, d.y, d.z)
                _outer_add!(G, radial_over_r, d.x, d.y, d.z, w)
            end
            if grads !== nothing
                g_k[] += base * taper
                dw = rad_taper_over_r * wij
                @inbounds begin
                    g_w[i] += dw
                    g_w[j] += dw
                end
                if f.switch_nm !== nothing
                    g_sw[] -= (1.0 - t) * dtaper
                    g_rc[] -= t * dtaper
                end
            end
        end
    end

    if grads !== nothing
        grads[:electronegativity] = f.electronegativity isa Float64 ? sum(chg) : copy(chg)
        grads[:hardness]          = f.hardness isa Float64 ? 0.5 * sum(abs2, chg) : 0.5 .* (chg .^ 2)
        grads[:shielding_nm]      = f.shielding_nm isa Float64 ? sum(g_w) : g_w
        grads[:total_charge_e]    = mu
        grads[:mu]                = mu
        grads[:coulomb_constant]  = g_k[]
        if f.cutoff_nm !== nothing
            grads[:cutoff_nm] = g_rc[]
        end
        if f.switch_nm !== nothing
            grads[:switch_nm] = g_sw[]
        end
    end
    return (energy = energy, mu = mu, charges = chg)
end

function Factors.evaluate!(F::AbstractMatrix{Float64}, f::ChargeEquilibrationFactor,
                           q::AbstractMatrix{Float64}, ctx::Factors.Context)
    _check_qeq_dims(f, q, ctx.N)
    size(F) == size(q) || throw(ArgumentError("F must be 3×$(size(q,2))"))
    Base.mightalias(F, q) && throw(ArgumentError("force accumulator must not alias q"))
    return _qeq_envelope!(F, nothing, nothing, f, q, ctx.box).energy
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::ChargeEquilibrationFactor,
                                    q::AbstractMatrix{Float64}, ctx::Factors.Context)
    ctx.box isa Types.NoBox && throw(Types.UnsupportedGeometry("box derivative requires a periodic box"))
    Factors.force_consistent(f) ||
        throw(ArgumentError("ChargeEquilibrationFactor with hard cutoff is not force-consistent"))
    size(G) == (3, 3) || throw(ArgumentError("G must be 3×3"))
    _check_qeq_dims(f, q, ctx.N)
    _qeq_envelope!(nothing, G, nothing, f, q, ctx.box)
    return G
end

function evaluate_parameter_gradients!(F::AbstractMatrix{Float64},
                                       gradients::AbstractDict{Symbol},
                                       f::ChargeEquilibrationFactor,
                                       q::AbstractMatrix{Float64},
                                       ctx::Factors.Context)
    _check_qeq_dims(f, q, ctx.N)
    size(F) == size(q) || throw(ArgumentError("F must be 3×$(size(q,2))"))
    Base.mightalias(F, q) && throw(ArgumentError("force accumulator must not alias q"))
    fill!(F, 0.0)
    empty!(gradients)
    return _qeq_envelope!(F, nothing, gradients, f, q, ctx.box).energy
end

function evaluate_parameter_gradients!(f::ChargeEquilibrationFactor,
                                       q::AbstractMatrix{Float64},
                                       ctx::Factors.Context)
    _check_qeq_dims(f, q, ctx.N)
    F = zeros(Float64, 3, size(q, 2))
    G = ctx.box isa Types.NoBox ? nothing : zeros(Float64, 3, 3)
    grads = Dict{Symbol,Any}()
    res = _qeq_envelope!(F, G, grads, f, q, ctx.box)
    return (energy = res.energy, forces = F, box_derivative = G,
            gradients = grads, mu = res.mu, charges = res.charges)
end

# Register with ResolvedSystem & Factors.accumulate_box_derivative!
for FT in (:SuttonChenFactor, :TabulatedEAMFactor, :ChargeEquilibrationFactor)
    @eval begin
        if _HAS_RS
            ResolvedSystem.box_derivative_support(f::$FT) =
                Factors.force_consistent(f) ? nothing : "factor is not force-consistent at the cutoff"
        end
        if isdefined(Factors, :accumulate_box_derivative!)
            Factors.accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::$FT,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context) =
                accumulate_box_derivative!(G, f, q, ctx)
        end
    end
end

# ---------------------------------------------------------------------------
# 4. Pure-Julia Crystal, POSCAR/CIF I/O, Supercell, Miller Slab & Interface
# ---------------------------------------------------------------------------

"""
    Crystal(positions, cell, species; movable=nothing)

Pure-Julia periodic crystal structure in `nm`:
* `positions`: `3 × N` `Matrix{Float64}` Cartesian coordinates in nm.
* `cell`: `3 × 3` `Matrix{Float64}` with lattice vectors as columns in nm.
* `species`: `Vector{String}` of length `N`.
* `movable`: optional `3 × N` `Matrix{Bool}` selective-dynamics flags.
"""
struct Crystal
    positions::Matrix{Float64}
    cell::Matrix{Float64}
    species::Vector{String}
    movable::Union{Nothing,Matrix{Bool}}

    function Crystal(positions::AbstractMatrix{<:Real},
                     cell::AbstractMatrix{<:Real},
                     species::AbstractVector{<:AbstractString};
                     movable::Union{Nothing,AbstractMatrix{Bool}} = nothing)
        size(positions, 1) == 3 || throw(ArgumentError("positions must be 3×N, got $(size(positions))"))
        size(cell) == (3, 3) || throw(ArgumentError("cell must be 3×3, got $(size(cell))"))
        N = size(positions, 2)
        length(species) == N || throw(ArgumentError("species length $(length(species)) != N=$N"))
        pos = Matrix{Float64}(positions)
        cel = Matrix{Float64}(cell)
        all(isfinite, pos) || throw(ArgumentError("positions must be finite"))
        all(isfinite, cel) || throw(ArgumentError("cell must be finite"))
        det(cel) > 0.0 || throw(ArgumentError("cell must be right-handed with positive volume"))
        sp = String[String(s) for s in species]
        mov = if movable === nothing
            nothing
        else
            size(movable) == (3, N) || throw(ArgumentError("movable must be 3×$N"))
            Matrix{Bool}(movable)
        end
        return new(pos, cel, sp, mov)
    end
end

fractional_coordinates(c::Crystal) = c.cell \ c.positions

function crystal_box(c::Crystal; tol::Float64 = 1e-12)
    off = maximum(abs, c.cell .- Diagonal(diag(c.cell)))
    if off <= tol && c.cell[1,1] > 0 && c.cell[2,2] > 0 && c.cell[3,3] > 0
        return Types.OrthorhombicBox((c.cell[1,1], c.cell[2,2], c.cell[3,3]))
    end
    return Types.TriclinicBox(c.cell)
end

function _strip_poscar_comment(line::AbstractString)
    idx = findfirst(c -> c == '!' || c == '#', line)
    sub = idx === nothing ? line : SubString(line, 1, prevind(line, idx))
    return split(sub)
end

function _next_poscar_fields(lines::Vector{String}, ptr::Base.RefValue{Int})
    while ptr[] <= length(lines)
        toks = _strip_poscar_comment(lines[ptr[]])
        ptr[] += 1
        !isempty(toks) && return toks
    end
    throw(ArgumentError("unexpected end of POSCAR file"))
end

"""
    read_poscar(path; species=nothing) -> Crystal

Read a VASP 5/6 (or VASP 4 with explicit `species`) POSCAR file in Ångström,
returning a `Crystal` in `nm` with columns as lattice vectors. Safely parses/skips
`Selective dynamics` `T`/`F` flags if present.
"""
function read_poscar(path::AbstractString; species = nothing)
    lines = readlines(path)
    length(lines) >= 8 || throw(ArgumentError("incomplete POSCAR file: $path"))
    ptr = Ref(2) # skip comment line 1

    scale_toks = _next_poscar_fields(lines, ptr)
    scale = parse.(Float64, scale_toks)
    lattice_rows = Matrix{Float64}(undef, 3, 3)
    for r in 1:3
        vec_toks = _next_poscar_fields(lines, ptr)
        length(vec_toks) >= 3 || throw(ArgumentError("incomplete lattice vector on row $r"))
        for c in 1:3
            lattice_rows[r, c] = parse(Float64, vec_toks[c])
        end
    end

    if length(scale) == 1 && scale[1] < 0.0
        vol = det(lattice_rows)
        vol > 0.0 || throw(ArgumentError("POSCAR lattice must be right-handed"))
        scale = [cbrt(-scale[1] / vol)]
    end
    (length(scale) in (1, 3) && all(x -> isfinite(x) && x > 0.0, scale)) ||
        throw(ArgumentError("invalid POSCAR scaling factor"))

    # Lattice vectors in POSCAR are rows in Angstrom -> columns in nm
    if length(scale) == 1
        cell = Matrix{Float64}(transpose(lattice_rows)) .* (scale[1] * 0.1)
    else
        scaled_rows = copy(lattice_rows)
        for c in 1:3
            scaled_rows[:, c] .*= scale[c] * 0.1
        end
        cell = Matrix{Float64}(transpose(scaled_rows))
    end

    toks = _next_poscar_fields(lines, ptr)
    is_vasp4 = all(c -> isdigit(c), toks[1])
    local names::Vector{String}, counts::Vector{Int}
    if is_vasp4
        species === nothing && throw(ArgumentError("VASP 4 POSCAR requires explicit species keyword"))
        names = String[String(s) for s in species]
        counts = parse.(Int, toks)
    else
        names = String[String(t) for t in toks]
        if species !== nothing && String.(collect(species)) != names
            throw(ArgumentError("provided species disagree with POSCAR"))
        end
        counts = parse.(Int, _next_poscar_fields(lines, ptr))
    end
    length(names) == length(counts) && all(>(0), counts) ||
        throw(ArgumentError("invalid POSCAR species/counts"))

    mode_tok = lowercase(first(_next_poscar_fields(lines, ptr))[1])
    selective = mode_tok == 's'
    if selective
        mode_tok = lowercase(first(_next_poscar_fields(lines, ptr))[1])
    end
    mode_tok in ('d', 'c', 'k') ||
        throw(ArgumentError("expected Direct or Cartesian coordinates in POSCAR"))

    n_atoms = sum(counts)
    coords = Matrix{Float64}(undef, 3, n_atoms)
    mov = selective ? Matrix{Bool}(undef, 3, n_atoms) : nothing
    for a in 1:n_atoms
        row = _next_poscar_fields(lines, ptr)
        length(row) >= 3 || throw(ArgumentError("incomplete coordinate line for atom $a"))
        for d in 1:3
            coords[d, a] = parse(Float64, row[d])
        end
        if selective && length(row) >= 6
            for d in 1:3
                fl = uppercase(row[3 + d])
                fl in ("T", "F") || throw(ArgumentError("invalid Selective dynamics flag '$fl'"))
                mov[d, a] = (fl == "T")
            end
        elseif selective
            mov[:, a] .= true
        end
    end

    if mode_tok == 'd'
        positions = cell * coords
    else
        if length(scale) == 1
            positions = coords .* (scale[1] * 0.1)
        else
            positions = copy(coords)
            for d in 1:3
                positions[d, :] .*= scale[d] * 0.1
            end
        end
    end

    sp = String[]
    sizehint!(sp, n_atoms)
    for (sym, cnt) in zip(names, counts)
        for _ in 1:cnt
            push!(sp, sym)
        end
    end
    return Crystal(positions, cell, sp; movable = mov)
end

"""
    write_poscar(path, cryst::Crystal; direct=true)

Write `cryst` as a VASP 5 POSCAR file (Ångström, row lattice vectors), preserving atom order
by grouping consecutive identical species.
"""
function write_poscar(path::AbstractString, cryst::Crystal; direct::Bool = true)
    N = length(cryst.species)
    groups = Tuple{String,Int}[]
    if N > 0
        cur = cryst.species[1]
        cnt = 1
        for i in 2:N
            if cryst.species[i] == cur
                cnt += 1
            else
                push!(groups, (cur, cnt))
                cur = cryst.species[i]
                cnt = 1
            end
        end
        push!(groups, (cur, cnt))
    end

    coords = direct ? (cryst.cell \ cryst.positions) : (cryst.positions .* 10.0)
    open(path, "w") do io
        println(io, "Biology MM")
        println(io, "1.0")
        for col in 1:3
            println(io, join((cryst.cell[1, col] * 10.0, cryst.cell[2, col] * 10.0, cryst.cell[3, col] * 10.0), " "))
        end
        println(io, join([g[1] for g in groups], " "))
        println(io, join([g[2] for g in groups], " "))
        if cryst.movable !== nothing
            println(io, "Selective dynamics")
        end
        println(io, direct ? "Direct" : "Cartesian")
        for a in 1:N
            s = join((coords[1, a], coords[2, a], coords[3, a]), " ")
            if cryst.movable !== nothing
                flags = join((cryst.movable[d, a] ? "T" : "F" for d in 1:3), " ")
                println(io, s, " ", flags)
            else
                println(io, s)
            end
        end
    end
    return path
end

# --- Pure-Julia CIF parser ---

function _tokenize_cif(text::AbstractString)
    tokens = String[]
    i = firstindex(text)
    last = lastindex(text)
    while i <= last
        c = text[i]
        if isspace(c)
            i = nextind(text, i)
        elseif c == '#'
            while i <= last && text[i] != '\n'
                i = nextind(text, i)
            end
        elseif c == ';' && (i == firstindex(text) || text[prevind(text, i)] == '\n')
            # Multiline semicolon-delimited text block
            j = nextind(text, i)
            buf = IOBuffer()
            while j <= last
                if text[j] == '\n'
                    nj = nextind(text, j)
                    if nj <= last && text[nj] == ';'
                        i = nextind(text, nj)
                        break
                    end
                end
                write(buf, text[j])
                j = nextind(text, j)
            end
            push!(tokens, String(take!(buf)))
            j > last && break
        elseif c == '\'' || c == '"'
            qch = c
            j = nextind(text, i)
            buf = IOBuffer()
            while j <= last
                if text[j] == qch
                    nj = nextind(text, j)
                    if nj > last || isspace(text[nj])
                        i = nj
                        break
                    end
                end
                write(buf, text[j])
                j = nextind(text, j)
            end
            push!(tokens, String(take!(buf)))
            j > last && break
        else
            buf = IOBuffer()
            while i <= last && !isspace(text[i])
                write(buf, text[i])
                i = nextind(text, i)
            end
            push!(tokens, String(take!(buf)))
        end
    end
    return tokens
end

function _parse_cif_float(s::AbstractString)
    clean = replace(strip(s), r"\([^)]*\)" => "")
    return parse(Float64, clean)
end

function _clean_cif_symbol(s::AbstractString)
    m = match(r"^([A-Za-z]{1,2})", strip(s))
    m === nothing && throw(ArgumentError("cannot parse element symbol from '$s'"))
    sym = m.captures[1]
    return uppercase(sym[1:1]) * (length(sym) > 1 ? lowercase(sym[2:2]) : "")
end

function _parse_symop_expr(expr::AbstractString)
    # Parse one coordinate component like "-x+1/2", "1/2-y+x", "2*z"
    s = replace(lowercase(strip(expr)), r"\s+" => "")
    !isempty(s) || throw(ArgumentError("empty symop component"))
    row = zeros(Float64, 3)
    trans = 0.0
    # Split into signed terms
    i = 1
    n = lastindex(s)
    while i <= n
        sgn = 1.0
        if s[i] == '+'
            i = nextind(s, i)
        elseif s[i] == '-'
            sgn = -1.0
            i = nextind(s, i)
        end
        j = i
        while j <= n && s[j] != '+' && s[j] != '-'
            j = nextind(s, j)
        end
        term = SubString(s, i, prevind(s, j))
        i = j
        isempty(term) && continue
        if occursin('x', term) || occursin('y', term) || occursin('z', term)
            var = occursin('x', term) ? 1 : (occursin('y', term) ? 2 : 3)
            coeff_str = replace(replace(term, r"[xyz*]" => ""), r"^\+" => "")
            coeff = isempty(coeff_str) ? 1.0 : _parse_cif_fraction(coeff_str)
            row[var] += sgn * coeff
        else
            trans += sgn * _parse_cif_fraction(term)
        end
    end
    return row, trans
end

function _parse_cif_fraction(s::AbstractString)
    if occursin('/', s)
        parts = split(s, '/')
        length(parts) == 2 || throw(ArgumentError("invalid fraction '$s' in CIF symop"))
        return parse(Float64, parts[1]) / parse(Float64, parts[2])
    end
    return parse(Float64, s)
end

function _parse_symop(op_str::AbstractString)
    parts = split(op_str, ',')
    length(parts) == 3 || throw(ArgumentError("CIF symop must have 3 components: '$op_str'"))
    R = zeros(Float64, 3, 3)
    t = zeros(Float64, 3)
    for d in 1:3
        row, tr = _parse_symop_expr(parts[d])
        R[d, :] .= row
        t[d] = tr
    end
    return R, t
end

function _cell_from_lengths_angles(a_nm, b_nm, c_nm, alpha_deg, beta_deg, gamma_deg)
    ca = cosd(alpha_deg)
    cb = cosd(beta_deg)
    cg = cosd(gamma_deg)
    sg = sind(gamma_deg)
    sg > 1e-12 || throw(ArgumentError("degenerate unit cell gamma angle $gamma_deg"))
    va = [a_nm, 0.0, 0.0]
    vb = [b_nm * cg, b_nm * sg, 0.0]
    cx = c_nm * cb
    cy = c_nm * (ca - cb * cg) / sg
    cz2 = c_nm^2 - cx^2 - cy^2
    cz2 > 0.0 || throw(ArgumentError("inconsistent unit cell angles/lengths"))
    vc = [cx, cy, sqrt(cz2)]
    return hcat(va, vb, vc)
end

"""
    read_cif(path) -> Crystal

Pure-Julia CIF parser supporting unit cell parameters `(a, b, c, alpha, beta, gamma)`,
`_atom_site_fract_x/y/z`, `_atom_site_type_symbol`/`_atom_site_label`, and symmetry
operations (`_space_group_symop_operation_xyz` / `_symmetry_equiv_pos_as_xyz`).
"""
function read_cif(path::AbstractString)
    text = read(path, String)
    tokens = _tokenize_cif(text)
    tags = Dict{String,String}()
    symops = Tuple{Matrix{Float64},Vector{Float64}}[]
    atom_rows = Tuple{String,Float64,Float64,Float64}[]

    idx = 1
    ntok = length(tokens)
    while idx <= ntok
        tok = tokens[idx]
        ltok = lowercase(tok)
        if ltok == "loop_"
            idx += 1
            headers = String[]
            while idx <= ntok && startswith(tokens[idx], "_")
                push!(headers, lowercase(tokens[idx]))
                idx += 1
            end
            ncols = length(headers)
            ncols == 0 && continue
            rows = Vector{Vector{String}}()
            while idx <= ntok
                t_cur = lowercase(tokens[idx])
                if t_cur == "loop_" || startswith(t_cur, "_") || startswith(t_cur, "data_")
                    break
                end
                idx + ncols - 1 <= ntok || throw(ArgumentError("incomplete CIF loop row"))
                push!(rows, tokens[idx:(idx + ncols - 1)])
                idx += ncols
            end

            sym_col = findfirst(h -> h in ("_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz"), headers)
            if sym_col !== nothing
                for r in rows
                    push!(symops, _parse_symop(r[sym_col]))
                end
            end

            fx_col = findfirst(==("_atom_site_fract_x"), headers)
            fy_col = findfirst(==("_atom_site_fract_y"), headers)
            fz_col = findfirst(==("_atom_site_fract_z"), headers)
            sym_site_col = findfirst(==("_atom_site_type_symbol"), headers)
            lbl_site_col = findfirst(==("_atom_site_label"), headers)
            if fx_col !== nothing && fy_col !== nothing && fz_col !== nothing &&
               (sym_site_col !== nothing || lbl_site_col !== nothing)
                for r in rows
                    el = sym_site_col !== nothing ? _clean_cif_symbol(r[sym_site_col]) :
                                                    _clean_cif_symbol(r[lbl_site_col])
                    fx = _parse_cif_float(r[fx_col])
                    fy = _parse_cif_float(r[fy_col])
                    fz = _parse_cif_float(r[fz_col])
                    push!(atom_rows, (el, fx, fy, fz))
                end
            end
        elseif startswith(ltok, "_") && idx + 1 <= ntok
            tags[ltok] = tokens[idx + 1]
            idx += 2
        else
            idx += 1
        end
    end

    for req in ("_cell_length_a", "_cell_length_b", "_cell_length_c",
                "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma")
        haskey(tags, req) || throw(ArgumentError("CIF missing required tag $req"))
    end
    a_nm = _parse_cif_float(tags["_cell_length_a"]) * 0.1
    b_nm = _parse_cif_float(tags["_cell_length_b"]) * 0.1
    c_nm = _parse_cif_float(tags["_cell_length_c"]) * 0.1
    alpha = _parse_cif_float(tags["_cell_angle_alpha"])
    beta  = _parse_cif_float(tags["_cell_angle_beta"])
    gamma = _parse_cif_float(tags["_cell_angle_gamma"])
    cell = _cell_from_lengths_angles(a_nm, b_nm, c_nm, alpha, beta, gamma)

    !isempty(atom_rows) || throw(ArgumentError("CIF contains no _atom_site fractional coordinates"))
    if isempty(symops)
        push!(symops, (Matrix{Float64}(I, 3, 3), zeros(Float64, 3)))
    end

    exp_frac = Vector{NTuple{3,Float64}}()
    exp_sp   = String[]
    for (el, fx, fy, fz) in atom_rows
        f0 = [fx, fy, fz]
        for (R, t) in symops
            f_new = mod.(R * f0 .+ t, 1.0)
            # Snap values very close to 1.0 -> 0.0
            for d in 1:3
                if abs(f_new[d] - 1.0) < 1e-7 || abs(f_new[d]) < 1e-7
                    f_new[d] = 0.0
                end
            end
            is_dup = false
            for f_old in exp_frac
                df1 = f_new[1] - f_old[1]; df1 -= round(df1)
                df2 = f_new[2] - f_old[2]; df2 -= round(df2)
                df3 = f_new[3] - f_old[3]; df3 -= round(df3)
                dr = cell * [df1, df2, df3]
                if norm(dr) < 1e-4
                    is_dup = true
                    break
                end
            end
            if !is_dup
                push!(exp_frac, (f_new[1], f_new[2], f_new[3]))
                push!(exp_sp, el)
            end
        end
    end

    N = length(exp_sp)
    frac_mat = Matrix{Float64}(undef, 3, N)
    for i in 1:N
        frac_mat[1, i] = exp_frac[i][1]
        frac_mat[2, i] = exp_frac[i][2]
        frac_mat[3, i] = exp_frac[i][3]
    end
    positions = cell * frac_mat
    return Crystal(positions, cell, exp_sp)
end

# --- Supercell, Miller Slab & Interface Builders ---

@inline function _wrap_frac(s::Float64)
    r = s - round(s)
    return abs(r) < 1e-12 ? 0.0 : mod(s, 1.0)
end

function _cosets(M::AbstractMatrix{Int})
    size(M) == (3, 3) || throw(ArgumentError("supercell matrix must be 3×3"))
    a = Int[M[1,1], M[1,2], M[1,3]]
    b = Int[M[2,1], M[2,2], M[2,3]]
    c = Int[M[3,1], M[3,2], M[3,3]]
    adj = hcat(cross(b, c), cross(c, a), cross(a, b))
    detM = dot(a, adj[:, 1])
    detM > 0 || throw(ArgumentError("supercell matrix must have positive determinant, got $detM"))
    offsets = NTuple{3,Int}[(0, 0, 0)]
    seen = Set{NTuple{3,Int}}(offsets)
    idx = 1
    while idx <= length(offsets)
        off = offsets[idx]
        idx += 1
        for k in 1:3
            cand = (mod(off[1] + adj[1, k], detM),
                    mod(off[2] + adj[2, k], detM),
                    mod(off[3] + adj[3, k], detM))
            if !(cand in seen)
                push!(seen, cand)
                push!(offsets, cand)
            end
        end
    end
    return [Float64[o[1] / detM, o[2] / detM, o[3] / detM] for o in offsets]
end

"""
    make_supercell(cryst::Crystal, nx::Integer, ny::Integer, nz::Integer) -> Crystal
    make_supercell(cryst::Crystal, M::AbstractMatrix{<:Integer}) -> Crystal

Replicate `cryst` into an `(nx, ny, nz)` supercell or general positive-determinant
`3 × 3` integer supercell transformation `H_new = H * M'`.
"""
function make_supercell(cryst::Crystal, M::AbstractMatrix{<:Integer})
    Mint = Matrix{Int}(M)
    new_cell = cryst.cell * transpose(Mint)
    offsets = _cosets(Mint)
    n_off = length(offsets)
    N = length(cryst.species)
    base_frac = new_cell \ cryst.positions

    new_frac = Matrix{Float64}(undef, 3, N * n_off)
    new_sp   = Vector{String}(undef, N * n_off)
    new_mov  = cryst.movable === nothing ? nothing : Matrix{Bool}(undef, 3, N * n_off)

    pos_idx = 1
    @inbounds for i in 1:N
        for off in offsets
            new_frac[1, pos_idx] = _wrap_frac(base_frac[1, i] + off[1])
            new_frac[2, pos_idx] = _wrap_frac(base_frac[2, i] + off[2])
            new_frac[3, pos_idx] = _wrap_frac(base_frac[3, i] + off[3])
            new_sp[pos_idx] = cryst.species[i]
            if new_mov !== nothing
                new_mov[:, pos_idx] .= cryst.movable[:, i]
            end
            pos_idx += 1
        end
    end
    return Crystal(new_cell * new_frac, new_cell, new_sp; movable = new_mov)
end

function make_supercell(cryst::Crystal, nx::Integer, ny::Integer, nz::Integer)
    (nx >= 1 && ny >= 1 && nz >= 1) || throw(ArgumentError("supercell repeats must be >= 1"))
    return make_supercell(cryst, Diagonal(Int[nx, ny, nz]))
end

function _bezout(a::Int, b::Int)
    x, y, u, v = 1, 0, 0, 1
    aa, bb = a, b
    while bb != 0
        q = fld(aa, bb)
        r = aa - q * bb
        aa, bb, x, y, u, v = bb, r, u, v, x - q * u, y - q * v
    end
    return aa >= 0 ? (x, y) : (-x, -y)
end

"""
    miller_slab(cryst::Crystal, hkl; layers::Integer=1, vacuum_nm::Real=1.0, termination::Real=0.0) -> Crystal

Orient and cut a slab along Miller plane `(h, k, l)` with `layers` interplanar repeats
and total `vacuum_nm` divided equally between the bottom and top faces.
"""
function miller_slab(cryst::Crystal, hkl;
                     layers::Integer = 1,
                     vacuum_nm::Real = 1.0,
                     termination::Real = 0.0)
    length(hkl) == 3 || throw(ArgumentError("hkl must have 3 integer Miller indices"))
    hi, ki, li = Int(hkl[1]), Int(hkl[2]), Int(hkl[3])
    (hi == 0 && ki == 0 && li == 0) && throw(ArgumentError("Miller indices cannot all be zero"))
    layers >= 1 || throw(ArgumentError("layers must be >= 1"))
    vac = Float64(vacuum_nm)
    term = Float64(termination)
    (isfinite(vac) && vac >= 0.0 && isfinite(term)) ||
        throw(ArgumentError("vacuum_nm must be >= 0 and termination finite"))

    g_all = gcd(abs(hi), gcd(abs(ki), abs(li)))
    h = hi ÷ g_all; k = ki ÷ g_all; l = li ÷ g_all
    g = gcd(abs(h), abs(k))
    local u::NTuple{3,Int}, v::NTuple{3,Int}, w::NTuple{3,Int}
    if g != 0
        x, y = _bezout(h, k)
        p, q = _bezout(g, l)
        u = (k ÷ g, -h ÷ g, 0)
        v = (x * l, y * l, -g)
        w = (p * x, p * y, q)
    else
        u = (1, 0, 0)
        v = (0, l, 0)
        w = (0, 0, l)
    end

    w_vec = cryst.cell * Float64[w[1], w[2], w[3]]
    shifted_pos = cryst.positions .- (mod(term, 1.0) .* w_vec)
    shifted = Crystal(shifted_pos, cryst.cell, cryst.species; movable = cryst.movable)

    M = Int[u[1] u[2] u[3];
            v[1] v[2] v[3];
            layers * w[1] layers * w[2] layers * w[3]]
    sc = make_supercell(shifted, M)

    normal = transpose(cryst.cell) \ Float64[h, k, l]
    d_spacing = 1.0 / norm(normal)
    normal .*= d_spacing

    new_cell = copy(sc.cell)
    new_cell[:, 3] .= normal .* (layers * d_spacing + vac)
    frac = new_cell \ (sc.positions .+ (0.5 * vac .* normal))
    for i in axes(frac, 2)
        frac[1, i] = _wrap_frac(frac[1, i])
        frac[2, i] = _wrap_frac(frac[2, i])
    end
    return Crystal(new_cell * frac, new_cell, sc.species; movable = sc.movable)
end

miller_slab(cryst::Crystal, hkl, layers::Integer, vacuum_nm::Real; termination::Real = 0.0) =
    miller_slab(cryst, hkl; layers = layers, vacuum_nm = vacuum_nm, termination = termination)

"""
    assemble_interface(lower::Crystal, upper::Crystal; gap_nm::Real=0.2, vacuum_nm::Real=0.0) -> Crystal

Stack `upper` on top of `lower` along the interface normal with `gap_nm` separation
at the interface and periodic boundary (plus optional extra `vacuum_nm`). Requires matching
in-plane lattice vectors and perpendicular `c` axes.
"""
function assemble_interface(lower::Crystal, upper::Crystal;
                            gap_nm::Real = 0.2,
                            vacuum_nm::Real = 0.0)
    gap = Float64(gap_nm)
    vac = Float64(vacuum_nm)
    (isfinite(gap) && gap >= 0.0 && isfinite(vac) && vac >= 0.0) ||
        throw(ArgumentError("gap_nm and vacuum_nm must be finite and non-negative"))

    isapprox(lower.cell[:, 1:2], upper.cell[:, 1:2]; rtol = 1e-10, atol = 1e-12) ||
        throw(ArgumentError("in-plane lattice vectors must match"))

    normal = cross(lower.cell[:, 1], lower.cell[:, 2])
    normal ./= norm(normal)

    for (lbl, cel) in (("lower", lower), ("upper", upper))
        cv = cel.cell[:, 3]
        isapprox(cv, normal .* dot(normal, cv); rtol = 1e-10, atol = 1e-12) ||
            throw(ArgumentError("$lbl cell c-vector must be perpendicular to the interface"))
        z = vec(transpose(normal) * cel.positions)
        z_max = dot(normal, cv)
        (minimum(z) >= -1e-10 && maximum(z) <= z_max + 1e-10) ||
            throw(ArgumentError("$lbl positions lie outside cell along interface normal"))
    end

    offset = lower.cell[:, 3] .+ normal .* gap
    new_cell = copy(lower.cell)
    new_cell[:, 3] .+= upper.cell[:, 3] .+ normal .* (2.0 * gap + vac)
    new_pos = hcat(lower.positions, upper.positions .+ offset)
    new_sp  = vcat(lower.species, upper.species)

    new_mov = if lower.movable !== nothing || upper.movable !== nothing
        m1 = lower.movable !== nothing ? lower.movable : trues(3, length(lower.species))
        m2 = upper.movable !== nothing ? upper.movable : trues(3, length(upper.species))
        hcat(m1, m2)
    else
        nothing
    end
    return Crystal(new_pos, new_cell, new_sp; movable = new_mov)
end

end # module MaterialsFactors
