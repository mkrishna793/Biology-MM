# `InteractionGraph` — composable, deterministic force-field graph, exact
# fixed-fractional triclinic box derivatives and virials, parameter-tying /
# Gauss-Newton calibration, reusable spatial tile cache, and streaming
# Velocity Verlet with constraints, thermostats, and shadow-Hamiltonian monitors.
#
# Note: Header uses `#` comments rather than a module docstring because the module
# and `InteractionGraph` struct share the same name (cf. `ResolvedSystem.jl`).
module InteractionGraph

using LinearAlgebra
using Random
using ..Types
using ..Types: AbstractBox, NoBox, OrthorhombicBox, TriclinicBox, SVector3,
               norm2, unwrap_displacement, box_volume
using ..Factors
using ..Neighbors
using ..Constraints

import ..ResolvedSystem: accumulate_box_derivative!
import ..ParameterGradients: evaluate_parameter_gradients!

export FactorResult, InteractionGraph,
       evaluate_graph!, evaluate_graph,
       box_derivative_graph!, virial_graph, parameter_gradients_graph!,
       accumulate_box_derivative!, evaluate_parameter_gradients!,
       ParameterModel, BoundParameterModel, bind_parameters, build_graph,
       pullback_gradients, gauss_newton_step, fit_parameters,
       TileGraphCache, refresh_graph_cache!,
       GraphFrame, simulate_graph, apply!, observe!

# ---------------------------------------------------------------------------
# Generic hooks for duck-typed thermostat & shadow monitor
# ---------------------------------------------------------------------------

"""
    apply!(thermostat, q, p, masses, dt, rng)

Generic thermostat hook invoked by `simulate_graph`. User thermostats may
either implement `InteractionGraph.apply!(t, q, p, masses, dt, rng)` or provide
a callable property `t.apply!(q, p, masses, dt, rng)`.
"""
function apply! end

"""
    observe!(monitor, step, time, q, p, F, U, masses, dt, graph, ctx)

Generic observer / shadow-Hamiltonian monitor hook invoked by `simulate_graph`.
Monitors may either implement `InteractionGraph.observe!(...)` or provide a
callable property `m.observe!(step, time, q, p, F, U, masses, dt, graph, ctx)`.
"""
function observe! end

# ---------------------------------------------------------------------------
# Compensated summation & geometry helpers
# ---------------------------------------------------------------------------

@inline function _neumaier_add(sum_val::Float64, comp::Float64, x::Float64)
    t = sum_val + x
    if abs(sum_val) >= abs(x)
        comp += (sum_val - t) + x
    else
        comp += (x - t) + sum_val
    end
    return t, comp
end

@inline function _box_matrix(box::OrthorhombicBox)
    L = box.L
    return Float64[L[1] 0.0 0.0; 0.0 L[2] 0.0; 0.0 0.0 L[3]]
end
@inline _box_matrix(box::TriclinicBox) = box.H
@inline function _box_matrix(box::NoBox)
    throw(Types.UnsupportedGeometry("no periodic box: lattice matrix is undefined"))
end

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
                             dx::Float64, dy::Float64, dz::Float64,
                             wx::Float64, wy::Float64, wz::Float64)
    gx = c * dx; gy = c * dy; gz = c * dz
    @inbounds begin
        G[1, 1] += gx * wx; G[1, 2] += gx * wy; G[1, 3] += gx * wz
        G[2, 1] += gy * wx; G[2, 2] += gy * wy; G[2, 3] += gy * wz
        G[3, 1] += gz * wx; G[3, 2] += gz * wy; G[3, 3] += gz * wz
    end
    return G
end

@inline _outer_add!(G::AbstractMatrix{Float64}, c::Float64, d::SVector3, w::NTuple{3,Float64}) =
    _outer_add!(G, c, d.x, d.y, d.z, w[1], w[2], w[3])

# ---------------------------------------------------------------------------
# Built-in FoundationCore Factors support for box & parameter derivatives
# ---------------------------------------------------------------------------

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::Factors.HarmonicBond,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    d = unwrap_displacement(ctx.box, q, f.i, f.j)
    r2 = norm2(d)
    r2 < 1e-24 && (G .= Inf; return G)
    r = sqrt(r2)
    dr = r - f.r0
    _outer_add!(G, f.k * dr / r, d, _frac_disp(ctx.box, d))
    return G
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::Factors.HarmonicAngle,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    u1 = unwrap_displacement(ctx.box, q, f.i, f.j)
    u2 = unwrap_displacement(ctx.box, q, f.k, f.j)
    r1 = sqrt(norm2(u1)); r2 = sqrt(norm2(u2))
    (r1 < 1e-12 || r2 < 1e-12) && (G .= Inf; return G)
    ct = clamp(Factors._dot(u1, u2) / (r1 * r2), -1.0, 1.0)
    th = acos(ct)
    st = sin(th)
    abs(st) < 1e-12 && (G .= Inf; return G)
    dth = th - f.theta0
    c = -1.0 / (r1 * r2 * st)
    e1 = SVector3(u2.x - ct * (r2 / r1) * u1.x,
                  u2.y - ct * (r2 / r1) * u1.y,
                  u2.z - ct * (r2 / r1) * u1.z)
    e2 = SVector3(u1.x - ct * (r1 / r2) * u2.x,
                  u1.y - ct * (r1 / r2) * u2.y,
                  u1.z - ct * (r1 / r2) * u2.z)
    coef = f.ktheta * dth * c
    _outer_add!(G, coef, e1, _frac_disp(ctx.box, u1))
    _outer_add!(G, coef, e2, _frac_disp(ctx.box, u2))
    return G
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::Factors.PeriodicDihedral,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    t = Factors.dihedral_angle_grad(q, ctx.box, f.i, f.j, f.k, f.l)
    if t === nothing
        G .= Inf
        return G
    end
    phi, (_, gj, gk, gl) = t
    arg = f.n * phi - f.phi0
    mult = f.kphi * f.n * sin(arg)
    w1 = _frac_disp(ctx.box, unwrap_displacement(ctx.box, q, f.j, f.i))
    w2 = _frac_disp(ctx.box, unwrap_displacement(ctx.box, q, f.k, f.j))
    w3 = _frac_disp(ctx.box, unwrap_displacement(ctx.box, q, f.l, f.k))
    sk = (w1[1] + w2[1], w1[2] + w2[2], w1[3] + w2[3])
    sl = (sk[1] + w3[1], sk[2] + w3[2], sk[3] + w3[3])
    _outer_add!(G, -mult, gj, w1)
    _outer_add!(G, -mult, gk, sk)
    _outer_add!(G, -mult, gl, sl)
    return G
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::Factors.LennardJonesPair,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    (f.mode === :none || f.mode === :lfs) ||
        throw(ArgumentError("LennardJonesPair mode :$(f.mode) is not force-consistent at cutoff"))
    d = unwrap_displacement(ctx.box, q, f.i, f.j)
    r2 = norm2(d)
    r2 < 1e-24 && (G .= Inf; return G)
    r = sqrt(r2)
    (f.mode !== :none && r > f.rc) && return G
    dudr = Factors.lj_dudr(f.ε, f.σ, r)
    if f.mode === :lfs
        dudr -= Factors.lj_dudr(f.ε, f.σ, f.rc)
    end
    _outer_add!(G, f.lj_scale * dudr / r, d, _frac_disp(ctx.box, d))
    return G
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, f::Factors.BipartiteHarmonicGroup,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    N = size(q, 2)
    F = zeros(Float64, 3, N)
    Factors.evaluate!(F, f, q, ctx)
    @inbounds for a in 1:N
        w = _frac_disp(ctx.box, SVector3(q[1, a], q[2, a], q[3, a]))
        _outer_add!(G, -1.0, F[1, a], F[2, a], F[3, a], w[1], w[2], w[3])
    end
    return G
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, f::Factors.HarmonicBond,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    d = unwrap_displacement(ctx.box, q, f.i, f.j)
    r2 = norm2(d)
    r2 < 1e-24 && return Inf
    r = sqrt(r2)
    dr = r - f.r0
    g["k"] = get(g, "k", 0.0) + 0.5 * dr * dr
    g["r0"] = get(g, "r0", 0.0) - f.k * dr
    return 0.5 * f.k * dr * dr
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, f::Factors.HarmonicAngle,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    u1 = unwrap_displacement(ctx.box, q, f.i, f.j)
    u2 = unwrap_displacement(ctx.box, q, f.k, f.j)
    r1 = sqrt(norm2(u1)); r2 = sqrt(norm2(u2))
    (r1 < 1e-12 || r2 < 1e-12) && return Inf
    ct = clamp(Factors._dot(u1, u2) / (r1 * r2), -1.0, 1.0)
    th = acos(ct)
    abs(sin(th)) < 1e-12 && return Inf
    dth = th - f.theta0
    g["ktheta"] = get(g, "ktheta", 0.0) + 0.5 * dth * dth
    g["theta0"] = get(g, "theta0", 0.0) - f.ktheta * dth
    return 0.5 * f.ktheta * dth * dth
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, f::Factors.PeriodicDihedral,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    t = Factors.dihedral_angle_grad(q, ctx.box, f.i, f.j, f.k, f.l)
    t === nothing && return Inf
    phi = t[1]
    arg = f.n * phi - f.phi0
    g["kphi"] = get(g, "kphi", 0.0) + (1.0 + cos(arg))
    g["phi0"] = get(g, "phi0", 0.0) + f.kphi * sin(arg)
    return f.kphi * (1.0 + cos(arg))
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, f::Factors.LennardJonesPair,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    d = unwrap_displacement(ctx.box, q, f.i, f.j)
    r2 = norm2(d)
    r2 < 1e-24 && return Inf
    r = sqrt(r2)
    if f.mode !== :none && r > f.rc
        g["epsilon"] = get(g, "epsilon", 0.0)
        g["sigma"] = get(g, "sigma", 0.0)
        return 0.0
    end
    s6 = (f.σ / r)^6
    u = Factors.lj_energy(f.ε, f.σ, r)
    deps = 4.0 * (s6 * s6 - s6)
    dsig = 24.0 * f.ε * (2.0 * s6 - 1.0) * s6 / f.σ
    if f.mode === :lfs
        rc = f.rc
        sc6 = (f.σ / rc)^6
        u = u - Factors.lj_energy(f.ε, f.σ, rc) - Factors.lj_dudr(f.ε, f.σ, rc) * (r - rc)
        dr = r - rc
        deps -= 4.0 * (sc6 * sc6 - sc6) + 24.0 * (sc6 - 2.0 * sc6 * sc6) / rc * dr
        dsig -= 24.0 * f.ε * (2.0 * sc6 - 1.0) * sc6 / f.σ +
                24.0 * f.ε * (1.0 - 4.0 * sc6) * 6.0 * sc6 / (f.σ * rc) * dr
    elseif f.mode === :shift
        rc = f.rc
        sc6 = (f.σ / rc)^6
        u -= Factors.lj_energy(f.ε, f.σ, rc)
        deps -= 4.0 * (sc6 * sc6 - sc6)
        dsig -= 24.0 * f.ε * (2.0 * sc6 - 1.0) * sc6 / f.σ
    end
    g["epsilon"] = get(g, "epsilon", 0.0) + f.lj_scale * deps
    g["sigma"] = get(g, "sigma", 0.0) + f.lj_scale * dsig
    return f.lj_scale * u
end

# ---------------------------------------------------------------------------
# FactorResult & InteractionGraph
# ---------------------------------------------------------------------------

"""
    FactorResult

Container returned by `evaluate_graph` holding total potential energy `energy`,
forces `forces = -∂U/∂q`, fixed-fractional cell gradient `cell_gradient = ∂U/∂h|_s`,
namespaced `parameter_gradients`, and per-factor scalar `terms`.
"""
struct FactorResult
    energy::Float64
    forces::Matrix{Float64}
    cell_gradient::Matrix{Float64}
    parameter_gradients::Dict{String,Any}
    terms::Dict{Symbol,Float64}
end

function FactorResult(energy::Real, forces::AbstractMatrix{<:Real},
                      cell_gradient::AbstractMatrix{<:Real} = zeros(Float64, 3, 3),
                      parameter_gradients::AbstractDict{String} = Dict{String,Any}(),
                      terms::AbstractDict{Symbol} = Dict{Symbol,Float64}())
    return FactorResult(
        Float64(energy),
        Matrix{Float64}(forces),
        Matrix{Float64}(cell_gradient),
        Dict{String,Any}(string(k) => v for (k, v) in parameter_gradients),
        Dict{Symbol,Float64}(k => Float64(v) for (k, v) in terms),
    )
end

"""
    InteractionGraph

Ordered collection of named interaction factors stored as `Vector{Pair{Symbol,Any}}`,
sorted lexically by factor name for deterministic compensated summation and
consistent parameter gradient namespacing (`"<factor>.<param>"`).
"""
struct InteractionGraph
    factors::Vector{Pair{Symbol,Any}}
    function InteractionGraph(factors::AbstractVector{<:Pair{Symbol,<:Any}})
        seen = Set{Symbol}()
        cleaned = Pair{Symbol,Any}[]
        sizehint!(cleaned, length(factors))
        for (name, fac) in factors
            sname = String(name)
            !isempty(strip(sname)) || throw(ArgumentError("factor name must be nonempty"))
            !occursin('.', sname) || throw(ArgumentError("factor name :$name must not contain '.'"))
            name in seen && throw(ArgumentError("duplicate factor name :$name"))
            push!(seen, name)
            push!(cleaned, name => fac)
        end
        sort!(cleaned; by = p -> String(first(p)))
        return new(cleaned)
    end
end

InteractionGraph(factors::AbstractDict{Symbol,<:Any}) =
    InteractionGraph(Pair{Symbol,Any}[k => v for (k, v) in factors])

InteractionGraph(factors::NamedTuple) =
    InteractionGraph(Pair{Symbol,Any}[k => getproperty(factors, k) for k in keys(factors)])

InteractionGraph(factors::Pair{Symbol,<:Any}...) =
    InteractionGraph(Pair{Symbol,Any}[f for f in factors])

Base.length(g::InteractionGraph) = length(g.factors)
Base.isempty(g::InteractionGraph) = isempty(g.factors)
Base.iterate(g::InteractionGraph, state...) = iterate(g.factors, state...)
Base.keys(g::InteractionGraph) = Symbol[first(p) for p in g.factors]
function Base.getindex(g::InteractionGraph, name::Symbol)
    for (k, v) in g.factors
        k === name && return v
    end
    throw(KeyError(name))
end

@inline function _validate_q_ctx(q::AbstractMatrix{Float64}, ctx::Factors.Context)
    size(q, 1) == 3 || throw(Types.InvalidState("positions must be 3 x N, got $(size(q))"))
    size(q, 2) == ctx.N || throw(Types.InvalidState("positions have $(size(q, 2)) atoms, context expects $(ctx.N)"))
    all(isfinite, q) || throw(Types.InvalidState("positions contain non-finite coordinates"))
    return nothing
end

"""
    evaluate_graph!(F, graph, q, ctx; terms=nothing) -> Float64

Zero `F`, evaluate every factor in `graph` in lexical order accumulating forces
`F = -∂U/∂q`, optionally populate `terms[name]`, and return the compensated
total potential energy.
"""
function evaluate_graph!(F::AbstractMatrix{Float64}, graph::InteractionGraph,
                         q::AbstractMatrix{Float64}, ctx::Factors.Context;
                         terms::Union{Nothing,AbstractDict{Symbol,Float64}} = nothing)
    _validate_q_ctx(q, ctx)
    size(F) == size(q) || throw(Types.InvalidState("force buffer shape $(size(F)) != $(size(q))"))
    fill!(F, 0.0)
    terms !== nothing && empty!(terms)
    s = 0.0
    c = 0.0
    for (name, fac) in graph.factors
        u = Float64(Factors.evaluate!(F, fac, q, ctx))
        terms !== nothing && (terms[name] = u)
        s, c = _neumaier_add(s, c, u)
    end
    return s + c
end

"""
    box_derivative_graph!(G, graph, q, ctx) -> G

Zero `G` (`3 × 3`) and accumulate fixed-fractional box derivatives
`G[a,b] = ∂U/∂h[a,b]|_s` across all factors in `graph`.
"""
function box_derivative_graph!(G::AbstractMatrix{Float64}, graph::InteractionGraph,
                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    _validate_q_ctx(q, ctx)
    size(G) == (3, 3) || throw(Types.InvalidGeometry("box derivative buffer must be 3 x 3, got $(size(G))"))
    !(ctx.box isa NoBox) ||
        throw(Types.UnsupportedGeometry("no periodic box: box derivative requires lattice vectors"))
    fill!(G, 0.0)
    for (_, fac) in graph.factors
        accumulate_box_derivative!(G, fac, q, ctx)
    end
    return G
end

"""
    virial_graph(graph, q, ctx) -> Matrix{Float64}

Compute the `3 × 3` configurational virial `Ξ = -h * G'` where `h` has lattice
vectors as columns and `G = ∂U/∂h|_s`.
"""
function virial_graph(graph::InteractionGraph, q::AbstractMatrix{Float64}, ctx::Factors.Context)
    G = zeros(Float64, 3, 3)
    box_derivative_graph!(G, graph, q, ctx)
    h = _box_matrix(ctx.box)
    return -h * transpose(G)
end

"""
    parameter_gradients_graph!(grads, graph, q, ctx) -> Float64

Empty `grads`, accumulate parameter derivatives from every factor in `graph`
namespaced as `"<factor>.<param>"`, and return the compensated total energy.
"""
function parameter_gradients_graph!(grads::AbstractDict{String}, graph::InteractionGraph,
                                    q::AbstractMatrix{Float64}, ctx::Factors.Context)
    _validate_q_ctx(q, ctx)
    empty!(grads)
    s = 0.0
    c = 0.0
    local_g = Dict{String,Any}()
    for (name, fac) in graph.factors
        empty!(local_g)
        u = Float64(evaluate_parameter_gradients!(local_g, fac, q, ctx))
        prefix = string(name, ".")
        for (k, v) in local_g
            grads[string(prefix, k)] = v
        end
        s, c = _neumaier_add(s, c, u)
    end
    return s + c
end

"""
    evaluate_graph(graph, q, ctx; with_box=true, with_params=false) -> FactorResult

Evaluate energy, forces, optional box derivative (`with_box`), and optional
parameter gradients (`with_params`) for `graph`.
"""
function evaluate_graph(graph::InteractionGraph, q::AbstractMatrix{Float64},
                        ctx::Factors.Context;
                        with_box::Bool = true, with_params::Bool = false)
    _validate_q_ctx(q, ctx)
    F = zeros(Float64, 3, ctx.N)
    terms = Dict{Symbol,Float64}()
    U = evaluate_graph!(F, graph, q, ctx; terms = terms)
    G = zeros(Float64, 3, 3)
    if with_box && !(ctx.box isa NoBox)
        box_derivative_graph!(G, graph, q, ctx)
    end
    pgrads = Dict{String,Any}()
    if with_params
        parameter_gradients_graph!(pgrads, graph, q, ctx)
    end
    return FactorResult(U, F, G, pgrads, terms)
end

# ---------------------------------------------------------------------------
# Spatial TileGraphCache wrapping Neighbors.TilePairCache
# ---------------------------------------------------------------------------

"""
    TileGraphCache

Reusable spatial tile cache wrapping `Neighbors.TilePairCache` so multiple
nonbonded factors in an `InteractionGraph` share one Morton-ordered tile pair
list and rebuild check.
"""
mutable struct TileGraphCache
    tile_cache::Neighbors.TilePairCache
    rcut::Float64
    skin::Float64
end

function TileGraphCache(q::AbstractMatrix{<:Real}, box::AbstractBox,
                        rcut::Real, skin::Real = 0.2;
                        tile_size::Int = Neighbors.TILE_SIZE)
    qm = Matrix{Float64}(q)
    tc = Neighbors.TilePairCache(qm, box, Float64(rcut), Float64(skin); tile_size = tile_size)
    return TileGraphCache(tc, Float64(rcut), Float64(skin))
end

function refresh_graph_cache!(cache::TileGraphCache, q::AbstractMatrix{Float64},
                              box::AbstractBox = cache.tile_cache.build_box)
    return Neighbors.refresh_tile_cache!(cache.tile_cache, q, box)
end

Neighbors.num_tile_pairs(c::TileGraphCache) = Neighbors.num_tile_pairs(c.tile_cache)
Neighbors.tile_cache_stale(c::TileGraphCache, q::AbstractMatrix{Float64}, box::AbstractBox = c.tile_cache.build_box) =
    Neighbors.tile_cache_stale(c.tile_cache, q, box)
Neighbors.tile_cache_diagnostics(c::TileGraphCache, args...) =
    Neighbors.tile_cache_diagnostics(c.tile_cache, args...)

# ---------------------------------------------------------------------------
# ParameterModel, pullback & Gauss-Newton parameter calibration
# ---------------------------------------------------------------------------

"""
    ParameterModel(factories, bindings; fixed=Dict())

Maps shared parameter `Symbol`s to lists of `"<factor>.<param>"` paths or
factor rebuild specifications. `factories` maps factor name `Symbol` to a
builder callback accepting keyword arguments for its bound/fixed parameters.
"""
struct ParameterModel
    factories::Vector{Pair{Symbol,Function}}
    bindings::Dict{Symbol,Vector{String}}
    fixed::Dict{Symbol,Dict{Symbol,Any}}
    function ParameterModel(factories, bindings; fixed = Dict{Symbol,Dict{Symbol,Any}}())
        fac_vec = Pair{Symbol,Function}[]
        fac_names = Set{Symbol}()
        for (k, fn) in factories
            ks = Symbol(k)
            push!(fac_vec, ks => fn)
            push!(fac_names, ks)
        end
        isempty(fac_vec) && throw(ArgumentError("ParameterModel requires at least one factor factory"))
        sort!(fac_vec; by = p -> String(first(p)))

        norm_bindings = Dict{Symbol,Vector{String}}()
        if bindings isa AbstractDict{Symbol,<:AbstractVector}
            for (param, paths) in bindings
                norm_bindings[param] = String[String(p) for p in paths]
            end
        elseif bindings isa AbstractDict{<:AbstractString,Symbol}
            for (path, param) in bindings
                push!(get!(norm_bindings, param, String[]), String(path))
            end
        else
            for (param, paths) in bindings
                norm_bindings[Symbol(param)] = paths isa AbstractString ? String[String(paths)] : String[String(p) for p in paths]
            end
        end
        isempty(norm_bindings) && throw(ArgumentError("ParameterModel requires at least one parameter binding"))
        for (param, paths) in norm_bindings
            for path in paths
                parts = split(path, '.'; limit = 2)
                length(parts) == 2 || throw(ArgumentError("invalid parameter path '$path' for :$param; expected '<factor>.<param>'"))
                fac_sym = Symbol(parts[1])
                fac_sym in fac_names || throw(ArgumentError("unknown factor :$fac_sym in binding '$path'"))
            end
        end
        fixed_norm = Dict{Symbol,Dict{Symbol,Any}}()
        for (fk, fv) in fixed
            fixed_norm[Symbol(fk)] = Dict{Symbol,Any}(Symbol(pk) => pv for (pk, pv) in fv)
        end
        return new(fac_vec, norm_bindings, fixed_norm)
    end
end

"""
    BoundParameterModel

An `InteractionGraph` bound to a `ParameterModel` and concrete shared parameter
values, supporting joint evaluation and shared-parameter gradient pullback.
"""
struct BoundParameterModel <: Factors.AbstractFactor
    model::ParameterModel
    graph::InteractionGraph
    params::Dict{Symbol,Any}
end

"""
    build_graph(model::ParameterModel, params::AbstractDict{Symbol}) -> InteractionGraph

Instantiate an `InteractionGraph` from `model` using the shared parameter
values in `params`.
"""
function build_graph(model::ParameterModel, params::AbstractDict{Symbol})
    for k in keys(model.bindings)
        haskey(params, k) || throw(KeyError(k))
    end
    kwargs_by_fac = Dict{Symbol,Dict{Symbol,Any}}()
    for (fac_name, _) in model.factories
        d = Dict{Symbol,Any}()
        if haskey(model.fixed, fac_name)
            for (pk, pv) in model.fixed[fac_name]
                d[pk] = pv
            end
        end
        kwargs_by_fac[fac_name] = d
    end
    for (shared_sym, paths) in model.bindings
        val = params[shared_sym]
        for path in paths
            fac_str, param_str = split(path, '.'; limit = 2)
            kwargs_by_fac[Symbol(fac_str)][Symbol(param_str)] = val
        end
    end
    built = Pair{Symbol,Any}[]
    sizehint!(built, length(model.factories))
    for (fac_name, fn) in model.factories
        kw = kwargs_by_fac[fac_name]
        nt = (; (k => v for (k, v) in kw)...)
        push!(built, fac_name => fn(; nt...))
    end
    return InteractionGraph(built)
end

build_graph(model::ParameterModel; kwargs...) =
    build_graph(model, Dict{Symbol,Any}(k => v for (k, v) in kwargs))

function bind_parameters(model::ParameterModel, params::AbstractDict{Symbol})
    pdict = Dict{Symbol,Any}(k => (v isa AbstractArray ? copy(v) : Float64(v)) for (k, v) in params)
    return BoundParameterModel(model, build_graph(model, pdict), pdict)
end

bind_parameters(model::ParameterModel; kwargs...) =
    bind_parameters(model, Dict{Symbol,Any}(k => v for (k, v) in kwargs))

function pullback_gradients(model::ParameterModel, path_grads::AbstractDict{String},
                            params::AbstractDict{Symbol})
    out = Dict{Symbol,Any}()
    for (shared_sym, paths) in model.bindings
        ref = params[shared_sym]
        acc = ref isa AbstractArray ? zeros(Float64, size(ref)) : 0.0
        for p in paths
            haskey(path_grads, p) || throw(KeyError(p))
            gval = path_grads[p]
            if acc isa AbstractArray
                acc .+= gval
            else
                acc += Float64(gval)
            end
        end
        out[shared_sym] = acc
    end
    return out
end

Factors.factor_support_size(b::BoundParameterModel) =
    isempty(b.graph.factors) ? 0 : maximum(Factors.factor_support_size(f) for (_, f) in b.graph.factors)
Factors.read_support(b::BoundParameterModel) = ()
Factors.is_local(::BoundParameterModel) = false
Factors.force_consistent(b::BoundParameterModel) =
    all(Factors.force_consistent(f) for (_, f) in b.graph.factors)

function Factors.evaluate!(F::AbstractMatrix{Float64}, b::BoundParameterModel,
                           q::AbstractMatrix{Float64}, ctx::Factors.Context)
    s = 0.0; c = 0.0
    for (_, fac) in b.graph.factors
        u = Float64(Factors.evaluate!(F, fac, q, ctx))
        s, c = _neumaier_add(s, c, u)
    end
    return s + c
end

function accumulate_box_derivative!(G::AbstractMatrix{Float64}, b::BoundParameterModel,
                                            q::AbstractMatrix{Float64}, ctx::Factors.Context)
    for (_, fac) in b.graph.factors
        accumulate_box_derivative!(G, fac, q, ctx)
    end
    return G
end

function evaluate_parameter_gradients!(g::AbstractDict{String}, b::BoundParameterModel,
                                               q::AbstractMatrix{Float64}, ctx::Factors.Context)
    path_grads = Dict{String,Any}()
    u = parameter_gradients_graph!(path_grads, b.graph, q, ctx)
    pulled = pullback_gradients(b.model, path_grads, b.params)
    for (k, v) in pulled
        ks = String(k)
        if haskey(g, ks) && g[ks] isa AbstractArray
            g[ks] .+= v
        elseif haskey(g, ks)
            g[ks] += v
        else
            g[ks] = v
        end
    end
    return u
end

"""
    gauss_newton_step(θ, r, J; damping=1e-6) -> Vector{Float64}

Perform one damped Gauss-Newton (Levenberg-Marquardt) update:
`θ_new = θ - (J' * J + damping * I) \\ (J' * r)`.
"""
function gauss_newton_step(θ::AbstractVector{<:Real}, r::AbstractVector{<:Real},
                           J::AbstractMatrix{<:Real}; damping::Real = 1e-6)
    length(r) == size(J, 1) || throw(DimensionMismatch("residual length $(length(r)) != J rows $(size(J, 1))"))
    length(θ) == size(J, 2) || throw(DimensionMismatch("parameter length $(length(θ)) != J cols $(size(J, 2))"))
    damp = Float64(damping)
    damp >= 0.0 || throw(ArgumentError("damping must be non-negative"))
    JT = transpose(J)
    H = Matrix{Float64}(JT * J)
    @inbounds for i in eachindex(θ)
        H[i, i] += damp
    end
    rhs = -(JT * Vector{Float64}(r))
    δ = cholesky(Symmetric(H)) \ rhs
    return Vector{Float64}(θ) .+ δ
end

function _clamp_box!(θ::Vector{Float64}, lower, upper)
    if lower !== nothing
        @inbounds for i in eachindex(θ)
            θ[i] = max(θ[i], Float64(lower[i]))
        end
    end
    if upper !== nothing
        @inbounds for i in eachindex(θ)
            θ[i] = min(θ[i], Float64(upper[i]))
        end
    end
    return θ
end

"""
    fit_parameters(residual_and_jacobian, θ0; maxiter=50, tol=1e-10, damping=1e-6, lower=nothing, upper=nothing)

Minimize `0.5 * ||r(θ)||^2` via Levenberg-Marquardt damped Gauss-Newton steps.
`residual_and_jacobian(θ)` must return `(r::AbstractVector, J::AbstractMatrix)`.
"""
function fit_parameters(residual_and_jacobian, θ0::AbstractVector{<:Real};
                        maxiter::Integer = 50, tol::Real = 1e-10,
                        damping::Real = 1e-6, lower = nothing, upper = nothing)
    θ = _clamp_box!(Vector{Float64}(θ0), lower, upper)
    λ = Float64(damping)
    r, J = residual_and_jacobian(θ)
    rvec = Vector{Float64}(r)
    Jmat = Matrix{Float64}(J)
    loss = 0.5 * dot(rvec, rvec)
    converged = false
    iters = 0
    for it in 1:maxiter
        iters = it
        grad_norm = norm(transpose(Jmat) * rvec, Inf)
        if grad_norm <= tol || sqrt(2.0 * loss / max(1, length(rvec))) <= tol
            converged = true
            break
        end
        accepted = false
        for _ in 1:12
            θ_try = gauss_newton_step(θ, rvec, Jmat; damping = λ)
            _clamp_box!(θ_try, lower, upper)
            step_norm = norm(θ_try - θ)
            r_try, J_try = residual_and_jacobian(θ_try)
            r_try_vec = Vector{Float64}(r_try)
            loss_try = 0.5 * dot(r_try_vec, r_try_vec)
            if isfinite(loss_try) && loss_try <= loss
                θ = θ_try
                rvec = r_try_vec
                Jmat = Matrix{Float64}(J_try)
                rel_impr = abs(loss - loss_try) / max(1.0, loss)
                loss = loss_try
                λ = max(1e-12, λ * 0.3)
                accepted = true
                if step_norm <= tol || rel_impr <= tol * 1e-2
                    converged = true
                end
                break
            else
                λ = min(1e10, λ * 10.0)
            end
        end
        converged && break
        !accepted && break
    end
    return (params = θ, converged = converged, iterations = iters,
            loss = loss, residual_norm = norm(rvec))
end

"""
    fit_parameters(model::ParameterModel, param_names, θ0, samples;
                   energy_weight=1.0, force_weight=0.0, maxiter=50, tol=1e-10,
                   damping=1e-6, lower=nothing, upper=nothing, fd_eps=1e-6)

Calibrate scalar parameters `param_names` in `model` against reference
`samples`, where each sample is a NamedTuple or Tuple `(q, ctx, target_energy)`
or `(q, ctx, target_energy, target_forces)`. Energy Jacobian rows use exact
analytic parameter gradients from `parameter_gradients_graph!`.
"""
function fit_parameters(model::ParameterModel, param_names::AbstractVector{Symbol},
                        θ0::AbstractVector{<:Real}, samples;
                        energy_weight::Real = 1.0, force_weight::Real = 0.0,
                        maxiter::Integer = 50, tol::Real = 1e-10,
                        damping::Real = 1e-6, lower = nothing, upper = nothing,
                        fd_eps::Real = 1e-6)
    length(param_names) == length(θ0) ||
        throw(ArgumentError("param_names length must match θ0 length"))
    ew = sqrt(Float64(energy_weight))
    fw = sqrt(Float64(force_weight))
    p = length(param_names)
    eps_fd = Float64(fd_eps)

    function eval_rj(θ::AbstractVector{Float64})
        pdict = Dict{Symbol,Any}(param_names[k] => θ[k] for k in 1:p)
        graph = build_graph(model, pdict)
        r_list = Float64[]
        J_rows = Vector{Float64}[]
        path_grads = Dict{String,Any}()
        for samp in samples
            q = samp isa NamedTuple ? samp.q : samp[1]
            ctx = samp isa NamedTuple ? samp.ctx : samp[2]
            U_ref = samp isa NamedTuple ? samp.energy : samp[3]
            F_ref = samp isa NamedTuple ? get(samp, :forces, nothing) : (length(samp) >= 4 ? samp[4] : nothing)
            if ew > 0.0
                U = parameter_gradients_graph!(path_grads, graph, q, ctx)
                pulled = pullback_gradients(model, path_grads, pdict)
                push!(r_list, ew * (U - Float64(U_ref)))
                row = Float64[ew * Float64(pulled[param_names[k]]) for k in 1:p]
                push!(J_rows, row)
            end
            if fw > 0.0 && F_ref !== nothing
                F0 = zeros(Float64, 3, ctx.N)
                evaluate_graph!(F0, graph, q, ctx)
                n_f = 3 * ctx.N
                base_idx = length(r_list)
                for idx in 1:n_f
                    push!(r_list, fw * (F0[idx] - Float64(F_ref[idx])))
                    push!(J_rows, zeros(Float64, p))
                end
                Fp = zeros(Float64, 3, ctx.N)
                Fm = zeros(Float64, 3, ctx.N)
                for k in 1:p
                    θp = copy(θ); θp[k] += eps_fd
                    θm = copy(θ); θm[k] -= eps_fd
                    gp = build_graph(model, Dict{Symbol,Any}(param_names[j] => θp[j] for j in 1:p))
                    gm = build_graph(model, Dict{Symbol,Any}(param_names[j] => θm[j] for j in 1:p))
                    evaluate_graph!(Fp, gp, q, ctx)
                    evaluate_graph!(Fm, gm, q, ctx)
                    inv2h = fw / (2.0 * eps_fd)
                    @inbounds for idx in 1:n_f
                        J_rows[base_idx + idx][k] = (Fp[idx] - Fm[idx]) * inv2h
                    end
                end
            end
        end
        m = length(r_list)
        Jmat = Matrix{Float64}(undef, m, p)
        @inbounds for i in 1:m, k in 1:p
            Jmat[i, k] = J_rows[i][k]
        end
        return r_list, Jmat
    end

    res = fit_parameters(eval_rj, θ0; maxiter = maxiter, tol = tol,
                         damping = damping, lower = lower, upper = upper)
    pdict = Dict{Symbol,Any}(param_names[k] => res.params[k] for k in 1:p)
    return (params = res.params, converged = res.converged,
            iterations = res.iterations, loss = res.loss,
            residual_norm = res.residual_norm,
            graph = build_graph(model, pdict))
end

# ---------------------------------------------------------------------------
# Streaming fixed-cell Velocity Verlet (`GraphFrame`, `simulate_graph`)
# ---------------------------------------------------------------------------

"""
    GraphFrame

Detached trajectory snapshot emitted by `simulate_graph`. Coordinates, momenta,
and forces are fresh copies independent of integrator scratch buffers.
"""
struct GraphFrame
    step::Int
    time::Float64
    q::Matrix{Float64}
    p::Matrix{Float64}
    potential_energy::Float64
    kinetic_energy::Float64
    total_energy::Float64
    forces::Matrix{Float64}
    terms::Dict{Symbol,Float64}
end

@inline function _kinetic_energy(p::Matrix{Float64}, masses::Vector{Float64})
    ke = 0.0
    @inbounds for j in axes(p, 2)
        invm = 0.5 / masses[j]
        px = p[1, j]; py = p[2, j]; pz = p[3, j]
        ke += invm * (px * px + py * py + pz * pz)
    end
    return ke
end

@inline function _apply_thermostat!(thermostat, q::Matrix{Float64}, p::Matrix{Float64},
                                    masses::Vector{Float64}, dt::Float64, rng::AbstractRNG)
    thermostat === nothing && return nothing
    if hasproperty(thermostat, :apply!)
        getproperty(thermostat, :apply!)(q, p, masses, dt, rng)
    else
        apply!(thermostat, q, p, masses, dt, rng)
    end
    return nothing
end

@inline function _observe_monitor!(monitor, step::Int, time::Float64,
                                   q::Matrix{Float64}, p::Matrix{Float64},
                                   F::Matrix{Float64}, U::Float64,
                                   masses::Vector{Float64}, dt::Float64,
                                   graph::InteractionGraph, ctx::Factors.Context)
    monitor === nothing && return nothing
    if hasproperty(monitor, :observe!)
        getproperty(monitor, :observe!)(step, time, q, p, F, U, masses, dt, graph, ctx)
    else
        observe!(monitor, step, time, q, p, F, U, masses, dt, graph, ctx)
    end
    return nothing
end

function _project_pos!(q_trial::Matrix{Float64}, q_prev::Matrix{Float64},
                       p::Matrix{Float64}, masses::Vector{Float64},
                       dt::Float64, constraints)
    constraints === nothing && return nothing
    q_unproj = copy(q_trial)
    if constraints isa Constraints.CoupledConstraintSet
        Constraints.project_positions!(q_trial, masses, constraints)
    elseif hasproperty(constraints, :project_positions!)
        getproperty(constraints, :project_positions!)(q_trial, q_prev, masses, dt)
    else
        Constraints.project_positions!(q_trial, masses, constraints)
    end
    @inbounds for j in axes(p, 2)
        m_dt = masses[j] / dt
        for a in 1:3
            p[a, j] += (q_trial[a, j] - q_unproj[a, j]) * m_dt
        end
    end
    return nothing
end

function _project_vel!(q::Matrix{Float64}, p::Matrix{Float64},
                       masses::Vector{Float64}, constraints)
    constraints === nothing && return nothing
    if constraints isa Constraints.CoupledConstraintSet
        Constraints.project_velocities!(q, p, masses, constraints)
    elseif hasproperty(constraints, :project_velocities!)
        getproperty(constraints, :project_velocities!)(q, p, masses)
    else
        Constraints.project_velocities!(q, p, masses, constraints)
    end
    return nothing
end

function _normalize_movable(movable, N::Int)
    free = trues(3, N)
    movable === nothing && return free
    if movable isa AbstractVector{Bool}
        length(movable) == N || throw(ArgumentError("movable vector length $(length(movable)) != $N"))
        @inbounds for j in 1:N
            v = movable[j]
            free[1, j] = v; free[2, j] = v; free[3, j] = v
        end
    elseif movable isa AbstractMatrix{Bool}
        size(movable) == (3, N) || throw(ArgumentError("movable matrix shape $(size(movable)) != (3, $N)"))
        copyto!(free, movable)
    else
        throw(ArgumentError("movable must be nothing, AbstractVector{Bool}(N), or AbstractMatrix{Bool}(3, N)"))
    end
    return free
end

"""
    simulate_graph(graph, q0, p0, masses, dt, steps;
                   ctx, movable=nothing, thermostat=nothing, constraints=nothing,
                   shadow_monitor=nothing, stride=1, callback=nothing,
                   rng=Random.default_rng(), cache=nothing) -> Vector{GraphFrame}

Run fixed-cell Velocity Verlet (with optional OBABO thermostat half-steps,
RATTLE holonomic constraints, frozen-DOF `movable` mask, and `shadow_monitor`),
streaming `GraphFrame` snapshots with detached `copy(q)` and `copy(p)`.
"""
function simulate_graph(graph::InteractionGraph,
                        q0::AbstractMatrix{<:Real},
                        p0::AbstractMatrix{<:Real},
                        masses::AbstractVector{<:Real},
                        dt::Real,
                        steps::Integer;
                        ctx::Factors.Context,
                        movable = nothing,
                        thermostat = nothing,
                        constraints = nothing,
                        shadow_monitor = nothing,
                        stride::Integer = 1,
                        callback = nothing,
                        rng::AbstractRNG = Random.default_rng(),
                        cache::Union{Nothing,TileGraphCache} = nothing)
    q = Matrix{Float64}(q0)
    p = Matrix{Float64}(p0)
    m = Vector{Float64}(masses)
    dt_f = Float64(dt)
    _validate_q_ctx(q, ctx)
    size(p) == size(q) || throw(Types.InvalidState("p0 shape $(size(p)) != $(size(q))"))
    all(isfinite, p) || throw(Types.InvalidState("p0 contains non-finite momenta"))
    length(m) == ctx.N || throw(Types.InvalidState("masses length $(length(m)) != $(ctx.N)"))
    all(x -> isfinite(x) && x > 0.0, m) || throw(Types.InvalidState("masses must be finite and positive"))
    (isfinite(dt_f) && dt_f > 0.0) || throw(ArgumentError("dt must be finite and positive"))
    steps >= 0 || throw(ArgumentError("steps must be >= 0"))
    stride >= 1 || throw(ArgumentError("stride must be >= 1"))

    free = _normalize_movable(movable, ctx.N)
    if (thermostat !== nothing || constraints !== nothing) && !all(free)
        throw(ArgumentError("thermostat and constraints require all coordinates to be movable"))
    end
    @inbounds for j in 1:ctx.N, a in 1:3
        free[a, j] || (p[a, j] = 0.0)
    end

    if constraints isa Constraints.CoupledConstraintSet
        res = maximum(abs, Constraints.constraint_residuals(constraints, q, ctx.box))
        res <= 1e-9 || throw(ArgumentError("initial positions violate constraints (max residual $res)"))
        _project_vel!(q, p, m, constraints)
    elseif constraints !== nothing
        _project_vel!(q, p, m, constraints)
    end

    cache !== nothing && refresh_graph_cache!(cache, q, ctx.box)
    F = zeros(Float64, 3, ctx.N)
    terms = Dict{Symbol,Float64}()
    U = evaluate_graph!(F, graph, q, ctx; terms = terms)
    ke = _kinetic_energy(p, m)
    _observe_monitor!(shadow_monitor, 0, 0.0, q, p, F, U, m, dt_f, graph, ctx)

    frames = GraphFrame[]
    frame0 = GraphFrame(0, 0.0, copy(q), copy(p), U, ke, U + ke, copy(F), copy(terms))
    push!(frames, frame0)
    callback !== nothing && callback(frame0)

    q_trial = similar(q)
    half_dt = 0.5 * dt_f
    for step in 1:Int(steps)
        if thermostat !== nothing
            _apply_thermostat!(thermostat, q, p, m, half_dt, rng)
            _project_vel!(q, p, m, constraints)
        end

        @inbounds for j in 1:ctx.N
            invm = 1.0 / m[j]
            for a in 1:3
                if free[a, j]
                    p[a, j] += half_dt * F[a, j]
                    q_trial[a, j] = q[a, j] + dt_f * p[a, j] * invm
                else
                    q_trial[a, j] = q[a, j]
                end
            end
        end

        _project_pos!(q_trial, q, p, m, dt_f, constraints)
        copyto!(q, q_trial)

        cache !== nothing && refresh_graph_cache!(cache, q, ctx.box)
        U = evaluate_graph!(F, graph, q, ctx; terms = terms)

        @inbounds for j in 1:ctx.N, a in 1:3
            free[a, j] && (p[a, j] += half_dt * F[a, j])
        end
        _project_vel!(q, p, m, constraints)

        if thermostat !== nothing
            _apply_thermostat!(thermostat, q, p, m, half_dt, rng)
            _project_vel!(q, p, m, constraints)
        end

        ke = _kinetic_energy(p, m)
        t_now = step * dt_f
        _observe_monitor!(shadow_monitor, step, t_now, q, p, F, U, m, dt_f, graph, ctx)

        if step % stride == 0 || step == steps
            fr = GraphFrame(step, t_now, copy(q), copy(p), U, ke, U + ke, copy(F), copy(terms))
            push!(frames, fr)
            callback !== nothing && callback(fr)
        end
    end
    return frames
end

end # module InteractionGraph
