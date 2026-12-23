"""
GroupSummary — Exact and certified multipole group-summary factors for Biology MM.

Implements:
1. `WeightedBipartiteHarmonicFactor <: Factors.AbstractFactor`:
   Exact O(n + m) weighted centroid/residual factorization of the O(n * m)
   complete-bipartite weighted harmonic sum
       U = (k / 2) ∑_{i∈A} ∑_{j∈B} w_i w_j ‖q_i - q_j‖²
   matching Lean 4 `MultiGroup.lean` / `Harmonic.lean` identities with exact
   per-atom force expansion, zero total force, and exact fixed-fractional box
   derivative `accumulate_box_derivative!`.

2. `GroupSummaryFarFieldFactor <: Factors.AbstractFactor`:
   Morton Z-order tiled multipole group-summary Coulomb evaluator with:
   - `Neighbors.morton_order` spatial partitioning into tiles of size `group_size`
   - Exact direct near-field evaluation when `A == B` or `(R_A + R_B) >= θ * r`
     (or when a periodic pair lies near a minimum-image Voronoi boundary)
   - Exact far-field monopole + dipole + quadrupole interaction energy `U_far(A, B)`
   - Exact analytical chain-rule derivatives w.r.t. `(Q_A, D_A, Θ_A, c_A)`
     expanded back to distinct per-atom forces `F_i = -∂U_far/∂r_i`
   - Rigorous analytical truncation error certificate via Legendre multipole bounds
     in `evaluate_with_certificate!(F, f, q, ctx) -> (U, error_bound, n_near_pairs, n_far_pairs)`
   - Exact fixed-fractional box derivative `accumulate_box_derivative!` for
     non-switching configurations (explicitly refusing near/far switching boundaries).
"""
module GroupSummary

using LinearAlgebra

if isdefined(parentmodule(@__MODULE__), :Types)
    using ..Types
    using ..Factors
    using ..Neighbors
    const _HAS_RESOLVED = isdefined(parentmodule(@__MODULE__), :ResolvedSystem)
    if _HAS_RESOLVED
        import ..ResolvedSystem
    end
elseif isdefined(parentmodule(@__MODULE__), :FoundationCore)
    using ..FoundationCore.Types
    using ..FoundationCore.Factors
    using ..FoundationCore.Neighbors
    const _HAS_RESOLVED = isdefined(parentmodule(@__MODULE__).FoundationCore, :ResolvedSystem)
    if _HAS_RESOLVED
        import ..FoundationCore.ResolvedSystem
    end
else
    using FoundationCore
    using FoundationCore.Types
    using FoundationCore.Factors
    using FoundationCore.Neighbors
    import FoundationCore.ResolvedSystem
    const _HAS_RESOLVED = true
end

export WeightedBipartiteHarmonicFactor,
       GroupSummaryFarFieldFactor,
       evaluate_with_certificate!,
       accumulate_box_derivative!

# ---------------------------------------------------------------------------
# Box-derivative helper (fixed-fractional coordinates s = H^{-1} q)
# ---------------------------------------------------------------------------

@inline function _frac_vec(box::Types.OrthorhombicBox, x::Float64, y::Float64, z::Float64)
    L = box.L
    return (x / L[1], y / L[2], z / L[3])
end

@inline function _frac_vec(box::Types.TriclinicBox, x::Float64, y::Float64, z::Float64)
    Hinv = box.Hinv
    return (
        Hinv[1, 1] * x + Hinv[1, 2] * y + Hinv[1, 3] * z,
        Hinv[2, 1] * x + Hinv[2, 2] * y + Hinv[2, 3] * z,
        Hinv[3, 1] * x + Hinv[3, 2] * y + Hinv[3, 3] * z,
    )
end

@inline function _outer_add!(G::AbstractMatrix{Float64}, c::Float64,
                            ax::Float64, ay::Float64, az::Float64,
                            bx::Float64, by::Float64, bz::Float64)
    @inbounds begin
        G[1, 1] += c * ax * bx; G[1, 2] += c * ax * by; G[1, 3] += c * ax * bz
        G[2, 1] += c * ay * bx; G[2, 2] += c * ay * by; G[2, 3] += c * ay * bz
        G[3, 1] += c * az * bx; G[3, 2] += c * az * by; G[3, 3] += c * az * bz
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 1. WeightedBipartiteHarmonicFactor
# ---------------------------------------------------------------------------

"""
    WeightedBipartiteHarmonicFactor(idx_A, idx_B, w_A, w_B, k)

Exact O(n + m) weighted bipartite harmonic interaction:
    U = (k / 2) ∑_{i∈A} ∑_{j∈B} w_i w_j ‖q_i - q_j‖²
      = (k / 2) [ W_A W_B ‖a - b‖² + W_B R_A + W_A R_B ],

where `W_A = ∑ w_i`, `M_A = ∑ w_i q_i`, `a = M_A / W_A`, `R_A = ∑ w_i ‖q_i - a‖²`
(and symmetrically for `B`), with exact per-atom forces
    F_i = -k w_i (W_B q_i - M_B)   (i ∈ A),
    F_j = -k w_j (W_A q_j - M_A)   (j ∈ B).
"""
struct WeightedBipartiteHarmonicFactor <: Factors.AbstractFactor
    idx_A::Vector{Int}
    idx_B::Vector{Int}
    w_A::Vector{Float64}
    w_B::Vector{Float64}
    k::Float64

    function WeightedBipartiteHarmonicFactor(idx_A::AbstractVector{<:Integer},
                                             idx_B::AbstractVector{<:Integer},
                                             w_A::AbstractVector{<:Real},
                                             w_B::AbstractVector{<:Real},
                                             k::Real)
        iA = Int.(idx_A)
        iB = Int.(idx_B)
        wA = Float64.(w_A)
        wB = Float64.(w_B)
        kf = Float64(k)
        length(iA) == length(wA) || throw(ArgumentError("idx_A and w_A must have equal length"))
        length(iB) == length(wB) || throw(ArgumentError("idx_B and w_B must have equal length"))
        all(w -> isfinite(w) && w > 0.0, wA) || throw(ArgumentError("w_A must be finite and strictly positive"))
        all(w -> isfinite(w) && w > 0.0, wB) || throw(ArgumentError("w_B must be finite and strictly positive"))
        isfinite(kf) || throw(ArgumentError("stiffness k must be finite"))
        all(>=(1), iA) || throw(ArgumentError("idx_A indices must be >= 1"))
        all(>=(1), iB) || throw(ArgumentError("idx_B indices must be >= 1"))
        new(iA, iB, wA, wB, kf)
    end
end

Factors.factor_support_size(f::WeightedBipartiteHarmonicFactor) = length(f.idx_A) + length(f.idx_B)
Factors.read_support(f::WeightedBipartiteHarmonicFactor) = Tuple(vcat(f.idx_A, f.idx_B))
Factors.is_local(::WeightedBipartiteHarmonicFactor) = false
Factors.force_consistent(::WeightedBipartiteHarmonicFactor) = true

function _weighted_group_moments(idx::Vector{Int}, w::Vector{Float64}, q::AbstractMatrix{Float64})
    W = 0.0
    mx = 0.0; my = 0.0; mz = 0.0
    @inbounds for p in eachindex(idx)
        i = idx[p]
        wi = w[p]
        W += wi
        mx += wi * q[1, i]
        my += wi * q[2, i]
        mz += wi * q[3, i]
    end
    invW = 1.0 / W
    cx = mx * invW; cy = my * invW; cz = mz * invW
    R = 0.0
    @inbounds for p in eachindex(idx)
        i = idx[p]
        dx = q[1, i] - cx
        dy = q[2, i] - cy
        dz = q[3, i] - cz
        R += w[p] * (dx * dx + dy * dy + dz * dz)
    end
    return W, mx, my, mz, cx, cy, cz, R
end

function Factors.evaluate!(F::AbstractMatrix{Float64},
                           f::WeightedBipartiteHarmonicFactor,
                           q::AbstractMatrix{Float64},
                           ctx::Factors.Context)
    (isempty(f.idx_A) || isempty(f.idx_B)) && return 0.0
    size(q, 1) == 3 || throw(ArgumentError("q must be 3 x N"))
    size(F) == size(q) || throw(ArgumentError("F shape $(size(F)) must match q shape $(size(q))"))

    WA, MAx, MAy, MAz, ax, ay, az, RA = _weighted_group_moments(f.idx_A, f.w_A, q)
    WB, MBx, MBy, MBz, bx, by, bz, RB = _weighted_group_moments(f.idx_B, f.w_B, q)

    dabx = ax - bx; daby = ay - by; dabz = az - bz
    ab2 = dabx * dabx + daby * daby + dabz * dabz
    k = f.k
    U = 0.5 * k * (WA * WB * ab2 + WB * RA + WA * RB)

    @inbounds for p in eachindex(f.idx_A)
        i = f.idx_A[p]
        c = -k * f.w_A[p]
        F[1, i] += c * (WB * q[1, i] - MBx)
        F[2, i] += c * (WB * q[2, i] - MBy)
        F[3, i] += c * (WB * q[3, i] - MBz)
    end
    @inbounds for p in eachindex(f.idx_B)
        j = f.idx_B[p]
        c = -k * f.w_B[p]
        F[1, j] += c * (WA * q[1, j] - MAx)
        F[2, j] += c * (WA * q[2, j] - MAy)
        F[3, j] += c * (WA * q[3, j] - MAz)
    end
    return U
end

"""
    accumulate_box_derivative!(G, f::WeightedBipartiteHarmonicFactor, q, ctx) -> G

Accumulate the exact fixed-fractional box derivative `G[a, b] += ∂U/∂h[a, b]|_s`.
For `NoBox`, `G` is unchanged (zero contribution).
"""
function accumulate_box_derivative!(G::AbstractMatrix{Float64},
                                    f::WeightedBipartiteHarmonicFactor,
                                    q::AbstractMatrix{Float64},
                                    ctx::Factors.Context)
    size(G) == (3, 3) || throw(ArgumentError("G must be 3 x 3"))
    (isempty(f.idx_A) || isempty(f.idx_B) || ctx.box isa Types.NoBox) && return G
    (ctx.box isa Types.OrthorhombicBox || ctx.box isa Types.TriclinicBox) ||
        throw(Types.UnsupportedGeometry("unsupported box type $(typeof(ctx.box))"))

    WA, MAx, MAy, MAz, _, _, _, _ = _weighted_group_moments(f.idx_A, f.w_A, q)
    WB, MBx, MBy, MBz, _, _, _, _ = _weighted_group_moments(f.idx_B, f.w_B, q)
    k = f.k
    box = ctx.box

    @inbounds for p in eachindex(f.idx_A)
        i = f.idx_A[p]
        qx = q[1, i]; qy = q[2, i]; qz = q[3, i]
        c = k * f.w_A[p]
        gx = c * (WB * qx - MBx)
        gy = c * (WB * qy - MBy)
        gz = c * (WB * qz - MBz)
        sx, sy, sz = _frac_vec(box, qx, qy, qz)
        _outer_add!(G, 1.0, gx, gy, gz, sx, sy, sz)
    end
    @inbounds for p in eachindex(f.idx_B)
        j = f.idx_B[p]
        qx = q[1, j]; qy = q[2, j]; qz = q[3, j]
        c = k * f.w_B[p]
        gx = c * (WA * qx - MAx)
        gy = c * (WA * qy - MAy)
        gz = c * (WA * qz - MAz)
        sx, sy, sz = _frac_vec(box, qx, qy, qz)
        _outer_add!(G, 1.0, gx, gy, gz, sx, sy, sz)
    end
    return G
end

# ---------------------------------------------------------------------------
# 2. GroupSummaryFarFieldFactor (Morton-tiled multipole + certified error bound)
# ---------------------------------------------------------------------------

@inline _canon_pair(i::Int, j::Int) = i < j ? (i, j) : (j, i)

"""
    GroupSummaryFarFieldFactor(charges; group_size=32, theta=0.35, coulomb_scale=1.0,
                               exclusions=Set{Tuple{Int,Int}}(),
                               scales=Dict{Tuple{Int,Int},Float64}(),
                               topology=nothing)

Morton-tiled monopole + dipole + quadrupole group-summary Coulomb factor with:
- Exact direct pairwise evaluation in the near-field (`A == B` or `R_A + R_B >= theta * r`)
- Exact 2nd-order multipole expansion in the far-field (`R_A + R_B < theta * r`)
- Exact analytical chain-rule gradient expanded to per-atom forces `F_i = -∂U/∂r_i`
- Certified analytical upper bound `error_bound` on `|U_summary - U_direct|` via
  Legendre multipole remainder `((R_A + R_B) / r)^3 / (1 - (R_A + R_B) / r)`.
"""
struct GroupSummaryFarFieldFactor <: Factors.AbstractFactor
    charges::Vector{Float64}
    group_size::Int
    theta::Float64
    coulomb_scale::Float64
    exclusions::Set{Tuple{Int,Int}}
    scales::Dict{Tuple{Int,Int},Float64}

    function GroupSummaryFarFieldFactor(charges::AbstractVector{<:Real};
                                        group_size::Integer = 32,
                                        theta::Real = 0.35,
                                        coulomb_scale::Real = 1.0,
                                        exclusions::Set{Tuple{Int,Int}} = Set{Tuple{Int,Int}}(),
                                        scales::Dict{Tuple{Int,Int},Float64} = Dict{Tuple{Int,Int},Float64}(),
                                        topology::Union{Nothing,Types.ChemicalTopology} = nothing)
        qvec = Float64.(charges)
        all(isfinite, qvec) || throw(ArgumentError("charges must be finite"))
        gsize = Int(group_size)
        gsize >= 1 || throw(ArgumentError("group_size must be >= 1"))
        th = Float64(theta)
        (isfinite(th) && 0.0 < th < 1.0) ||
            throw(ArgumentError("theta must satisfy 0 < theta < 1 for convergent multipole bounds, got $theta"))
        cs = Float64(coulomb_scale)
        isfinite(cs) || throw(ArgumentError("coulomb_scale must be finite"))

        excl = Set{Tuple{Int,Int}}()
        for (i, j) in exclusions
            i == j && continue
            push!(excl, _canon_pair(i, j))
        end
        sc = Dict{Tuple{Int,Int},Float64}()
        for ((i, j), v) in scales
            i == j && continue
            sc[_canon_pair(i, j)] = Float64(v)
        end
        if topology !== nothing
            for (i, j) in topology.exclusions
                i == j && continue
                push!(excl, _canon_pair(i, j))
            end
            for ((i, j), v) in topology.scales
                i == j && continue
                sc[_canon_pair(i, j)] = Float64(v[2])
            end
        end
        new(qvec, gsize, th, cs, excl, sc)
    end
end

Factors.factor_support_size(f::GroupSummaryFarFieldFactor) = length(f.charges)
Factors.read_support(f::GroupSummaryFarFieldFactor) = Tuple(1:length(f.charges))
Factors.is_local(::GroupSummaryFarFieldFactor) = false
Factors.force_consistent(::GroupSummaryFarFieldFactor) = true

@inline function _pair_coulomb_scale(f::GroupSummaryFarFieldFactor, i::Int, j::Int)::Float64
    if isempty(f.scales) && isempty(f.exclusions)
        return 1.0
    end
    key = _canon_pair(i, j)
    if !isempty(f.scales) && haskey(f.scales, key)
        return f.scales[key]
    elseif !isempty(f.exclusions) && (key in f.exclusions)
        return 0.0
    end
    return 1.0
end

# Guarantee every (i, j) ∈ A × B uses the exact same lattice shift as d_AB
@inline function _same_image_safe(::Types.NoBox, ::Types.SVector3, ::Float64)
    return true
end

@inline function _same_image_safe(box::Types.OrthorhombicBox, d_AB::Types.SVector3, Rsum::Float64)
    L = box.L
    return (abs(d_AB.x) + Rsum < 0.5 * L[1]) &&
           (abs(d_AB.y) + Rsum < 0.5 * L[2]) &&
           (abs(d_AB.z) + Rsum < 0.5 * L[3])
end

function _same_image_safe(box::Types.TriclinicBox, d_AB::Types.SVector3, Rsum::Float64)
    r = sqrt(Types.norm2(d_AB))
    # Quick sufficient ball test
    if 2.0 * (r + Rsum) < minimum(box.widths)
        return true
    end
    # Exact Voronoi margin test against neighbor lattice vectors H*n
    H = box.H
    @inbounds for nc in -1:1, nb in -1:1, na in -1:1
        (na == 0 && nb == 0 && nc == 0) && continue
        hx = H[1, 1] * na + H[1, 2] * nb + H[1, 3] * nc
        hy = H[2, 1] * na + H[2, 2] * nb + H[2, 3] * nc
        hz = H[3, 1] * na + H[3, 2] * nb + H[3, 3] * nc
        h2 = hx * hx + hy * hy + hz * hz
        hn = sqrt(h2)
        proj = d_AB.x * hx + d_AB.y * hy + d_AB.z * hz
        if 2.0 * proj + 2.0 * Rsum * hn >= h2
            return false
        end
    end
    return true
end

struct _GroupMoments
    ng::Int
    ord::Vector{Int32}
    starts::Vector{Int}
    ends::Vector{Int}
    group_of::Vector{Int}
    r_unwrapped::Matrix{Float64} # 3 x N in Morton order k = 1:N
    c::Matrix{Float64}           # 3 x ng geometric center
    a::Matrix{Float64}           # 3 x N relative displacement r - c_g in Morton order
    R::Vector{Float64}           # ng enclosing radius
    Q::Vector{Float64}           # ng total charge
    Qabs::Vector{Float64}        # ng L1 charge norm
    D::Matrix{Float64}           # 3 x ng dipole moment
    Theta::Array{Float64,3}      # 3 x 3 x ng raw quadrupole ∑ q_i a_i a_i'
end

function _build_group_moments(q::AbstractMatrix{Float64}, charges::Vector{Float64},
                              group_size::Int, box::Types.AbstractBox)
    N = size(q, 2)
    ord = Neighbors.morton_order(q, box)
    ng = cld(N, group_size)
    starts = Vector{Int}(undef, ng)
    ends = Vector{Int}(undef, ng)
    group_of = Vector{Int}(undef, N)
    r_unwrapped = Matrix{Float64}(undef, 3, N)
    c = zeros(Float64, 3, ng)
    a = Matrix{Float64}(undef, 3, N)
    R = zeros(Float64, ng)
    Q = zeros(Float64, ng)
    Qabs = zeros(Float64, ng)
    D = zeros(Float64, 3, ng)
    Theta = zeros(Float64, 3, 3, ng)

    @inbounds for g in 1:ng
        s = (g - 1) * group_size + 1
        e = min(N, g * group_size)
        starts[g] = s
        ends[g] = e
        n_g = e - s + 1

        a0 = Int(ord[s])
        x0 = q[1, a0]; y0 = q[2, a0]; z0 = q[3, a0]
        cx = 0.0; cy = 0.0; cz = 0.0
        for k in s:e
            idx = Int(ord[k])
            group_of[idx] = g
            if k == s
                rx = x0; ry = y0; rz = z0
            else
                d = Neighbors.minimum_image(box, q, idx, a0)
                rx = x0 + d.x; ry = y0 + d.y; rz = z0 + d.z
            end
            r_unwrapped[1, k] = rx
            r_unwrapped[2, k] = ry
            r_unwrapped[3, k] = rz
            cx += rx; cy += ry; cz += rz
        end
        inv_ng = 1.0 / n_g
        cx *= inv_ng; cy *= inv_ng; cz *= inv_ng
        c[1, g] = cx; c[2, g] = cy; c[3, g] = cz

        Rg = 0.0; Qg = 0.0; Qag = 0.0
        Dx = 0.0; Dy = 0.0; Dz = 0.0
        T11 = 0.0; T12 = 0.0; T13 = 0.0
        T22 = 0.0; T23 = 0.0; T33 = 0.0
        for k in s:e
            idx = Int(ord[k])
            qi = charges[idx]
            ax = r_unwrapped[1, k] - cx
            ay = r_unwrapped[2, k] - cy
            az = r_unwrapped[3, k] - cz
            a[1, k] = ax; a[2, k] = ay; a[3, k] = az
            rad = sqrt(ax * ax + ay * ay + az * az)
            rad > Rg && (Rg = rad)
            Qg += qi
            Qag += abs(qi)
            Dx += qi * ax; Dy += qi * ay; Dz += qi * az
            T11 += qi * ax * ax
            T12 += qi * ax * ay
            T13 += qi * ax * az
            T22 += qi * ay * ay
            T23 += qi * ay * az
            T33 += qi * az * az
        end
        R[g] = Rg
        Q[g] = Qg
        Qabs[g] = Qag
        D[1, g] = Dx; D[2, g] = Dy; D[3, g] = Dz
        Theta[1, 1, g] = T11; Theta[1, 2, g] = T12; Theta[1, 3, g] = T13
        Theta[2, 1, g] = T12; Theta[2, 2, g] = T22; Theta[2, 3, g] = T23
        Theta[3, 1, g] = T13; Theta[3, 2, g] = T23; Theta[3, 3, g] = T33
    end

    return _GroupMoments(ng, ord, starts, ends, group_of, r_unwrapped, c, a, R, Q, Qabs, D, Theta)
end

@inline function _eval_direct_pair!(F::AbstractMatrix{Float64},
                                    G::Union{Nothing,AbstractMatrix{Float64}},
                                    box::Types.AbstractBox,
                                    q::AbstractMatrix{Float64},
                                    i::Int, j::Int,
                                    coef_pre::Float64)
    # d = r_j - r_i (consistent with minimum_image(box, q, j, i))
    d = Neighbors.minimum_image(box, q, j, i)
    r2 = Types.norm2(d)
    r2 < 1e-24 && return Inf
    r = sqrt(r2)
    u = coef_pre / r
    # ∂u/∂r_j = -coef_pre * d / r^3; ∂u/∂r_i = +coef_pre * d / r^3
    # F_i = -∂u/∂r_i = -coef_pre * d / r^3; F_j = +coef_pre * d / r^3
    c = coef_pre / (r2 * r)
    fx = c * d.x; fy = c * d.y; fz = c * d.z
    @inbounds begin
        F[1, i] -= fx; F[2, i] -= fy; F[3, i] -= fz
        F[1, j] += fx; F[2, j] += fy; F[3, j] += fz
    end
    if G !== nothing && !(box isa Types.NoBox)
        # u depends on d = h w; ∂u/∂h = (∂u/∂d) w' = (-c * d) w'
        wx, wy, wz = _frac_vec(box, d.x, d.y, d.z)
        _outer_add!(G, -c, d.x, d.y, d.z, wx, wy, wz)
    end
    return u
end

function _eval_far_pair!(g_c::Matrix{Float64}, g_D::Matrix{Float64}, g_Theta::Array{Float64,3},
                         G::Union{Nothing,AbstractMatrix{Float64}},
                         box::Types.AbstractBox,
                         gm::_GroupMoments,
                         A::Int, B::Int,
                         d_AB::Types.SVector3, r2::Float64, r::Float64,
                         pre::Float64)
    Rx = d_AB.x; Ry = d_AB.y; Rz = d_AB.z
    inv_r = 1.0 / r
    inv_r2 = 1.0 / r2
    inv_r3 = inv_r * inv_r2
    inv_r5 = inv_r3 * inv_r2
    inv_r7 = inv_r5 * inv_r2

    # G^(1) = -R / r^3
    G1x = -Rx * inv_r3
    G1y = -Ry * inv_r3
    G1z = -Rz * inv_r3

    # G^(2)_{ab} = (3 R_a R_b - r^2 δ_{ab}) / r^5 (symmetric)
    G11 = (3.0 * Rx * Rx - r2) * inv_r5
    G12 = (3.0 * Rx * Ry) * inv_r5
    G13 = (3.0 * Rx * Rz) * inv_r5
    G22 = (3.0 * Ry * Ry - r2) * inv_r5
    G23 = (3.0 * Ry * Rz) * inv_r5
    G33 = (3.0 * Rz * Rz - r2) * inv_r5

    QA = gm.Q[A]; QB = gm.Q[B]
    @inbounds begin
        DAx = gm.D[1, A]; DAy = gm.D[2, A]; DAz = gm.D[3, A]
        DBx = gm.D[1, B]; DBy = gm.D[2, B]; DBz = gm.D[3, B]
    end

    # Dipole net vector vD = Q_A D_B - Q_B D_A
    vDx = QA * DBx - QB * DAx
    vDy = QA * DBy - QB * DAy
    vDz = QA * DBz - QB * DAz

    # Quadrupole/dipole contraction matrix M = 0.5*Q_A*Theta_B + 0.5*Q_B*Theta_A - D_A D_B'
    hQA = 0.5 * QA; hQB = 0.5 * QB
    @inbounds begin
        M11 = hQA * gm.Theta[1, 1, B] + hQB * gm.Theta[1, 1, A] - DAx * DBx
        M12 = hQA * gm.Theta[1, 2, B] + hQB * gm.Theta[1, 2, A] - DAx * DBy
        M13 = hQA * gm.Theta[1, 3, B] + hQB * gm.Theta[1, 3, A] - DAx * DBz
        M21 = hQA * gm.Theta[2, 1, B] + hQB * gm.Theta[2, 1, A] - DAy * DBx
        M22 = hQA * gm.Theta[2, 2, B] + hQB * gm.Theta[2, 2, A] - DAy * DBy
        M23 = hQA * gm.Theta[2, 3, B] + hQB * gm.Theta[2, 3, A] - DAy * DBz
        M31 = hQA * gm.Theta[3, 1, B] + hQB * gm.Theta[3, 1, A] - DAz * DBx
        M32 = hQA * gm.Theta[3, 2, B] + hQB * gm.Theta[3, 2, A] - DAz * DBy
        M33 = hQA * gm.Theta[3, 3, B] + hQB * gm.Theta[3, 3, A] - DAz * DBz
    end

    # Energy: u = pre * (Q_A Q_B / r + vD · G^(1) + M : G^(2))
    u_mono = QA * QB * inv_r
    u_dip  = vDx * G1x + vDy * G1y + vDz * G1z
    u_quad = M11 * G11 + M22 * G22 + M33 * G33 +
             (M12 + M21) * G12 + (M13 + M31) * G13 + (M23 + M32) * G23
    u = pre * (u_mono + u_dip + u_quad)

    # ∂(M : G^(2)) / ∂R = [3 r^2 (M R + M' R + tr(M) R) - 15 (R' M R) R] / r^7
    v1x = M11 * Rx + M12 * Ry + M13 * Rz
    v1y = M21 * Rx + M22 * Ry + M23 * Rz
    v1z = M31 * Rx + M32 * Ry + M33 * Rz
    v2x = M11 * Rx + M21 * Ry + M31 * Rz
    v2y = M12 * Rx + M22 * Ry + M32 * Rz
    v2z = M13 * Rx + M23 * Ry + M33 * Rz
    trM = M11 + M22 + M33
    qR  = Rx * v1x + Ry * v1y + Rz * v1z
    c3 = 3.0 * r2 * inv_r7
    c15 = 15.0 * qR * inv_r7
    dM_dx = c3 * (v1x + v2x + trM * Rx) - c15 * Rx
    dM_dy = c3 * (v1y + v2y + trM * Ry) - c15 * Ry
    dM_dz = c3 * (v1z + v2z + trM * Rz) - c15 * Rz

    # ∂u/∂R = pre * (Q_A Q_B G^(1) + G^(2) vD + ∂(M:G^(2))/∂R)
    gRx = pre * (QA * QB * G1x + (G11 * vDx + G12 * vDy + G13 * vDz) + dM_dx)
    gRy = pre * (QA * QB * G1y + (G12 * vDx + G22 * vDy + G23 * vDz) + dM_dy)
    gRz = pre * (QA * QB * G1z + (G13 * vDx + G23 * vDy + G33 * vDz) + dM_dz)

    @inbounds begin
        g_c[1, A] -= gRx; g_c[2, A] -= gRy; g_c[3, A] -= gRz
        g_c[1, B] += gRx; g_c[2, B] += gRy; g_c[3, B] += gRz

        # ∂u/∂D_A = pre * (-Q_B G^(1) - G^(2) D_B)
        g_D[1, A] += pre * (-QB * G1x - (G11 * DBx + G12 * DBy + G13 * DBz))
        g_D[2, A] += pre * (-QB * G1y - (G12 * DBx + G22 * DBy + G23 * DBz))
        g_D[3, A] += pre * (-QB * G1z - (G13 * DBx + G23 * DBy + G33 * DBz))

        # ∂u/∂D_B = pre * (Q_A G^(1) - G^(2) D_A)
        g_D[1, B] += pre * (QA * G1x - (G11 * DAx + G12 * DAy + G13 * DAz))
        g_D[2, B] += pre * (QA * G1y - (G12 * DAx + G22 * DAy + G23 * DAz))
        g_D[3, B] += pre * (QA * G1z - (G13 * DAx + G23 * DAy + G33 * DAz))

        # ∂u/∂Theta_A = 0.5 * pre * Q_B * G^(2), ∂u/∂Theta_B = 0.5 * pre * Q_A * G^(2)
        cA = 0.5 * pre * QB
        g_Theta[1, 1, A] += cA * G11; g_Theta[1, 2, A] += cA * G12; g_Theta[1, 3, A] += cA * G13
        g_Theta[2, 1, A] += cA * G12; g_Theta[2, 2, A] += cA * G22; g_Theta[2, 3, A] += cA * G23
        g_Theta[3, 1, A] += cA * G13; g_Theta[3, 2, A] += cA * G23; g_Theta[3, 3, A] += cA * G33

        cB = 0.5 * pre * QA
        g_Theta[1, 1, B] += cB * G11; g_Theta[1, 2, B] += cB * G12; g_Theta[1, 3, B] += cB * G13
        g_Theta[2, 1, B] += cB * G12; g_Theta[2, 2, B] += cB * G22; g_Theta[2, 3, B] += cB * G23
        g_Theta[3, 1, B] += cB * G13; g_Theta[3, 2, B] += cB * G23; g_Theta[3, 3, B] += cB * G33
    end

    if G !== nothing && !(box isa Types.NoBox)
        wx, wy, wz = _frac_vec(box, Rx, Ry, Rz)
        _outer_add!(G, 1.0, gRx, gRy, gRz, wx, wy, wz)
    end
    return u
end

function _evaluate_core!(F::AbstractMatrix{Float64},
                         G::Union{Nothing,AbstractMatrix{Float64}},
                         f::GroupSummaryFarFieldFactor,
                         q::AbstractMatrix{Float64},
                         ctx::Factors.Context;
                         refuse_switching::Bool = false)
    N = length(f.charges)
    size(q) == (3, N) || throw(ArgumentError("q must be (3, $N), got $(size(q))"))
    size(F) == (3, N) || throw(ArgumentError("F must be (3, $N), got $(size(F))"))
    ctx.N == N || throw(ArgumentError("ctx.N=$(ctx.N) does not match factor N=$N"))
    (ctx.box isa Types.NoBox || ctx.box isa Types.OrthorhombicBox || ctx.box isa Types.TriclinicBox) ||
        throw(Types.UnsupportedGeometry("unsupported box type $(typeof(ctx.box))"))

    N <= 1 && return (0.0, 0.0, 0, 0)
    pre = ctx.units.coulomb_prefactor * f.coulomb_scale
    pre == 0.0 && return (0.0, 0.0, 0, 0)

    gm = _build_group_moments(q, f.charges, f.group_size, ctx.box)
    ng = gm.ng
    has_topo = !isempty(f.exclusions) || !isempty(f.scales)
    far_pairs = has_topo ? falses(ng, ng) : nothing

    g_c = zeros(Float64, 3, ng)
    g_D = zeros(Float64, 3, ng)
    g_Theta = zeros(Float64, 3, 3, ng)

    U = 0.0
    error_bound = 0.0
    n_near_pairs = 0
    n_far_pairs = 0

    @inbounds for A in 1:ng
        sA = gm.starts[A]; eA = gm.ends[A]
        # Self tile pair (A == B): exact near-field
        for p1 in sA:eA
            i = Int(gm.ord[p1])
            qi = f.charges[i]
            for p2 in (p1 + 1):eA
                j = Int(gm.ord[p2])
                n_near_pairs += 1
                sij = _pair_coulomb_scale(f, i, j)
                sij == 0.0 && continue
                u_ij = _eval_direct_pair!(F, G, ctx.box, q, i, j, pre * sij * qi * f.charges[j])
                !isfinite(u_ij) && return (Inf, Inf, n_near_pairs, n_far_pairs)
                U += u_ij
            end
        end

        cAx = gm.c[1, A]; cAy = gm.c[2, A]; cAz = gm.c[3, A]
        RA = gm.R[A]
        for B in (A + 1):ng
            sB = gm.starts[B]; eB = gm.ends[B]
            d_AB = Neighbors.minimum_image(ctx.box, gm.c[1, B] - cAx, gm.c[2, B] - cAy, gm.c[3, B] - cAz)
            r2 = Types.norm2(d_AB)
            r = sqrt(r2)
            Rsum = RA + gm.R[B]
            if refuse_switching && r > 1e-12 && abs(Rsum - f.theta * r) <= 1e-12 * max(r, 1.0)
                throw(Types.InvalidGeometry(
                    "GroupSummaryFarFieldFactor lies on near/far MAC switching boundary between groups $A and $B"))
            end
            is_far = (r > 1e-12) && (Rsum < f.theta * r) && _same_image_safe(ctx.box, d_AB, Rsum)

            if is_far
                far_pairs !== nothing && (far_pairs[A, B] = true; far_pairs[B, A] = true)
                n_far_pairs += (eA - sA + 1) * (eB - sB + 1)
                U += _eval_far_pair!(g_c, g_D, g_Theta, G, ctx.box, gm, A, B, d_AB, r2, r, pre)
                rho = Rsum / r
                error_bound += abs(pre) * gm.Qabs[A] * gm.Qabs[B] * (rho * rho * rho / (1.0 - rho)) / r
            else
                for p1 in sA:eA
                    i = Int(gm.ord[p1])
                    qi = f.charges[i]
                    for p2 in sB:eB
                        j = Int(gm.ord[p2])
                        n_near_pairs += 1
                        sij = _pair_coulomb_scale(f, i, j)
                        sij == 0.0 && continue
                        u_ij = _eval_direct_pair!(F, G, ctx.box, q, i, j, pre * sij * qi * f.charges[j])
                        !isfinite(u_ij) && return (Inf, Inf, n_near_pairs, n_far_pairs)
                        U += u_ij
                    end
                end
            end
        end
    end

    # Reverse-mode chain-rule expansion from group moments to per-atom forces
    # ∂U_far/∂r_i = a_bar_i + (1 / n_A) * (g_c[:, A] - ∑_{k∈A} a_bar_k)
    # where a_bar_i = q_i * g_D[:, A] + 2 * q_i * g_Theta[:, :, A] * a_i
    @inbounds for A in 1:ng
        sA = gm.starts[A]; eA = gm.ends[A]
        nA = eA - sA + 1
        inv_nA = 1.0 / nA
        gDx = g_D[1, A]; gDy = g_D[2, A]; gDz = g_D[3, A]
        t11 = g_Theta[1, 1, A]; t12 = g_Theta[1, 2, A]; t13 = g_Theta[1, 3, A]
        t22 = g_Theta[2, 2, A]; t23 = g_Theta[2, 3, A]; t33 = g_Theta[3, 3, A]

        sum_ax = 0.0; sum_ay = 0.0; sum_az = 0.0
        for k in sA:eA
            idx = Int(gm.ord[k])
            qi = f.charges[idx]
            ax = gm.a[1, k]; ay = gm.a[2, k]; az = gm.a[3, k]
            abx = qi * (gDx + 2.0 * (t11 * ax + t12 * ay + t13 * az))
            aby = qi * (gDy + 2.0 * (t12 * ax + t22 * ay + t23 * az))
            abz = qi * (gDz + 2.0 * (t13 * ax + t23 * ay + t33 * az))
            sum_ax += abx; sum_ay += aby; sum_az += abz
            F[1, idx] -= abx
            F[2, idx] -= aby
            F[3, idx] -= abz
            if G !== nothing && !(ctx.box isa Types.NoBox)
                wx, wy, wz = _frac_vec(ctx.box, ax, ay, az)
                _outer_add!(G, 1.0, abx, aby, abz, wx, wy, wz)
            end
        end

        cx_corr = (g_c[1, A] - sum_ax) * inv_nA
        cy_corr = (g_c[2, A] - sum_ay) * inv_nA
        cz_corr = (g_c[3, A] - sum_az) * inv_nA
        for k in sA:eA
            idx = Int(gm.ord[k])
            F[1, idx] -= cx_corr
            F[2, idx] -= cy_corr
            F[3, idx] -= cz_corr
        end
    end

    # Topology correction if any excluded/scaled pair spans a far-field group pair
    if far_pairs !== nothing
        # Process scales first, then exclusions not in scales
        for ((i, j), sij) in f.scales
            gA = gm.group_of[i]; gB = gm.group_of[j]
            if far_pairs[gA, gB] && sij != 1.0
                u_corr = _eval_direct_pair!(F, G, ctx.box, q, i, j, pre * (sij - 1.0) * f.charges[i] * f.charges[j])
                !isfinite(u_corr) && return (Inf, Inf, n_near_pairs, n_far_pairs)
                U += u_corr
            end
        end
        for (i, j) in f.exclusions
            haskey(f.scales, (i, j)) && continue
            gA = gm.group_of[i]; gB = gm.group_of[j]
            if far_pairs[gA, gB]
                u_corr = _eval_direct_pair!(F, G, ctx.box, q, i, j, -pre * f.charges[i] * f.charges[j])
                !isfinite(u_corr) && return (Inf, Inf, n_near_pairs, n_far_pairs)
                U += u_corr
            end
        end
    end

    return (U, error_bound, n_near_pairs, n_far_pairs)
end

"""
    evaluate_with_certificate!(F, f::GroupSummaryFarFieldFactor, q, ctx)
        -> (U, error_bound, n_near_pairs, n_far_pairs)

Evaluate `GroupSummaryFarFieldFactor`, accumulating forces into `F` (`F = -∂U/∂q`)
and returning `(U, error_bound, n_near_pairs, n_far_pairs)` where `error_bound` is a
certified analytical upper bound on `|U - U_direct|`.
"""
function evaluate_with_certificate!(F::AbstractMatrix{Float64},
                                    f::GroupSummaryFarFieldFactor,
                                    q::AbstractMatrix{Float64},
                                    ctx::Factors.Context)
    return _evaluate_core!(F, nothing, f, q, ctx; refuse_switching = false)
end

function Factors.evaluate!(F::AbstractMatrix{Float64},
                           f::GroupSummaryFarFieldFactor,
                           q::AbstractMatrix{Float64},
                           ctx::Factors.Context)
    U, _, _, _ = _evaluate_core!(F, nothing, f, q, ctx; refuse_switching = false)
    return U
end

"""
    accumulate_box_derivative!(G, f::GroupSummaryFarFieldFactor, q, ctx) -> G

Accumulate the exact fixed-fractional box derivative `G[a, b] += ∂U/∂h[a, b]|_s`
for non-switching configurations. Refuses configurations lying on a near/far
switching boundary with `Types.InvalidGeometry`.
"""
function accumulate_box_derivative!(G::AbstractMatrix{Float64},
                                    f::GroupSummaryFarFieldFactor,
                                    q::AbstractMatrix{Float64},
                                    ctx::Factors.Context)
    size(G) == (3, 3) || throw(ArgumentError("G must be 3 x 3"))
    ctx.box isa Types.NoBox && return G
    F_dummy = zeros(Float64, 3, length(f.charges))
    _evaluate_core!(F_dummy, G, f, q, ctx; refuse_switching = true)
    return G
end

# ---------------------------------------------------------------------------
# Optional ResolvedSystem integration hooks
# ---------------------------------------------------------------------------

if _HAS_RESOLVED
    ResolvedSystem.accumulate_box_derivative!(G::Matrix{Float64},
                                              f::WeightedBipartiteHarmonicFactor,
                                              q::AbstractMatrix{Float64},
                                              ctx::Factors.Context) =
        accumulate_box_derivative!(G, f, q, ctx)
    ResolvedSystem.box_derivative_support(::WeightedBipartiteHarmonicFactor) = nothing

    ResolvedSystem.accumulate_box_derivative!(G::Matrix{Float64},
                                              f::GroupSummaryFarFieldFactor,
                                              q::AbstractMatrix{Float64},
                                              ctx::Factors.Context) =
        accumulate_box_derivative!(G, f, q, ctx)
    ResolvedSystem.box_derivative_support(::GroupSummaryFarFieldFactor) = nothing
end

end # module GroupSummary
