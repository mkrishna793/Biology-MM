"""
AlchemicalPME — Neutral Quadratic Two-PME Alchemical Decoupling (`PMEIdentity.lean`),
Hamiltonian Replica Exchange (HREX), MBAR + Jackknife Leg Analysis, Cycle Closure,
Analytical Boresch Restraint Release, and Two-Leg Binding Free Energy Cycles.

Built directly on native Julia `PME.jl` (`PMEPlan` / `pme_energy_forces!`) and
`Alchemical.jl` (`estimate_mbar`).

Units: `kJ/mol`, `nm`, `ps`, `Da`, `e`.
"""
module AlchemicalPME

using LinearAlgebra
using Random
using Statistics

const _PARENT = parentmodule(@__MODULE__)
if isdefined(_PARENT, :Types) && isdefined(_PARENT, :PME) && isdefined(_PARENT, :Alchemical)
    using ..Types
    using ..PME
    using ..Alchemical
elseif isdefined(_PARENT, :FoundationCore)
    using ..FoundationCore: Types, PME, Alchemical
else
    error("AlchemicalPME must be included inside FoundationCore or after `using FoundationCore`.")
end

export NeutralPMEPath, energy, energy_and_forces!, energy_and_forces, reduced_potential,
       ReplicaTrace, run_hrex,
       LegEstimate, analyze_leg,
       ClosureResult, check_cycle_closure,
       boresch_restraint_release,
       LegProtocol, CycleResult, run_binding_cycle

const _R_KJ_MOL_K = 0.00831446261815324      # kJ / (mol · K)
const _DEFAULT_COULOMB = 138.93545764438198  # kJ·nm / (mol·e²)
const _V0_STANDARD_NM3 = 1.66053906660       # 1 M standard state volume (nm³)

# ==============================================================================
# 1. NeutralPMEPath (Exact Quadratic Two-PME Decoupling)
# ==============================================================================

"""
    NeutralPMEPath(ligand_indices, charges, sigma, epsilon, box;
                   temperature_k=300.0, alpha, rcut, grid=nothing, order=4,
                   prefactor=138.93545764438198, corrections=PME.PairCorrections(),
                   lj_scales=Dict{Tuple{Int,Int},Float64}())

Alchemical decoupling path for a neutral ligand subset in a neutral environment:
- `λ ∈ [0, 0.5]`: `c = 1 - 2λ` linearly scales cross electrostatics via the exact
  quadratic two-PME identity `U_PME(q_env + c q_lig) + U_PME(√(1 - c²) q_lig)`
  while keeping LJ fully coupled (`w = 1`).
- `λ ∈ [0.5, 1.0]`: `w = 2 - 2λ` decouples soft-core cross-LJ
  `4 ε w z (z - 1)` with `z = σ⁶ / (r⁶ + 0.5 (1 - w)² σ⁶)` while preserving
  intragroup PME and intragroup LJ terms intact.
"""
mutable struct NeutralPMEPath{PL_FULL<:PME.PMEPlan, PL_ENV<:PME.PMEPlan, PL_LIG<:PME.PMEPlan}
    N::Int
    ligand_indices::Vector{Int}
    env_indices::Vector{Int}
    is_ligand::BitVector
    charges::Vector{Float64}
    sigma::Vector{Float64}
    epsilon::Vector{Float64}
    temperature_k::Float64
    rt::Float64
    rcut::Float64
    box::Union{Types.OrthorhombicBox,Types.TriclinicBox}
    plan_full::PL_FULL
    plan_env::PL_ENV
    plan_lig::PL_LIG
    corr_full::PME.PairCorrections
    corr_env::PME.PairCorrections
    corr_lig::PME.PairCorrections
    lj_scales::Dict{Tuple{Int,Int},Float64}
    # Reusable scratch buffers
    q_env_buf::Matrix{Float64}
    q_lig_buf::Matrix{Float64}
    chg1_buf::Vector{Float64}
    chg_env_buf::Vector{Float64}
    chg_lig_buf::Vector{Float64}
    F_env_buf::Matrix{Float64}
    F_lig_buf::Matrix{Float64}
end

function _normalize_pme_box(box::Types.OrthorhombicBox)
    return box
end

function _normalize_pme_box(box::Types.TriclinicBox)
    return box
end

function _normalize_pme_box(box::AbstractMatrix{<:Real})
    return Types.TriclinicBox(box)
end

function _normalize_pme_box(box::Union{NTuple{3,<:Real},AbstractVector{<:Real}})
    return Types.OrthorhombicBox(Float64.(collect(box)))
end

function NeutralPMEPath(ligand_indices::AbstractVector{<:Integer},
                        charges::AbstractVector{<:Real},
                        sigma::AbstractVector{<:Real},
                        epsilon::AbstractVector{<:Real},
                        box;
                        temperature_k::Real = 300.0,
                        alpha::Real,
                        rcut::Real,
                        grid = nothing,
                        order::Integer = 4,
                        prefactor::Real = _DEFAULT_COULOMB,
                        corrections::PME.PairCorrections = PME.PairCorrections(),
                        lj_scales::AbstractDict{Tuple{Int,Int},<:Real} = Dict{Tuple{Int,Int},Float64}())
    N = length(charges)
    N >= 2 || throw(ArgumentError("require at least 2 particles, got $N"))
    length(sigma) == N && length(epsilon) == N ||
        throw(DimensionMismatch("charges, sigma, and epsilon must have length $N"))
    all(isfinite, charges) && all(s -> isfinite(s) && s >= 0.0, sigma) &&
        all(e -> isfinite(e) && e >= 0.0, epsilon) ||
        throw(ArgumentError("charges must be finite and sigma/epsilon finite and non-negative"))

    T_f = Float64(temperature_k)
    (isfinite(T_f) && T_f > 0.0) || throw(ArgumentError("temperature_k must be positive and finite"))
    rt = _R_KJ_MOL_K * T_f

    lig = Int.(collect(ligand_indices))
    !isempty(lig) && length(lig) < N ||
        throw(ArgumentError("ligand_indices must be a non-empty strict subset of 1:$N"))
    is_lig = falses(N)
    for idx in lig
        1 <= idx <= N || throw(BoundsError("ligand index $idx out of 1:$N"))
        is_lig[idx] && throw(ArgumentError("duplicate ligand index $idx"))
        is_lig[idx] = true
    end
    lig_sorted = sort(lig)
    env_sorted = [i for i in 1:N if !is_lig[i]]

    chg = Float64.(charges)
    q_lig_sum = sum(chg[i] for i in lig_sorted)
    q_env_sum = sum(chg[i] for i in env_sorted)
    (abs(q_lig_sum) < 1e-8 && abs(q_env_sum) < 1e-8) ||
        throw(ArgumentError("each group (ligand and environment) must be net-neutral; got sums ($q_lig_sum, $q_env_sum)"))

    pbox = _normalize_pme_box(box)

    # Partition pair corrections and validate no cross-group exceptions
    lig_local = Dict(g => idx for (idx, g) in enumerate(lig_sorted))
    env_local = Dict(g => idx for (idx, g) in enumerate(env_sorted))

    exc_env = Tuple{Int,Int}[]; scl_env = Tuple{Int,Int,Float64}[]
    exc_lig = Tuple{Int,Int}[]; scl_lig = Tuple{Int,Int,Float64}[]
    for ((i, j), w) in corrections.weights
        1 <= i <= N && 1 <= j <= N || throw(BoundsError("correction ($i, $j) out of 1:$N"))
        is_lig[i] == is_lig[j] ||
            throw(ArgumentError("cross-group exception ($i, $j) cannot be decoupled"))
        if is_lig[i]
            li, lj = lig_local[i], lig_local[j]
            w == 0.0 ? push!(exc_lig, (li, lj)) : push!(scl_lig, (li, lj, w))
        else
            ei, ej = env_local[i], env_local[j]
            w == 0.0 ? push!(exc_env, (ei, ej)) : push!(scl_env, (ei, ej, w))
        end
    end
    corr_env = PME.PairCorrections(; excluded = exc_env, scaled = scl_env)
    corr_lig = PME.PairCorrections(; excluded = exc_lig, scaled = scl_lig)

    clean_lj_scales = Dict{Tuple{Int,Int},Float64}()
    for ((i, j), s) in lj_scales
        (1 <= i <= N && 1 <= j <= N && i != j) ||
            throw(ArgumentError("invalid LJ scale pair ($i, $j)"))
        is_lig[i] == is_lig[j] ||
            throw(ArgumentError("cross-group LJ exception ($i, $j) cannot be decoupled"))
        sf = Float64(s)
        (isfinite(sf) && sf >= 0.0) || throw(ArgumentError("LJ scale must be finite and non-negative"))
        a, b = min(i, j), max(i, j)
        clean_lj_scales[(a, b)] = sf
    end

    N_env = length(env_sorted)
    N_lig = length(lig_sorted)
    box_arg = pbox isa Types.OrthorhombicBox ? collect(pbox.L) : pbox
    plan_full = PME.PMEPlan(zeros(Float64, 3, N), box_arg;
                            alpha = alpha, rcut = rcut, grid = grid, order = order, prefactor = prefactor)
    plan_env = PME.PMEPlan(zeros(Float64, 3, N_env), box_arg;
                           alpha = alpha, rcut = rcut, grid = plan_full.dims, order = order, prefactor = prefactor)
    plan_lig = PME.PMEPlan(zeros(Float64, 3, N_lig), box_arg;
                           alpha = alpha, rcut = rcut, grid = plan_full.dims, order = order, prefactor = prefactor)

    return NeutralPMEPath(
        N, lig_sorted, env_sorted, is_lig, chg, Float64.(sigma), Float64.(epsilon),
        T_f, rt, Float64(rcut), pbox, plan_full, plan_env, plan_lig,
        corrections, corr_env, corr_lig, clean_lj_scales,
        zeros(Float64, 3, N_env), zeros(Float64, 3, N_lig),
        zeros(Float64, N), zeros(Float64, N_env), zeros(Float64, N_lig),
        zeros(Float64, 3, N_env), zeros(Float64, 3, N_lig)
    )
end

function NeutralPMEPath(q::AbstractMatrix{<:Real},
                        ligand_indices::AbstractVector{<:Integer},
                        charges::AbstractVector{<:Real},
                        sigma::AbstractVector{<:Real},
                        epsilon::AbstractVector{<:Real},
                        box;
                        kwargs...)
    size(q, 1) == 3 && size(q, 2) == length(charges) ||
        throw(DimensionMismatch("q must be 3 × $(length(charges))"))
    return NeutralPMEPath(ligand_indices, charges, sigma, epsilon, box; kwargs...)
end

function _lj_pair_energy_forces!(F::Union{Nothing,AbstractMatrix{Float64}},
                                 path::NeutralPMEPath,
                                 q::AbstractMatrix{Float64},
                                 w_cross::Float64)::Float64
    N = path.N
    rc2 = path.rcut * path.rcut
    box = path.box
    sig = path.sigma
    eps = path.epsilon
    is_lig = path.is_ligand
    lj_scales = path.lj_scales
    u_lj = 0.0
    soft_alpha_term = 0.5 * (1.0 - w_cross)^2

    @inbounds for i in 1:(N - 1)
        ei = eps[i]
        ei == 0.0 && continue
        si = sig[i]
        li = is_lig[i]
        for j in (i + 1):N
            ej = eps[j]
            ej == 0.0 && continue
            cross = (li != is_lig[j])
            if cross && w_cross == 0.0
                continue
            end
            scale = cross ? w_cross : (isempty(lj_scales) ? 1.0 : get(lj_scales, (i, j), 1.0))
            scale == 0.0 && continue

            d = Types.unwrap_displacement(box, q, i, j)
            r2 = Types.norm2(d)
            r2 >= rc2 && continue

            sig_ij = 0.5 * (si + sig[j])
            sig_ij == 0.0 && continue
            eps_ij = sqrt(ei * ej)

            s2 = sig_ij * sig_ij
            s6 = s2 * s2 * s2
            r4 = r2 * r2
            r6 = r4 * r2

            if cross && w_cross < 1.0
                den = r6 + soft_alpha_term * s6
                z = s6 / den
                u_lj += 4.0 * eps_ij * w_cross * z * (z - 1.0)
                if F !== nothing && r2 > 0.0
                    c = 24.0 * eps_ij * w_cross * (2.0 * z - 1.0) * r4 * s6 / (den * den)
                    fx = c * d.x; fy = c * d.y; fz = c * d.z
                    F[1, i] += fx; F[2, i] += fy; F[3, i] += fz
                    F[1, j] -= fx; F[2, j] -= fy; F[3, j] -= fz
                end
            else
                r2 > 0.0 || throw(ArgumentError("coincident LJ sites ($i, $j) are singular"))
                inv_r2 = 1.0 / r2
                sr2 = s2 * inv_r2
                sr6 = sr2 * sr2 * sr2
                u_lj += 4.0 * eps_ij * scale * sr6 * (sr6 - 1.0)
                if F !== nothing
                    c = 24.0 * eps_ij * scale * sr6 * (2.0 * sr6 - 1.0) * inv_r2
                    fx = c * d.x; fy = c * d.y; fz = c * d.z
                    F[1, i] += fx; F[2, i] += fy; F[3, i] += fz
                    F[1, j] -= fx; F[2, j] -= fy; F[3, j] -= fz
                end
            end
        end
    end
    return u_lj
end

function _eval_path!(F::Union{Nothing,AbstractMatrix{Float64}},
                     path::NeutralPMEPath,
                     q::AbstractMatrix{<:Real},
                     lam::Real)::Float64
    lam_f = Float64(lam)
    (isfinite(lam_f) && 0.0 <= lam_f <= 1.0) ||
        throw(ArgumentError("lambda must lie in [0, 1], got $lam"))
    size(q) == (3, path.N) ||
        throw(DimensionMismatch("q must be 3 × $(path.N), got $(size(q))"))
    all(isfinite, q) || throw(ArgumentError("coordinates must be finite"))
    qf = q isa Matrix{Float64} ? q : Matrix{Float64}(q)

    if F !== nothing
        size(F) == (3, path.N) ||
            throw(DimensionMismatch("F must be 3 × $(path.N), got $(size(F))"))
        fill!(F, 0.0)
    end

    c = max(0.0, 1.0 - 2.0 * lam_f)
    w = min(1.0, 2.0 - 2.0 * lam_f)

    u_elec = 0.0
    if c > 0.0
        # PME #1 on q_env + c * q_lig
        @inbounds for i in 1:path.N
            path.chg1_buf[i] = path.is_ligand[i] ? c * path.charges[i] : path.charges[i]
        end
        if F === nothing
            u_elec += PME.pme_energy(path.plan_full, qf, path.chg1_buf;
                                     corrections = path.corr_full)
        else
            u_elec += PME.pme_energy_forces!(F, path.plan_full, qf, path.chg1_buf;
                                             corrections = path.corr_full)
        end
    else
        # c == 0: PME #1 is purely environment
        @inbounds for (k, g) in enumerate(path.env_indices)
            path.q_env_buf[1, k] = qf[1, g]
            path.q_env_buf[2, k] = qf[2, g]
            path.q_env_buf[3, k] = qf[3, g]
            path.chg_env_buf[k] = path.charges[g]
        end
        if F === nothing
            u_elec += PME.pme_energy(path.plan_env, path.q_env_buf, path.chg_env_buf;
                                     corrections = path.corr_env)
        else
            u_elec += PME.pme_energy_forces!(path.F_env_buf, path.plan_env,
                                             path.q_env_buf, path.chg_env_buf;
                                             corrections = path.corr_env)
            @inbounds for (k, g) in enumerate(path.env_indices)
                F[1, g] += path.F_env_buf[1, k]
                F[2, g] += path.F_env_buf[2, k]
                F[3, g] += path.F_env_buf[3, k]
            end
        end
    end

    if c < 1.0
        # PME #2 on sqrt(1 - c^2) * q_lig
        s_lig = sqrt(max(0.0, 1.0 - c * c))
        @inbounds for (k, g) in enumerate(path.ligand_indices)
            path.q_lig_buf[1, k] = qf[1, g]
            path.q_lig_buf[2, k] = qf[2, g]
            path.q_lig_buf[3, k] = qf[3, g]
            path.chg_lig_buf[k] = s_lig * path.charges[g]
        end
        if F === nothing
            u_elec += PME.pme_energy(path.plan_lig, path.q_lig_buf, path.chg_lig_buf;
                                     corrections = path.corr_lig)
        else
            u_elec += PME.pme_energy_forces!(path.F_lig_buf, path.plan_lig,
                                             path.q_lig_buf, path.chg_lig_buf;
                                             corrections = path.corr_lig)
            @inbounds for (k, g) in enumerate(path.ligand_indices)
                F[1, g] += path.F_lig_buf[1, k]
                F[2, g] += path.F_lig_buf[2, k]
                F[3, g] += path.F_lig_buf[3, k]
            end
        end
    end

    u_lj = _lj_pair_energy_forces!(F, path, qf, w)
    return u_elec + u_lj
end

"""
    energy(path::NeutralPMEPath, q, lam) -> Float64

Total PME + LJ energy in `kJ/mol` at alchemical coordinate `lam ∈ [0, 1]`.
"""
energy(path::NeutralPMEPath, q::AbstractMatrix{<:Real}, lam::Real)::Float64 =
    _eval_path!(nothing, path, q, lam)

"""
    energy_and_forces!(F, path::NeutralPMEPath, q, lam) -> Float64

Fill `F` (`3 × N`) with `-∂U/∂q` (`kJ/(mol·nm)`) and return energy `U` (`kJ/mol`).
"""
energy_and_forces!(F::AbstractMatrix{Float64}, path::NeutralPMEPath,
                   q::AbstractMatrix{<:Real}, lam::Real)::Float64 =
    _eval_path!(F, path, q, lam)

"""
    energy_and_forces(path::NeutralPMEPath, q, lam) -> (Float64, Matrix{Float64})
"""
function energy_and_forces(path::NeutralPMEPath, q::AbstractMatrix{<:Real}, lam::Real)
    F = zeros(Float64, 3, path.N)
    U = energy_and_forces!(F, path, q, lam)
    return U, F
end

"""
    reduced_potential(path::NeutralPMEPath, lam, q) -> Float64

Dimensionless reduced potential `U / (R T)` at `lam ∈ [0, 1]`.
"""
reduced_potential(path::NeutralPMEPath, lam::Real, q::AbstractMatrix{<:Real})::Float64 =
    energy(path, q, lam) / path.rt

reduced_potential(path::NeutralPMEPath, q::AbstractMatrix{<:Real}, lam::Real)::Float64 =
    energy(path, q, lam) / path.rt

# ==============================================================================
# 2. Hamiltonian Replica Exchange (HREX)
# ==============================================================================

"""
    ReplicaTrace

Pre-exchange reduced-potential matrix `u_tsk` (`rounds × K × K`, indexed
`[round, sampling_state, evaluation_state]`), replica permutation `walkers`
(`rounds × K`), and adjacent exchange counts `attempted`, `accepted`.
"""
struct ReplicaTrace
    windows::Vector{Float64}
    burn_in::Int
    walkers::Matrix{Int}
    u_tsk::Array{Float64,3}
    attempted::Vector{Int}
    accepted::Vector{Int}
end

"""
    run_hrex(reduced_potential_fn, propagate_fn, windows, starts; rounds, rng=MersenneTwister(1), burn_in=0) -> ReplicaTrace

Advance `K` replicas at strictly monotone `windows`, record pre-exchange
cross-state reduced potentials `u_tsk`, and attempt alternating disjoint
neighbor swaps with exact Metropolis ratio `(u[i,i] - u[i,j]) + (u[j,j] - u[j,i])`.
"""
function run_hrex(reduced_potential_fn,
                  propagate_fn,
                  windows::AbstractVector{<:Real},
                  starts::AbstractVector;
                  rounds::Integer,
                  rng::AbstractRNG = MersenneTwister(1),
                  burn_in::Integer = 0)::ReplicaTrace
    win = Float64.(collect(windows))
    n = length(win)
    n >= 2 || throw(ArgumentError("HREX requires at least 2 windows"))
    all(isfinite, win) || throw(ArgumentError("windows must be finite"))
    d = diff(win)
    (all(>(0.0), d) || all(<(0.0), d)) ||
        throw(ArgumentError("windows must be strictly monotone"))
    length(starts) == n ||
        throw(DimensionMismatch("starts length $(length(starts)) != window count $n"))
    nr = Int(rounds)
    nb = Int(burn_in)
    nr >= 1 || throw(ArgumentError("rounds must be >= 1"))
    nb >= 0 || throw(ArgumentError("burn_in must be >= 0"))

    configs = Any[deepcopy(s) for s in starts]
    for c in configs
        all(isfinite, c) || throw(ArgumentError("initial configurations must be finite"))
    end
    ids = collect(1:n)
    walkers = Matrix{Int}(undef, nr, n)
    u_tsk = Array{Float64,3}(undef, nr, n, n)
    attempted = zeros(Int, n - 1)
    accepted = zeros(Int, n - 1)
    u = Matrix{Float64}(undef, n, n)

    for t in (-nb):(nr - 1)
        for i in 1:n
            x = propagate_fn(win[i], configs[i], rng)
            size(x) == size(configs[i]) ||
                throw(DimensionMismatch("propagated configuration shape mismatch at window $i"))
            all(isfinite, x) ||
                throw(ArgumentError("propagated configuration contains non-finite values"))
            configs[i] = deepcopy(x)
        end
        for i in 1:n, k in 1:n
            val = Float64(reduced_potential_fn(win[k], configs[i]))
            isfinite(val) || throw(ArgumentError("non-finite reduced potential at ($i, $k)"))
            u[i, k] = val
        end
        if t >= 0
            r = t + 1
            @inbounds for i in 1:n
                walkers[r, i] = ids[i]
                for k in 1:n
                    u_tsk[r, i, k] = u[i, k]
                end
            end
        end
        start_idx = (n > 2 && mod(t, 2) == 1) ? 2 : 1
        for i in start_idx:2:(n - 1)
            j = i + 1
            log_ratio = (u[i, i] - u[i, j]) + (u[j, j] - u[j, i])
            isfinite(log_ratio) || throw(ArgumentError("non-finite exchange work"))
            t >= 0 && (attempted[i] += 1)
            if log_ratio >= 0.0 || log(rand(rng)) < log_ratio
                ids[i], ids[j] = ids[j], ids[i]
                configs[i], configs[j] = configs[j], configs[i]
                t >= 0 && (accepted[i] += 1)
            end
        end
    end

    return ReplicaTrace(win, nb, walkers, u_tsk, attempted, accepted)
end

# ==============================================================================
# 3. MBAR Leg Analysis & Overlap-Support Gate
# ==============================================================================

"""
    LegEstimate(delta_f, se, overlap, overlap_support)

Dimensionless free energy difference `f_K - f_1`, delete-one-block jackknife SE,
MBAR overlap matrix, and adjacent-contrast Fisher information support (in
equivalent sweeps of perfect overlap).
"""
struct LegEstimate
    delta_f::Float64
    se::Float64
    overlap::Matrix{Float64}
    overlap_support::Vector{Float64}
end

function _fit_leg(samples::Array{Float64,3}, min_overlap_support::Float64)
    T, K, K2 = size(samples)
    K == K2 || throw(DimensionMismatch("u_tsk must be T × K × K"))
    u = Matrix{Float64}(undef, K, T * K)
    @inbounds for s in 1:K, r in 1:T
        col = (s - 1) * T + r
        for k in 1:K
            u[k, col] = samples[r, s, k]
        end
    end

    # Remove per-sample and per-state constant gauges before MBAR
    @inbounds for col in 1:(T * K)
        m = minimum(view(u, :, col))
        for k in 1:K
            u[k, col] -= m
        end
    end
    offsets = Vector{Float64}(undef, K)
    @inbounds for k in 1:K
        off = minimum(view(u, k, :))
        offsets[k] = off
        for col in 1:(T * K)
            u[k, col] -= off
        end
    end

    mbar = Alchemical.estimate_mbar(u, fill(T, K); tol = 1e-12, max_iter = 3000)
    mbar.converged || throw(ArgumentError("MBAR did not converge"))

    f = mbar.f_k
    O = mbar.overlap_matrix
    eig = eigen(Symmetric(0.5 .* (O .+ transpose(O))))
    eig.values[K - 1] >= 1.0 - 1e-8 &&
        throw(ArgumentError("disconnected MBAR overlap (λ_{K-1} = $(eig.values[K-1]))"))

    support = Vector{Float64}(undef, K - 1)
    for m in 1:(K - 1)
        denom = 0.0
        for j in 1:(K - 1)
            c = eig.vectors[m + 1, j] - eig.vectors[m, j]
            denom += (c * c) / (1.0 - eig.values[j])
        end
        support[m] = 2.0 * T / denom
    end
    weakest = argmin(support)
    if support[weakest] < min_overlap_support * (1.0 - 1e-12)
        throw(ArgumentError(
            "insufficient MBAR overlap support at states $weakest, $(weakest + 1): " *
            "$(support[weakest]) < $min_overlap_support ($T sweeps)"))
    end

    return f[K] + (offsets[K] - offsets[1]), O, support
end

"""
    analyze_leg(trace::ReplicaTrace; blocks, min_overlap_support=1.0) -> LegEstimate

Estimate dimensionless leg free energy `Δf = f_K - f_1` via `Alchemical.estimate_mbar`
with an adjacent-contrast overlap-support check and leave-one-block-out jackknife SE.
"""
function analyze_leg(trace::ReplicaTrace;
                     blocks::Integer,
                     min_overlap_support::Real = 1.0)::LegEstimate
    nb = Int(blocks)
    T, K, _ = size(trace.u_tsk)
    (nb >= 2 && nb <= T && T % nb == 0) ||
        throw(ArgumentError("blocks must satisfy 2 <= blocks <= $T and divide $T evenly"))
    mos = Float64(min_overlap_support)
    (isfinite(mos) && mos >= 1.0) ||
        throw(ArgumentError("min_overlap_support must be finite and >= 1.0, got $min_overlap_support"))

    df, overlap, support = _fit_leg(trace.u_tsk, mos)

    bsize = T ÷ nb
    estimates = Vector{Float64}(undef, nb)
    u_del = Array{Float64,3}(undef, T - bsize, K, K)
    for b in 1:nb
        r0 = (b - 1) * bsize + 1
        r1 = b * bsize
        if r0 > 1
            copyto!(view(u_del, 1:(r0 - 1), :, :), view(trace.u_tsk, 1:(r0 - 1), :, :))
        end
        if r1 < T
            copyto!(view(u_del, r0:(T - bsize), :, :), view(trace.u_tsk, (r1 + 1):T, :, :))
        end
        estimates[b], _, _ = _fit_leg(u_del, mos)
    end
    se = std(estimates; corrected = false) * sqrt(nb - 1)
    return LegEstimate(df, se, overlap, support)
end

# ==============================================================================
# 4. Cycle Closure, Boresch Release & Two-Leg Binding Cycle
# ==============================================================================

"""
    ClosureResult(residual, se, passed)

Cycle-closure / hysteresis check result.
"""
struct ClosureResult
    residual::Float64
    se::Float64
    passed::Bool
end

"""
    check_cycle_closure(deltas, cov, signs; z_limit=3.0, atol=1e-10) -> ClosureResult

Check signed cycle sum `signs ⋅ deltas` against propagated standard error
`√(signsᵀ cov signs)`.
"""
function check_cycle_closure(deltas::AbstractVector{<:Real},
                             cov::AbstractMatrix{<:Real},
                             signs::AbstractVector{<:Real};
                             z_limit::Real = 3.0,
                             atol::Real = 1e-10)::ClosureResult
    x = Float64.(collect(deltas))
    c = Matrix{Float64}(cov)
    s = Float64.(collect(signs))
    zl = Float64(z_limit)
    at = Float64(atol)
    n = length(x)
    (n >= 2 && length(s) == n && size(c) == (n, n)) ||
        throw(DimensionMismatch("expected matching vectors of length >= 2 and square covariance"))
    (all(isfinite, x) && all(isfinite, c) && all(isfinite, s) &&
     isfinite(zl) && zl >= 0.0 && isfinite(at) && at >= 0.0) ||
        throw(ArgumentError("all inputs must be finite with non-negative z_limit and atol"))
    all(v -> abs(v) == 1.0, s) ||
        throw(ArgumentError("signs entries must be ±1"))
    isapprox(c, transpose(c); atol = 1e-12, rtol = 1e-12) ||
        throw(ArgumentError("covariance matrix must be symmetric"))
    csym = Symmetric(0.5 .* (c .+ transpose(c)))
    eigmin(csym) >= -1e-12 ||
        throw(ArgumentError("covariance matrix must be positive semidefinite"))

    residual = dot(s, x)
    se = sqrt(max(0.0, dot(s, csym * s)))
    passed = abs(residual) <= at + zl * se
    return ClosureResult(residual, se, passed)
end

"""
    boresch_restraint_release(r0, thetaA, thetaB, k_r, k_thetaA, k_thetaB,
                              k_phiA, k_phiB, k_phiC; temperature_k=300.0) -> Float64

Analytical stiff-spring Boresch standard-state (1 M) restraint release free
energy in `kJ/mol` (Boresch et al. 2003 / Boresch 2024, `doi:10.1021/acs.jcim.4c00442`).
Arguments use `nm`, `rad`, `kJ/mol/nm²`, `kJ/mol/rad²`, and `K`.
"""
function boresch_restraint_release(r0::Real,
                                   thetaA::Real,
                                   thetaB::Real,
                                   k_r::Real,
                                   k_thetaA::Real,
                                   k_thetaB::Real,
                                   k_phiA::Real,
                                   k_phiB::Real,
                                   k_phiC::Real;
                                   temperature_k::Real = 300.0)::Float64
    r0_f = Float64(r0)
    tA = Float64(thetaA)
    tB = Float64(thetaB)
    T_f = Float64(temperature_k)
    springs = (Float64(k_r), Float64(k_thetaA), Float64(k_thetaB),
               Float64(k_phiA), Float64(k_phiB), Float64(k_phiC))
    (isfinite(r0_f) && r0_f > 0.0 && isfinite(T_f) && T_f > 0.0 &&
     all(k -> isfinite(k) && k > 0.0, springs)) ||
        throw(ArgumentError("r0, temperature_k, and all spring constants must be finite and positive"))
    (0.0 < tA < pi && 0.0 < tB < pi) ||
        throw(ArgumentError("angles thetaA and thetaB must lie in (0, π)"))

    kT = _R_KJ_MOL_K * T_f
    log_jac = 2.0 * log(r0_f) + log(sin(tA)) + log(sin(tB))
    log_restrained = log_jac + 3.0 * log(2.0 * pi * kT) - 0.5 * sum(log, springs)
    return kT * (log_restrained - log(8.0 * pi * pi * _V0_STANDARD_NM3))
end

"""
    LegProtocol(reduced_potential, propagate, forward_start, reverse_start)

Protocol defining one thermodynamic leg (`reduced_potential(lam, x)`,
`propagate(lam, x, rng)`, and initial configurations for forward and reverse runs).
"""
struct LegProtocol{F1,F2,S}
    reduced_potential::F1
    propagate::F2
    forward_start::S
    reverse_start::S
end

"""
    CycleResult

Two-leg binding free energy result in `kJ/mol`, forward/reverse hysteresis checks,
four `ReplicaTrace` runs, and four `LegEstimate`s.
"""
struct CycleResult
    delta_g_kj_mol::Float64
    se_kj_mol::Float64
    complex_hysteresis::ClosureResult
    solvent_hysteresis::ClosureResult
    runs::NTuple{4,ReplicaTrace}
    estimates::NTuple{4,LegEstimate}
end

"""
    run_binding_cycle(complex_leg, solvent_leg;
                      windows, temperature_k=300.0, rng=MersenneTwister(1),
                      rounds, blocks, burn_in=0, release_kj_mol=nothing,
                      min_overlap_support=1.0) -> CycleResult

Execute four seeded HREX series (forward/reverse for `complex_leg` and
`solvent_leg`) along `windows` (`0 → 1`) and return binding `ΔΔG` (`complex - solvent`)
or absolute standard binding `ΔG` (`-value - release_kj_mol` when `release_kj_mol`
is supplied) in `kJ/mol`.
"""
function run_binding_cycle(complex_leg::LegProtocol,
                           solvent_leg::LegProtocol;
                           windows::AbstractVector{<:Real},
                           temperature_k::Real = 300.0,
                           rng::AbstractRNG = MersenneTwister(1),
                           rounds::Integer,
                           blocks::Integer,
                           burn_in::Integer = 0,
                           release_kj_mol::Union{Nothing,Real} = nothing,
                           min_overlap_support::Real = 1.0)::CycleResult
    T_f = Float64(temperature_k)
    (isfinite(T_f) && T_f > 0.0) ||
        throw(ArgumentError("temperature_k must be positive and finite"))
    rt = _R_KJ_MOL_K * T_f
    win = Float64.(collect(windows))
    (!isempty(win) && win[1] == 0.0 && win[end] == 1.0) ||
        throw(ArgumentError("windows must start at 0 and end at 1"))
    if release_kj_mol !== nothing && !isfinite(Float64(release_kj_mol))
        throw(ArgumentError("release_kj_mol must be finite"))
    end

    rev_win = reverse(win)
    K = length(win)
    child_seeds = [rand(rng, UInt64) for _ in 1:4]
    specs = (
        (complex_leg, win, complex_leg.forward_start, MersenneTwister(child_seeds[1])),
        (complex_leg, rev_win, complex_leg.reverse_start, MersenneTwister(child_seeds[2])),
        (solvent_leg, win, solvent_leg.forward_start, MersenneTwister(child_seeds[3])),
        (solvent_leg, rev_win, solvent_leg.reverse_start, MersenneTwister(child_seeds[4])),
    )
    runs = ntuple(i -> begin
        leg, path, st, crng = specs[i]
        run_hrex(leg.reduced_potential, leg.propagate, path,
                 [deepcopy(st) for _ in 1:K];
                 rounds = rounds, rng = crng, burn_in = burn_in)
    end, 4)

    est = ntuple(i -> analyze_leg(runs[i]; blocks = blocks,
                                  min_overlap_support = min_overlap_support), 4)
    g = Float64[rt * est[i].delta_f for i in 1:4]
    se = Float64[rt * est[i].se for i in 1:4]

    c_hyst = check_cycle_closure(g[1:2], Matrix(Diagonal(se[1:2].^2)), [1.0, 1.0])
    s_hyst = check_cycle_closure(g[3:4], Matrix(Diagonal(se[3:4].^2)), [1.0, 1.0])

    value = (g[1] - g[2] - g[3] + g[4]) / 2.0
    if release_kj_mol !== nothing
        value = -value - Float64(release_kj_mol)
    end
    total_se = norm(se) / 2.0
    return CycleResult(value, total_se, c_hyst, s_hyst, runs, est)
end

end # module AlchemicalPME
