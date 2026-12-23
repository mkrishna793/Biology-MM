"""
ShadowMonitor — Online symplectic & conservative force-consistency monitor.

Generalizes the exact rational shadow-Hamiltonian theorem in Lean 4 `Shadow.lean`
to arbitrary composable factor graphs and `Dynamics.HarmonicSystem` trajectories:

1. **Zero-extra-eval Trapezoidal Work Defect**:
       δW_n = (U_{n+1} - U_n) + 0.5 * dot(F_n + F_{n+1}, q_{n+1} - q_n)
   For smooth C^2 conservative forces under velocity Verlet, δW_n = O(dt^3)
   (and vanishes identically for quadratic potentials). Force-gradient bugs,
   C^0 cutoff jumps, or stale neighbor lists cause δW_n to spike immediately.

2. **O(dt^4) 4th-Order Modified (Shadow) Hamiltonian H̃₄**:
   Evaluated every `hvp_interval` samples via one matrix-free central
   finite-difference Hessian-vector product (HVP) along `v = p ./ m'`:
       Hv = -(F(q + eps*v) - F(q - eps*v)) / (2 * eps)
   For velocity Verlet (kick-drift-kick):
       H̃₄ = K + U + (dt^2 / 24) * (2 * dot(v, Hv) - sum(F.^2 ./ m'))
   which is conserved to O(dt^4) while raw `H = K + U` oscillates at O(dt^2).
   (Position Verlet / drift-kick-drift uses `(2 * sum(F.^2 ./ m') - dot(v, Hv))`.)
"""
module ShadowMonitor

using LinearAlgebra

if isdefined(parentmodule(@__MODULE__), :Types)
    using ..Types
    using ..Factors
    using ..Dynamics
elseif isdefined(parentmodule(@__MODULE__), :FoundationCore)
    using ..FoundationCore.Types
    using ..FoundationCore.Factors
    using ..FoundationCore.Dynamics
else
    using FoundationCore
    using FoundationCore.Types
    using FoundationCore.Factors
    using FoundationCore.Dynamics
end

export ShadowHamiltonianMonitor,
       observe!,
       shadow_report

"""
    ShadowHamiltonianMonitor(; hvp_interval=1, hvp_eps=1e-5, integrator=:velocity_verlet)

Online trajectory monitor tracking trapezoidal work defects, raw Hamiltonian drift,
and O(dt^4) BCH shadow Hamiltonian drift.

`health` is classified as one of:
- `:symplectic_valid`
- `:force_inconsistency_detected`
- `:step_too_large`
"""
mutable struct ShadowHamiltonianMonitor
    steps::Vector{Int}
    times_ps::Vector{Float64}
    work_defects::Vector{Float64}
    raw_energies::Vector{Float64}
    shadow_h4::Vector{Float64}
    max_work_defect::Float64
    max_raw_drift::Float64
    max_shadow_h4_drift::Float64
    health::Symbol
    hvp_interval::Int
    hvp_eps::Float64
    integrator::Symbol
    has_prev::Bool
    prev_step::Int
    prev_q::Matrix{Float64}
    prev_F::Matrix{Float64}
    prev_U::Float64
    initial_raw_energy::Float64
    has_initial_shadow::Bool
    initial_shadow_h4::Float64

    function ShadowHamiltonianMonitor(; hvp_interval::Integer = 1,
                                      hvp_eps::Real = 1e-5,
                                      integrator::Symbol = :velocity_verlet)
        iv = Int(hvp_interval)
        iv >= 1 || throw(ArgumentError("hvp_interval must be >= 1"))
        eps = Float64(hvp_eps)
        (isfinite(eps) && eps > 0.0) || throw(ArgumentError("hvp_eps must be finite and positive"))
        integrator in (:velocity_verlet, :position_verlet) ||
            throw(ArgumentError("integrator must be :velocity_verlet or :position_verlet, got :$integrator"))
        new(
            Int[], Float64[], Float64[], Float64[], Float64[],
            0.0, 0.0, 0.0, :symplectic_valid,
            iv, eps, integrator,
            false, 0, zeros(Float64, 0, 0), zeros(Float64, 0, 0), 0.0,
            0.0, false, 0.0
        )
    end
end

ShadowHamiltonianMonitor(hvp_interval::Integer, hvp_eps::Real;
                         integrator::Symbol = :velocity_verlet) =
    ShadowHamiltonianMonitor(; hvp_interval = hvp_interval, hvp_eps = hvp_eps, integrator = integrator)

@inline function _extract_forces(res)
    return res isa Tuple ? res[2] : res
end

"""
    observe!(mon, step, time_ps, q, p, F, U, masses, dt, eval_forces_fn;
             work_tol=1e-6, shadow_ratio_tol=0.1)

Record one trajectory observation at `(step, time_ps, q, p, F, U)`, computing:
- Trapezoidal work defect `δW_n = (U_{n+1} - U_n) + 0.5 * dot(F_n + F_{n+1}, q_{n+1} - q_n)`
- Raw Hamiltonian `H = K + U` and `max_raw_drift`
- O(dt^4) shadow Hamiltonian `H̃₄` every `mon.hvp_interval` samples using one
  central-FD Hessian-vector product `Hv = -(F(q + eps*v) - F(q - eps*v)) / (2*eps)`
- Updated `mon.health` (`:symplectic_valid`, `:force_inconsistency_detected`, or `:step_too_large`).
"""
function observe!(mon::ShadowHamiltonianMonitor,
                  step::Integer,
                  time_ps::Real,
                  q::AbstractMatrix{Float64},
                  p::AbstractMatrix{Float64},
                  F::AbstractMatrix{Float64},
                  U::Real,
                  masses::AbstractVector{Float64},
                  dt::Real,
                  eval_forces_fn;
                  work_tol::Real = 1e-6,
                  shadow_ratio_tol::Real = 0.1)
    size(q, 1) == 3 || throw(ArgumentError("q must be 3 x N, got $(size(q))"))
    N = size(q, 2)
    size(p) == (3, N) || throw(ArgumentError("p shape $(size(p)) must match q shape $(size(q))"))
    size(F) == (3, N) || throw(ArgumentError("F shape $(size(F)) must match q shape $(size(q))"))
    length(masses) == N || throw(ArgumentError("masses length $(length(masses)) != N=$N"))
    dt_f = Float64(dt)
    (isfinite(dt_f) && dt_f != 0.0) || throw(ArgumentError("dt must be finite and non-zero"))
    Uf = Float64(U)
    all(isfinite, q) && all(isfinite, p) && all(isfinite, F) && isfinite(Uf) ||
        throw(ArgumentError("non-finite state observed in ShadowMonitor.observe!"))

    # Kinetic energy K = 0.5 * ∑ p^2 / m
    K = 0.0
    @inbounds for j in 1:N
        mj = masses[j]
        (isfinite(mj) && mj > 0.0) || throw(ArgumentError("masses must be positive and finite"))
        invm = 1.0 / mj
        K += 0.5 * invm * (p[1, j]^2 + p[2, j]^2 + p[3, j]^2)
    end
    E_raw = K + Uf

    push!(mon.steps, Int(step))
    push!(mon.times_ps, Float64(time_ps))
    push!(mon.raw_energies, E_raw)

    if !mon.has_prev
        mon.initial_raw_energy = E_raw
        mon.max_raw_drift = 0.0
        mon.prev_step = Int(step)
        mon.prev_q = Matrix{Float64}(q)
        mon.prev_F = Matrix{Float64}(F)
        mon.prev_U = Uf
        mon.has_prev = true
        push!(mon.work_defects, 0.0)
    else
        mon.max_raw_drift = max(mon.max_raw_drift, abs(E_raw - mon.initial_raw_energy))

        # Zero-extra-eval trapezoidal work defect:
        # δW_n = (U_{n+1} - U_n) + 0.5 * dot(F_n + F_{n+1}, q_{n+1} - q_n)
        work_dot = 0.0
        @inbounds for j in 1:N, d in 1:3
            work_dot += (mon.prev_F[d, j] + F[d, j]) * (q[d, j] - mon.prev_q[d, j])
        end
        dW = (Uf - mon.prev_U) + 0.5 * work_dot
        push!(mon.work_defects, dW)
        mon.max_work_defect = max(mon.max_work_defect, abs(dW))

        mon.prev_step = Int(step)
        copyto!(mon.prev_q, q)
        copyto!(mon.prev_F, F)
        mon.prev_U = Uf
    end

    # O(dt^4) shadow Hamiltonian H̃₄ every hvp_interval samples (always on first sample)
    sample_idx = length(mon.steps)
    if (sample_idx - 1) % mon.hvp_interval == 0
        v = Matrix{Float64}(undef, 3, N)
        vnorm2 = 0.0
        sum_F2_m = 0.0
        @inbounds for j in 1:N
            invm = 1.0 / masses[j]
            for d in 1:3
                vd = p[d, j] * invm
                v[d, j] = vd
                vnorm2 += vd * vd
                sum_F2_m += F[d, j] * F[d, j] * invm
            end
        end

        v_Hv = 0.0
        if vnorm2 > 0.0
            vnorm = sqrt(vnorm2)
            # Keep finite-difference displacement bounded while matching (q ± eps*v)
            h_fd = mon.hvp_eps / max(1.0, vnorm)
            qp = q .+ h_fd .* v
            qm = q .- h_fd .* v
            Fp = _extract_forces(eval_forces_fn(qp))
            Fm = _extract_forces(eval_forces_fn(qm))
            inv_2eps = 1.0 / (2.0 * h_fd)
            @inbounds for j in 1:N, d in 1:3
                Hv_dj = -(Fp[d, j] - Fm[d, j]) * inv_2eps
                v_Hv += v[d, j] * Hv_dj
            end
        end

        corr = if mon.integrator === :velocity_verlet
            # Kick-Drift-Kick (Dynamics.velocity_verlet_step!): H̃₄ = K + U + (dt^2/24)(2 vᵀHv - ∑ F^2/m)
            2.0 * v_Hv - sum_F2_m
        else
            # Drift-Kick-Drift (Position Verlet): H̃₄ = K + U + (dt^2/24)(2 ∑ F^2/m - vᵀHv)
            2.0 * sum_F2_m - v_Hv
        end
        H4 = E_raw + (dt_f * dt_f / 24.0) * corr
        push!(mon.shadow_h4, H4)

        if !mon.has_initial_shadow
            mon.initial_shadow_h4 = H4
            mon.has_initial_shadow = true
            mon.max_shadow_h4_drift = 0.0
        else
            mon.max_shadow_h4_drift = max(mon.max_shadow_h4_drift, abs(H4 - mon.initial_shadow_h4))
        end
    end

    # Classify integrator / force-field health
    ratio = mon.max_raw_drift > 0.0 ? (mon.max_shadow_h4_drift / mon.max_raw_drift) : 0.0
    if mon.max_work_defect > Float64(work_tol)
        mon.health = :force_inconsistency_detected
    elseif mon.max_raw_drift > 0.0 && ratio > Float64(shadow_ratio_tol)
        mon.health = :step_too_large
    else
        mon.health = :symplectic_valid
    end
    return mon
end

function observe!(mon::ShadowHamiltonianMonitor,
                  step::Integer,
                  time_ps::Real,
                  st::Dynamics.State,
                  sys::Dynamics.HarmonicSystem,
                  U::Real,
                  dt::Real;
                  work_tol::Real = 1e-6,
                  shadow_ratio_tol::Real = 0.1)
    Ftmp = zeros(Float64, 3, sys.ctx.N)
    eval_fn(qp) = Factors.total_energy_forces(sys.factors, qp, sys.ctx; F = copy(Ftmp))[2]
    return observe!(mon, step, time_ps, st.q, st.p, st.F, U, sys.m, dt, eval_fn;
                    work_tol = work_tol, shadow_ratio_tol = shadow_ratio_tol)
end

"""
    shadow_report(mon::ShadowHamiltonianMonitor) -> NamedTuple

Return a summary report `(health, max_work_defect, max_raw_drift, max_shadow_h4_drift,
defect_to_raw_ratio, n_samples)`.
"""
function shadow_report(mon::ShadowHamiltonianMonitor)
    ratio = mon.max_raw_drift > 0.0 ? (mon.max_shadow_h4_drift / mon.max_raw_drift) : 0.0
    return (
        health = mon.health,
        max_work_defect = mon.max_work_defect,
        max_raw_drift = mon.max_raw_drift,
        max_shadow_h4_drift = mon.max_shadow_h4_drift,
        defect_to_raw_ratio = ratio,
        n_samples = length(mon.steps),
    )
end

end # module ShadowMonitor
