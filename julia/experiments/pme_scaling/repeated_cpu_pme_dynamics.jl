"""Evolving, fixed-cell PME of a symmetric periodic lattice of synthetic charges."""
module RepeatedCPUPMEDynamics

include("repeated_cpu_pme.jl")

export initial_state, run_dynamics!, read_checkpoint, write_checkpoint

const COULOMB = 1389.354576  # kJ mol⁻¹ Å e⁻²
const MASS = 39.948          # dalton
const ACCELERATION = 100 / MASS  # (Å/ps²) / (kJ/mol/Å)
const ENERGY_TOL = 1e-4      # relative to direct Ewald potential
const FORCE_TOL = COULOMB * 1e-4  # kJ/mol/Å
const DRIFT_TOL = 1e-4       # kJ/mol/atom over the measured trajectory
const DYNAMICS_ALPHA = 0.43  # Å⁻¹
const DYNAMICS_CUTOFF = 9.0  # Å, strictly below half of the motif width
const CHECKPOINT_MAGIC = "BMMPME01"

struct RepeatedMotifCharges <: AbstractVector{Float64}
    motif::Vector{Float64}
    n::Int

    function RepeatedMotifCharges(motif, repetitions)
        !isempty(motif) && repetitions > 0 || throw(ArgumentError("empty repeated charge pattern"))
        new(motif, Base.checked_mul(length(motif), repetitions))
    end
end

Base.size(charges::RepeatedMotifCharges) = (charges.n,)
Base.IndexStyle(::Type{RepeatedMotifCharges}) = IndexLinear()
@inline function Base.getindex(charges::RepeatedMotifCharges, i::Int)
    @boundscheck checkbounds(charges, i)
    return @inbounds charges.motif[mod1(i, length(charges.motif))]
end

mutable struct MDState
    positions::Matrix{Float64}    # Å
    velocities::Matrix{Float64}   # Å/ps
    forces::Matrix{Float64}       # kJ/mol/Å
    potential::Float64            # kJ/mol
    step::Int
end

function atom_count(repeats)
    all(>(0), repeats) || throw(ArgumentError("repeat counts must be positive"))
    return foldl(Base.checked_mul, repeats; init=nbase)
end

function initial_state(repeats)
    n = atom_count(repeats)
    coordinates, _ = motif()
    velocity = randn(MersenneTwister(18205), 3, nbase)
    velocity .-= mean(velocity; dims=2)
    # Set a 60 K kinetic temperature in the motif's center-of-mass frame.
    velocity .*= sqrt(100 * (3*nbase - 3) * 0.00831446261815324 * 60 / (MASS * sum(abs2, velocity)))
    positions = Matrix{Float64}(undef, 3, n)
    velocities = similar(positions)
    for (tile, offset) in enumerate(CartesianIndices(repeats)), i in 1:nbase, d in 1:3
        index = (tile - 1) * nbase + i
        positions[d, index] = coordinates[d, i] + (offset[d] - 1) * side
        velocities[d, index] = velocity[d, i]
    end
    return MDState(positions, velocities, zeros(3, n), NaN, 0)
end

function inspect_reference(state, repeats, motif_charges)
    box = side .* repeats
    positions = state.positions[:, 1:nbase]
    u_direct, f_direct = direct_ewald(positions, motif_charges, 14; screening=DYNAMICS_ALPHA, cutoff=DYNAMICS_CUTOFF)
    u_converged, f_converged = direct_ewald(positions, motif_charges, 17; screening=DYNAMICS_ALPHA, cutoff=DYNAMICS_CUTOFF)
    abs(u_direct - u_converged) < 1e-9 || error("direct Ewald energy did not converge")
    maximum(abs, f_direct - f_converged) < 1e-9 || error("direct Ewald forces did not converge")
    reference_energy = u_converged * COULOMB * prod(repeats)
    e_error = abs(state.potential - reference_energy) / abs(reference_energy)
    f_error = 0.0
    symmetry_error = 0.0
    @inbounds for (tile, offset) in enumerate(CartesianIndices(repeats)), j in 1:nbase, d in 1:3
        i = (tile - 1) * nbase + j
        f_error = max(f_error, abs(state.forces[d, i] - COULOMB * f_converged[d, j]))
        delta = state.positions[d, i] - (positions[d, j] + (offset[d] - 1) * side)
        symmetry_error = max(symmetry_error, abs(delta - box[d] * round(delta / box[d])))
    end
    e_error < ENERGY_TOL || error("relative Ewald energy error $e_error exceeded $ENERGY_TOL")
    f_error < FORCE_TOL || error("Ewald force error $f_error exceeded $FORCE_TOL kJ/mol/Å")
    symmetry_error < 1e-9 || error("repeated-coordinate Ewald oracle invalid beyond 1e-9 Å: $symmetry_error")
    println("reference step=$(state.step) relative_dU=$e_error max_dF_kj_mol_ang=$f_error symmetry_error_ang=$symmetry_error")
    flush(stdout)
    return e_error, f_error
end

function kinetic_energy(state)
    return 0.5 * MASS * 0.01 * sum(abs2, state.velocities)
end

function report_plan_memory(plan)
    groups = (
        spectral=(:influence, :work_real, :work_k),
        spatial=(:cell_pairs, :cell_counts, :cell_offsets, :cell_id, :perm),
        stencils=(:nodes, :weights, :dweights),
        particle_work=(:sxbuf, :sqbuf, :sfbuf, :xbuf, :qqbuf),
    )
    arrays = Tuple(getfield(plan, name) for name in fieldnames(typeof(plan)) if getfield(plan, name) isa AbstractArray)
    print("memory phase=plan julia_buffer_bytes=$(Base.summarysize(arrays))")
    for (group, names) in pairs(groups)
        buffers = Tuple(getfield(plan, name) for name in names if hasfield(typeof(plan), name))
        print(" $(group)_bytes=$(Base.summarysize(buffers))")
    end
    println(" peak_rss_bytes=$(Sys.maxrss())")
end

function run_dynamics!(state::MDState, repeats, dt, steps; checkpoint=nothing,
                       checkpoint_step=1, comparison_steps=steps)
    n = atom_count(repeats)
    size(state.positions) == (3, n) || throw(ArgumentError("state does not match repeat counts"))
    isfinite(dt) && dt > 0 && steps > 0 || throw(ArgumentError("timestep and steps must be positive"))
    1 <= comparison_steps <= steps || throw(ArgumentError("comparison prefix must be within the trajectory"))
    checkpoint === nothing || 1 <= checkpoint_step <= steps || throw(ArgumentError("checkpoint step must be within the trajectory"))
    box = side .* repeats
    grid = mesh_per_tile .* repeats
    _, motif_charges = motif()
    charges = RepeatedMotifCharges(motif_charges, prod(repeats))
    @printf("trajectory N=%d start_step=%d steps=%d dt_ps=%.8g mesh=%s alpha_inv_ang=%.3f cutoff_ang=%.3f julia=%s threads=%d\n",
            n, state.step, steps, dt, grid, DYNAMICS_ALPHA, DYNAMICS_CUTOFF, VERSION, Threads.nthreads())
    flush(stdout)
    println("memory phase=input state_bytes=$(Base.summarysize(state)) charge_bytes=$(Base.summarysize(charges)) peak_rss_bytes=$(Sys.maxrss())")
    build_time = @elapsed plan = PME.PMEPlan(state.positions, box; alpha=DYNAMICS_ALPHA, rcut=DYNAMICS_CUTOFF,
        grid, order=4, prefactor=COULOMB)
    report_plan_memory(plan)
    state.potential = PME.pme_energy_forces!(state.forces, plan, state.positions, charges)
    println("memory phase=initial_force peak_rss_bytes=$(Sys.maxrss())")
    max_energy_error, max_force_error = inspect_reference(state, repeats, motif_charges)
    initial_energy = state.potential + kinetic_energy(state)
    max_energy_deviation_per_atom = 0.0
    comparison_drift_per_atom = 0.0
    max_position_change = 0.0
    half_kick = dt * ACCELERATION / 2
    timings = Float64[]
    for k in 1:steps
        step_time = @elapsed begin
            @. state.velocities += half_kick * state.forces
            @inbounds for i in 1:n, d in 1:3
                displacement = dt * state.velocities[d, i]
                max_position_change = max(max_position_change, abs(displacement))
                state.positions[d, i] = mod(state.positions[d, i] + displacement, box[d])
            end
            state.potential = PME.pme_energy_forces!(state.forces, plan, state.positions, charges)
            @. state.velocities += half_kick * state.forces
            state.step += 1
        end
        push!(timings, step_time)
        total = state.potential + kinetic_energy(state)
        isfinite(total) || error("nonfinite NVE energy at step $(state.step)")
        max_energy_deviation_per_atom = max(max_energy_deviation_per_atom, abs(total - initial_energy) / n)
        if k == comparison_steps
            comparison_drift_per_atom = max_energy_deviation_per_atom
        end
        @printf("step=%d time_ps=%.8g wall_s=%.6f U_kj_mol=%.12g E_kj_mol=%.12g rss_bytes=%d\n",
                state.step, state.step * dt, step_time, state.potential, total, Sys.maxrss())
        flush(stdout)
        if k == checkpoint_step && checkpoint !== nothing
            write_checkpoint(checkpoint, state, repeats, dt)
            println("memory phase=checkpoint peak_rss_bytes=$(Sys.maxrss())")
            flush(stdout)
        end
    end
    e_error, f_error = inspect_reference(state, repeats, motif_charges)
    max_force_error = max(max_force_error, f_error)
    max_energy_error = max(max_energy_error, e_error)
    max_energy_deviation_per_atom < DRIFT_TOL || error("NVE energy deviation per atom exceeded $DRIFT_TOL kJ/mol")
    println("result build_s=$build_time median_step_s=$(median(timings)) p95_step_s=$(quantile(timings, .95)) drift_kj_mol_atom=$max_energy_deviation_per_atom max_step_displacement_ang=$max_position_change peak_rss_bytes=$(Sys.maxrss())")
    return (; max_force_error, max_energy_error, max_energy_deviation_per_atom,
             comparison_drift_per_atom, max_position_change)
end

raw_digest(array) = sha256(reinterpret(UInt8, vec(array)))

function write_checkpoint(path, state, repeats, dt)
    directory = dirname(abspath(path))
    mktemp(directory) do temporary, io
        write(io, CHECKPOINT_MAGIC, Base.ENDIAN_BOM, Int64.(repeats)..., Int64(state.step), Float64(dt))
        write(io, state.positions, state.velocities)
        write(io, raw_digest(state.positions), raw_digest(state.velocities))
        close(io)
        Base.Filesystem.rename(temporary, path)
    end
    return nothing
end

function read_checkpoint(path)
    return open(path, "r") do io
        read(io, length(CHECKPOINT_MAGIC)) == codeunits(CHECKPOINT_MAGIC) || throw(ArgumentError("invalid checkpoint magic"))
        read(io, UInt32) == Base.ENDIAN_BOM || throw(ArgumentError("checkpoint byte order differs from host"))
        repeats = ntuple(_ -> Int(read(io, Int64)), 3)
        n = atom_count(repeats)
        step = Int(read(io, Int64))
        dt = read(io, Float64)
        step >= 0 && isfinite(dt) && dt > 0 || throw(ArgumentError("invalid checkpoint step or timestep"))
        remaining = filesize(path) - position(io)
        expected_bytes = Base.checked_add(Base.checked_mul(n, 6 * sizeof(Float64)), 64)
        remaining == expected_bytes || throw(ArgumentError("invalid checkpoint byte length"))
        positions = read!(io, Matrix{Float64}(undef, 3, n))
        velocities = read!(io, similar(positions))
        read(io, 32) == raw_digest(positions) && read(io, 32) == raw_digest(velocities) ||
            throw(ArgumentError("invalid checkpoint position or velocity checksum"))
        all(isfinite, positions) && all(isfinite, velocities) || throw(ArgumentError("nonfinite checkpoint coordinates or velocities"))
        return MDState(positions, velocities, zeros(3, n), NaN, step), repeats, dt
    end
end

digest(array) = bytes2hex(raw_digest(array))

function terminal_state(state, label)
    println("terminal label=$label step=$(state.step) positions=$(digest(state.positions)) velocities=$(digest(state.velocities)) forces=$(digest(state.forces)) U_kj_mol=$(state.potential)")
    flush(stdout)
end

function main(args)
    if length(args) == 3 && args[1] == "--resume"
        state, repeats, dt = read_checkpoint(args[2])
        run_dynamics!(state, repeats, dt, parse(Int, args[3]))
        terminal_state(state, "resume")
        return
    end
    length(args) >= 5 && isodd(length(args)) || throw(ArgumentError("use NX NY NZ STEPS DT_PS [OPTION VALUE...] or --resume PATH STEPS"))
    repeats = Tuple(parse.(Int, args[1:3]))
    steps = parse(Int, args[4])
    dt = parse(Float64, args[5])
    isfinite(dt) && dt > 0 && steps > 0 || throw(ArgumentError("timestep and steps must be positive"))
    options = Dict{String,String}()
    for i in 6:2:length(args)
        name = args[i]
        name in ("--checkpoint", "--checkpoint-step", "--phase", "--comparison-steps", "--drift-file") ||
            throw(ArgumentError("unknown option $name"))
        haskey(options, name) && throw(ArgumentError("duplicate option $name"))
        options[name] = args[i+1]
    end
    phase = get(options, "--phase", "both")
    phase in ("coarse", "fine", "both") || throw(ArgumentError("unknown dynamics phase $phase"))
    checkpoint = get(options, "--checkpoint", nothing)
    checkpoint === nothing && haskey(options, "--checkpoint-step") && throw(ArgumentError("--checkpoint-step requires --checkpoint"))
    phase == "fine" && checkpoint !== nothing && throw(ArgumentError("fine phase cannot write a checkpoint"))
    checkpoint_step = parse(Int, get(options, "--checkpoint-step", "1"))
    comparison_steps = parse(Int, get(options, "--comparison-steps", string(steps)))
    1 <= comparison_steps <= steps || throw(ArgumentError("comparison prefix must be within the trajectory"))
    fine_steps = Base.checked_mul(2, comparison_steps)
    drift_file = get(options, "--drift-file", nothing)
    phase == "both" && drift_file !== nothing && throw(ArgumentError("--drift-file requires a single phase"))
    if phase == "fine"
        state = initial_state(repeats)
        result = run_dynamics!(state, repeats, dt / 2, fine_steps)
        terminal_state(state, "fine")
        drift_file === nothing || write(drift_file, string(result.max_energy_deviation_per_atom))
        return
    end
    state = initial_state(repeats)
    coarse = run_dynamics!(state, repeats, dt, steps; checkpoint, checkpoint_step, comparison_steps)
    terminal_state(state, "coarse")
    if phase == "coarse"
        drift_file === nothing || write(drift_file, string(coarse.comparison_drift_per_atom))
        return
    end
    state = nothing
    GC.gc(true)
    fine_state = initial_state(repeats)
    fine = run_dynamics!(fine_state, repeats, dt / 2, fine_steps)
    terminal_state(fine_state, "fine")
    coarse_band = coarse.comparison_drift_per_atom
    fine_band = fine.max_energy_deviation_per_atom
    fine_band <= 0.4 * coarse_band + 1e-11 || error("halving dt did not improve the NVE energy band as expected")
    println("PASS dt_halving coarse_drift=$coarse_band fine_drift=$fine_band matched_time_ps=$(comparison_steps*dt)")
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    RepeatedCPUPMEDynamics.main(ARGS)
end
