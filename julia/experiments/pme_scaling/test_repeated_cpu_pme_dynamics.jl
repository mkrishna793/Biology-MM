using Test

include("repeated_cpu_pme_dynamics.jl")
using .RepeatedCPUPMEDynamics

@testset "bounded benchmark inputs and matched-time prefix" begin
    bench = RepeatedCPUPMEDynamics
    pattern = Float64[0.25, 0.0, -0.25]
    charges = bench.RepeatedMotifCharges(pattern, 10_000)
    @test length(charges) == 30_000
    @test Base.summarysize(charges) < 1_024
    @test collect(charges) == repeat(pattern, 10_000)
    @test_throws BoundsError charges[length(charges)+1]

    repeats = (1, 1, 1)
    coarse = initial_state(repeats)
    prefix = initial_state(repeats)
    mktempdir() do directory
        path = joinpath(directory, "state.bin")
        complete = run_dynamics!(coarse, repeats, 0.002, 3; checkpoint=path, checkpoint_step=2, comparison_steps=1)
        first = run_dynamics!(prefix, repeats, 0.002, 1)
        @test complete.comparison_drift_per_atom == first.max_energy_deviation_per_atom
        checkpoint, _, _ = read_checkpoint(path)
        @test checkpoint.step == 2
    end
end

@testset "physical-unit repeated PME dynamics" begin
    repeats = (1, 1, 1)
    dt = 0.002
    original = initial_state(repeats)
    start = run_dynamics!(original, repeats, dt, 2)
    @test start.max_force_error < 0.15
    @test start.max_position_change > 1e-5
    @test start.max_energy_deviation_per_atom < 1e-4

    mktempdir() do directory
        path = joinpath(directory, "state.bin")
        split = initial_state(repeats)
        run_dynamics!(split, repeats, dt, 1)
        write_checkpoint(path, split, repeats, dt)
        resumed, saved_repeats, saved_dt = read_checkpoint(path)
        @test saved_repeats == repeats && saved_dt == dt && resumed.step == 1
        run_dynamics!(resumed, repeats, dt, 1)
        @test resumed.positions == original.positions
        @test resumed.velocities == original.velocities
        @test resumed.forces == original.forces
        @test resumed.potential == original.potential
        open(path, "r+") do io
            seek(io, filesize(path) - 1)
            old = read(io, UInt8)
            seek(io, filesize(path) - 1)
            write(io, xor(old, UInt8(1)))
        end
        @test_throws ArgumentError read_checkpoint(path)
        write_checkpoint(path, split, repeats, dt)
        open(path, "a") do io
            write(io, UInt8(42))
        end
        @test_throws ArgumentError read_checkpoint(path)
    end
end
