using FoundationCore, Random, Test

const PME = FoundationCore.PME

@testset "PME bounded stencil workspace" begin
    rng = MersenneTwister(72214)
    box = (20.0, 21.0, 22.0)
    q = rand(rng, 3, 512) .* collect(box)
    for order in (4, 6)
        options = (; alpha=0.35, rcut=4.0, grid=(18, 19, 20), order=order)
        small = PME.PMEPlan(view(q, :, 1:32), box; options...)
        plan = PME.PMEPlan(q, box; options...)
        # Grid and real-space cell counts stay fixed between plans. Memory may
        # scale with real-space sorting scratch, but not with spline order.
        @test Base.summarysize(plan) - Base.summarysize(small) <= 112 * (512 - 32)
        charges = randn(rng, 512)
        forces = similar(q)
        G = zeros(3, 3)
        PME.pme_energy_forces_box_derivative!(forces, G, plan, q, charges)
        @test @allocated(PME.pme_energy_forces_box_derivative!(forces, G, plan, q, charges)) <= 8192
    end
end
