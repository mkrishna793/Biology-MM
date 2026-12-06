# Compare repeated fixed-coordinate CPU PME energy/forces with direct Ewald.
using FoundationCore, Random, LinearAlgebra, Printf, SHA, Statistics
const PME = FoundationCore.PME
const alpha = 0.35
const rcut = 8.0
const nbase = 625
const side = cbrt(nbase / 0.1)
const mesh_per_tile = 23
const erfc(x) = ccall(:erfc, Cdouble, (Cdouble,), x)

function motif()
    rng = MersenneTwister(83109)
    sites = shuffle(rng, collect(CartesianIndices((9,9,9))))[1:nbase]
    xyz = [(sites[j][d] - 0.5 + 0.4 * (rand(rng) - 0.5)) * side / 9
           for d in 1:3, j in 1:nbase]
    charges = shuffle(rng, vcat(fill(0.25, 312), fill(-0.25, 312), 0.0))
    return xyz, charges
end

function direct_ewald(x, q, kmax; screening=alpha, cutoff=rcut)
    n = length(q)
    f = zeros(3, n)
    u = -screening / sqrt(pi) * sum(abs2, q)
    for i in 1:n, j in 1:i-1
        delta = x[:,i] .- x[:,j]
        delta .-= side .* round.(delta ./ side)
        r = norm(delta)
        if r < cutoff
            prod_q = q[i] * q[j]
            u += prod_q * erfc(screening*r) / r
            coef = prod_q * (erfc(screening*r)/r^3 + 2*screening/sqrt(pi)*exp(-(screening*r)^2)/r^2)
            f[:,i] .+= coef .* delta
            f[:,j] .-= coef .* delta
        end
    end
    theta = zeros(n)
    cosine = zeros(n)
    sine = zeros(n)
    for l in -kmax:kmax, m in -kmax:kmax, nmode in -kmax:kmax
        l == m == nmode == 0 && continue
        k = (2*pi/side) .* (l, m, nmode)
        kk = sum(abs2, k)
        coefficient = 2*pi/side^3 * exp(-kk / (4*screening^2)) / kk
        for i in 1:n
            theta[i] = sum(k[d]*x[d,i] for d in 1:3)
            sine[i], cosine[i] = sincos(theta[i])
        end
        c = dot(q, cosine)
        s = dot(q, sine)
        u += coefficient * (c*c+s*s)
        for i in 1:n
            grad = 2 * coefficient * q[i] * (c*sine[i] - s*cosine[i])
            for d in 1:3
                f[d,i] += grad*k[d]
            end
        end
    end
    return u, f
end

function run(repeats::NTuple{3,Int})
    all(>(0), repeats) || throw(ArgumentError("repeat counts must be positive"))
    xbase, qbase = motif()
    ref_u, ref_f = direct_ewald(xbase, qbase, 11)
    ref_u_2, ref_f_2 = direct_ewald(xbase, qbase, 14)
    converged_u = abs(ref_u - ref_u_2)
    converged_f = maximum(abs, ref_f - ref_f_2)
    @assert converged_u < 1e-9 && converged_f < 1e-9
    println("direct-reference energy=", ref_u, " maxforce=", maximum(abs, ref_f),
        " k11→k14 abs dE=", converged_u, " max dF=", converged_f)
    tiles = prod(repeats)
    n = tiles * nbase
    xyz = Matrix{Float64}(undef, 3, n)
    charges = repeat(qbase, tiles)
    for (j, cell) in enumerate(CartesianIndices(repeats))
        for i in 1:nbase, d in 1:3
            xyz[d, (j-1)*nbase + i] = xbase[d,i] + (cell[d] - 1) * side
        end
    end
    grid = ntuple(d -> mesh_per_tile * repeats[d], 3)
    box = ntuple(d -> side * repeats[d], 3)
    println("N=", n, " density=", n/prod(box), " box=", box, " grid=", grid, " rss=", Sys.maxrss())
    flush(stdout)
    build = @elapsed plan = PME.PMEPlan(xyz, box; alpha, rcut, grid, order=4, prefactor=1.0)
    println("build_s=", build, " cell_pairs=", length(plan.cell_pairs), " rss=", Sys.maxrss())
    flush(stdout)
    forces = zeros(3, n)
    last = NaN
    last_force_digest = ""
    timings = Float64[]
    for trial in 1:3
        elapsed = @elapsed energy = PME.pme_energy_forces!(forces, plan, xyz, charges)
        push!(timings, elapsed)
        relative = abs(energy - tiles*ref_u) / abs(tiles*ref_u)
        max_force_error = 0.0
        force_error_sum2 = 0.0
        for i in 1:n, d in 1:3
            err = abs(forces[d,i] - ref_f[d, mod1(i,nbase)])
            max_force_error = max(max_force_error, err)
            force_error_sum2 += err*err
        end
        @printf("trial=%d time_s=%.6f energy=%.12g relative_dE=%.8g max_dF=%.8g rms_dF=%.8g max_F=%.8g repeat_dE=%.8g rss=%d\n",
            trial, elapsed, energy, relative, max_force_error,
            sqrt(force_error_sum2/(3*n)), maximum(abs,forces), abs(last-energy), Sys.maxrss())
        force_digest = bytes2hex(sha256(reinterpret(UInt8, vec(forces))))
        println("force_sha256=", force_digest, " exact_repeat=", force_digest == last_force_digest)
        flush(stdout)
        @assert trial == 1 || force_digest == last_force_digest
        last_force_digest = force_digest
        @assert relative < 1e-4 && max_force_error < 1e-4
        @assert trial == 1 || abs(last-energy) < 1e-9
        last = energy
    end
    println("median_s=", median(timings), " p95_s=", quantile(timings, 0.95), " peak_rss=", Sys.maxrss())
    println("PASS sites=", n, " force_components=", 3*n, " trials=3")
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || throw(ArgumentError("provide x, y, z repeat counts"))
    run(Tuple(parse.(Int, ARGS)))
end
