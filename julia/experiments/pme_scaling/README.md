# PME scaling evidence

Executable evidence for the claim "PME is the right electrostatics backend at
scale": measured cost versus particle count, the crossover against direct
Ewald, the allocation/per-call profile of a reused plan, and an error-versus-N
table at fixed grid spacing.

Everything here is produced by the benchmark in
`julia/bench/pme_scaling.jl`; this directory only drives it and
stores the output. No numbers are hand-edited.

## Reproduce

```sh
export JULIA_DEPOT_PATH=~/.cache/biology-mm/julia-depot
~/.cache/biology-mm/julia-1.13.3/bin/julia \
    --project=julia julia/experiments/pme_scaling/run.jl
```

The driver runs three modes and writes `results/`:

| file | content |
| --- | --- |
| `results/levels.json`, `results/sweep.txt` | per-N timings/allocations/RSS and the fitted exponent |
| `results/crossover.txt` | PME vs the shipped direct Ewald and vs an allocation-free control Ewald |
| `results/crossover_small.txt` | the same at N < 500 with a scale-consistent cutoff |
| `results/accuracy.txt` | error versus N at fixed grid spacing (grid-refined and Ewald references) |

Individual modes can be run directly:

```sh
julia --project=julia julia/bench/pme_scaling.jl
julia --project=julia julia/bench/pme_scaling.jl --crossover
julia --project=julia julia/bench/pme_scaling.jl --accuracy
julia --project=julia julia/bench/pme_scaling.jl --level=10000
```

`--level=N` measures one size in a fresh process and prints one JSON line; the
sweep mode uses it so that peak RSS is attributable to a single N. The 10⁶
level is attempted only if the built-in preflight (estimated footprint < 10% of
RAM, < half of reclaimable memory, 1-min load < CPU count) passes.

## State point

Fixed for the whole timing series, so that only N changes:

* number density 0.1 sites/Å³ (all-atom-water-like), cubic box, uniform random
  positions, charges uniform on ±0.5 shifted to be exactly neutral;
* `alpha = 0.35 Å⁻¹` (`1/alpha = 2.86 Å`), `rcut = 8.0 Å` (`alpha*rcut = 2.8`,
  real-space truncation `erfc(2.8) = 7.5e-5`), `order = 4`;
* grid spacing 0.8 Å held fixed, odd grid dimensions (no Nyquist plane, so the
  influence function has no ambiguous half-mode);
* one energy+force evaluation with a plan built once, unit prefactor.

## What the numbers establish

See `results/` for the run used in the report. In summary (medians of repeated
calls, fresh process per level, machine under load ~5-6 of 10 CPUs):

* shorter repeat sweeps have medians 6.5 ms at 10³, 82.6 ms at 10⁴ and 656 ms
  at 10⁵. The four-size sweep measured 8.44 ms / 105.4 ms / 723.3 ms / 12.915 s
  through 10⁶ (269³ grid). Its fitted exponent is `1.039 ± 0.054`, R²=0.9947;
  the shorter three-point fits are `0.99–1.03`. Raw peak RSS at 10⁶ is
  1,320,681,472 bytes = 1259.5 MiB = 1.23 GiB (earlier prose rounded it as 1.26 GiB);
* a warm energy/force evaluation allocates **zero** bytes at every size, with
  and without pair corrections, for order 4 and 6;
* no crossover is observed: in the stored fixed-cutoff family PME beats the
  pre-scalarization direct Ewald by 45–462× and an allocation-free scalar control
  by 11–101× over N=500..10,000. In the scale-consistent `rcut = 0.45 L` family
  it beats that control by about 13× even at N=25. A universal crossover location
  is not established. Two reversed English summary lines in `crossover.txt`
  are a reporting typo; the numeric columns show PME winning;
* at fixed grid spacing the relative energy error stays at
  2×10⁻⁵–8×10⁻⁵ and the RMS force error at 7×10⁻⁵–1.3×10⁻⁴ from N = 10³ to
  10⁵, with no trend in N (the force error decreases slightly); the
  grid-refined error and the independent direct-Ewald error agree at that
  level, so the grid — not the particle count — controls accuracy.

Three PME defects were corrected before these measurements: a 3.2 MB per-call
allocation at N=10⁵ (now zero), `ceil(L/rc)` cell counts causing excessive search
(using `floor` reduced candidate pairs from 184M to 78M), and three divisions
per candidate pair (replaced by inverse-box multiplication). Energy-only,
energy+force and charge-gradient calls reuse the plan and allocate 0 B, including
corrections. Even grid dimensions omit Nyquist planes and can change coarse-grid
error by about 5×; odd grids or default power-of-two dimensions with order 6 are
smoother. The later direct-Ewald scalarization in `Electrostatics.jl` is audited
separately in `validation/STATUS.md`; the historical timing columns remain intact.

## What they do NOT establish

* not a comparison with OpenMM or any other engine, and not a GPU result;
* one density, one cutoff, one spline order, one grid spacing, one cell shape;
* timings are single-threaded wall clock on one laptop while other work was
  running: the 1-min load average is printed per level (5–6 of 10 CPUs for the
  stored run) and back-to-back repeats of the same level vary by 1.07–1.26×
  (`results/runs.txt`); medians of a handful of calls, not a statistically
  rigorous benchmark. Absolute times measured earlier under heavier load were
  up to 2× slower, so compare ratios, not absolute seconds;
* the fitted exponent is a local fit over the measured sizes; nothing here says
  it extrapolates to 10⁷ particles or predicts memory-bandwidth behaviour. The
  10⁶ point uses a 269³ (prime-length) FFT grid, which is slower per grid point
  than a smooth length, so that segment's exponent (1.25) is an upper bound;
* `results/accuracy.txt` measures the *difference from a finer grid* and from
  direct Ewald at a 10⁻⁴ per-mode reciprocal truncation; it is not an absolute
  accuracy certificate for arbitrary systems.

## Repeated neutral motif and direct Ewald reference

`repeated_cpu_pme.jl` repeats a deterministic 625-site motif of charges
±0.25 e and one neutral site at a density of 0.1 sites/Å³. It fixes α at
0.35 Å⁻¹, the real-space cutoff at 8 Å, spline order at 4, and the mesh at
23 points per motif along each axis. The Coulomb prefactor is set to one,
so energy and force use e²/Å and e²/Å² before unit conversion. The script
checks direct Ewald convergence on one fundamental motif at reciprocal
indices 11 and 14 with the same real-space cutoff. Translating that motif
to fill the larger cell preserves energy per motif and per-site forces. The
benchmark compares total energy and every force component against those
values. It times three single-threaded evaluations of a reused CPU PME plan
at fixed positions and checks that the force arrays repeat exactly.

Run a small rectangular case from the repository root.

```sh
julia --threads=1 --startup-file=no --project=julia \
  julia/experiments/pme_scaling/repeated_cpu_pme.jl 2 3 4
```

For 10,000,000 sites, a 20 × 20 × 40 array keeps the same mesh spacing
with a 460 × 460 × 920 grid. The macOS guard samples the child's RSS and
system-wide free memory about twice per second. Its defaults require 82%
free memory at launch and stop above 14 GiB sampled RSS or below 22% free.
Julia also reports the actual process RSS high-water mark. Run this case
by itself and retain enough memory for the OS and other applications.

```sh
python3 julia/experiments/pme_scaling/guard_repeated_cpu_pme.py 20 20 40 \
  > /tmp/biology-mm-pme-10m.log 2> /tmp/biology-mm-pme-10m-memory.log
```

## Moving-coordinate NVE check

`repeated_cpu_pme_dynamics.jl` advances a fixed orthorhombic cell with Float64
velocity Verlet and recalculates Julia PME energy and forces at every new position.
The synthetic 625-site motif has 39.948-dalton masses, seeded neutral ±0.25 e
charges and nonzero velocities initialized at a 60 K kinetic temperature. PME
uses the physical Coulomb prefactor, order-four splines, 23 mesh points per tile
edge, screening 0.43 Å⁻¹ and a 9 Å real-space cutoff. The dynamics parameters
reduce the real-space cutoff discontinuity relative to the fixed-coordinate
benchmark. Both runs use the same potential parameters when halving the timestep.

The tool checks initial and final potential energy and all force components against
direct Ewald with reciprocal convergence from 14 to 17 modes per direction.
Large cells repeat the positions, charges, and velocities coherently so the motif
is an independent periodic reference. A symmetry check rejects the comparison
if evolved tile copies differ by more than 1e−9 Å. This synthetic model tests
evolving electrostatics and integration. It contains no short-range repulsion or
chemistry-specific bonded forces. It is useful over the verified short durations.

Run the small experiment and a fresh-process restart from the repository root.
The file stores fixed-model metadata and SHA-256-checked coordinates and velocities
at the first coarse step. Each process recomputes PME forces from its starting state.

```sh
work=$(mktemp -d /tmp/biology-mm-pme-dynamics.XXXXXX)
driver=julia/experiments/pme_scaling/repeated_cpu_pme_dynamics.jl
julia --threads=1 --startup-file=no --project=julia "$driver" \
  1 1 1 64 0.0005 --checkpoint "$work/state.bin" > "$work/run.log"
julia --threads=1 --startup-file=no --project=julia "$driver" \
  --resume "$work/state.bin" 63 > "$work/resume.log"
sed -n 's/^terminal label=coarse //p' "$work/run.log" > "$work/coarse.txt"
sed -n 's/^terminal label=resume //p' "$work/resume.log" > "$work/resume.txt"
test -s "$work/coarse.txt" && cmp "$work/coarse.txt" "$work/resume.txt"
```

For larger jobs on macOS, let coarse and fine run in separate Julia processes
so any retained allocator and FFT memory is returned to the OS between phases.
`--steps` sets the coarse count. `--comparison-steps` selects a prefix in advance,
and the fine run takes twice that count to reach the same elapsed time.
Without this option, the fine run covers the whole coarse trajectory.
`--checkpoint-step` chooses the saved coarse step. The next command resumes
from that step and compares the final position, velocity and force digests and
potential energy. Initialization, integration, direct references and fresh
restart have separate costs. `median_step_s` covers integration and PME.

```sh
guard=julia/experiments/pme_scaling/guard_repeated_cpu_pme.py
python3 "$guard" --dynamics --isolate-phases 20 20 40 \
  --steps 8 --dt-ps 0.0015 --comparison-steps 2 --checkpoint-step 7 \
  --checkpoint "$work/large.bin" --max-phase-seconds 900 \
  > "$work/large.log" 2> "$work/large-memory.log"
python3 "$guard" --dynamics --resume "$work/large.bin" --steps 1 \
  --max-phase-seconds 300 > "$work/large-resume.log" 2> "$work/large-resume-memory.log"
sed -n 's/^terminal label=coarse //p' "$work/large.log" > "$work/large-coarse.txt"
sed -n 's/^terminal label=resume //p' "$work/large-resume.log" > "$work/large-restored.txt"
test -s "$work/large-coarse.txt" && cmp "$work/large-coarse.txt" "$work/large-restored.txt"
```

The large decision was staged on the 625-site motif. Six 2 fs steps over
0.012 ps met the direct Ewald tolerances but exceeded the existing NVE limit
of 1e−4 kJ/mol/atom. Eight 1.5 fs steps at the same elapsed time passed with
a 6.346e−5 kJ/mol/atom band. Halving over the preselected 0.003 ps prefix
reduced the band from 3.190e−6 to 7.867e−7 kJ/mol/atom.

### Working memory

Before the memory change, measured Julia-owned payloads at 100,000 sites
were 94.61 MB in the plan, including 39.44 MB for mesh arrays, 28.80 MB for
cached stencils, 17.56 MB for real-space cells and 8.80 MB for other particle
buffers. Dynamics positions, velocities and forces held 7.20 MB and expanded
charges held 0.80 MB. Process peak RSS was 525.71 MB, including Julia and native
allocations. The `memory` output now separates input, plan, first force and
checkpoint high-water marks. The guard also samples process RSS and system-wide
free memory across each child. Julia array bytes exclude FFTW-owned workspaces.

For 10M sites, recomputing each order-four particle stencil on demand removes
`10,000,000 × 3 × 4 × 3 × 8` bytes (2.682 GiB), and a repeat view replaces the
80 MB expanded benchmark charge vector with the 625 charges of one motif.
Coordinate and force arrays remain Float64. The three dense spectral arrays
still occupy 3.635 GiB for a 460 × 460 × 920 mesh. The force comparison still
checks all components against direct Ewald using one symmetry-checked motif,
and checkpoint I/O writes the state arrays and their hashes without building
another full state. Mesh dimensions, screening, cutoff and acceptance thresholds
are the same. Launch thresholds depend on the measured process budget and host
reserve. The guard stops any child below its 22% free-memory limit by default.

Pilot results on the Apple M5 used one Julia thread. At 625 sites, 64 coarse
steps of 0.5 fs covered 32 fs and halving the step reduced the maximum NVE
deviation from 4.480e−5 to 1.121e−5 kJ/mol/atom. At 1,000,000 sites, four coarse
steps of 2 fs and eight fine steps of 1 fs covered 8 fs. Peak process RSS was
1.713 GiB, coarse median step time was 6.023 s, and the NVE deviation dropped
from 4.903e−5 to 1.224e−5 kJ/mol/atom. The 625-site and 1M checkpoints both
reproduced the terminal positions, velocities, forces, and potential energy
exactly in separate Julia processes.

At 5,000,000 sites with a 460³ grid, two steps of 2 fs and four steps of 1 fs
covered 4 fs. Median integration plus PME time was 17.581 s and 17.588 s per
step, respectively. Peak RSS was 6.23 GiB. The energy band fell from 1.100e−5
to 2.740e−6 kJ/mol/atom. Relative potential error against direct Ewald was at
most 4.748e−5 and the largest force component error was 0.1001 kJ/mol/Å across
all 15 million components at each checked state. The earlier 10M
fixed-coordinate PME evaluation passed. The previous 10M evolving attempt
was held at memory preflight. The separate 5M process restored step one and
reproduced the second step's positions, velocities, forces, and potential energy
exactly.

With particle-local stencils, the 5M calibration reached the exact same
terminal coordinates, velocities, forces, and energy as the prior coarse run.
The largest peak across its isolated phases fell from 6.23 GiB in the old
campaign to 4.94 GiB. At 10M the Julia-owned plan reports 3.904 GB of spectral
arrays, 1.389 GB of spatial arrays, 0.880 GB of particle workspace, and zero
cached stencil bytes. The integrator owns 0.720 GB for positions, velocities,
and forces. The guard separately measures total process RSS and retains the
22% host-memory stop condition.
