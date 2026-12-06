# Fixed-topology Lennard-Jones on Apple Metal

The workload uses one neutral atom type, periodic orthorhombic boundaries, and force-shifted Lennard-Jones interactions. Each atom has mass 39.948 Da, σ = 0.34 nm, and ε = 0.997 kJ/mol. The cutoff is 1.0 nm and the Verlet skin is 0.18 nm. Initial positions are a 0.4 nm lattice with uniform perturbations of up to 0.012 nm per coordinate. The fixed seed also generates velocities in ±0.045 nm/ps per component. Velocity Verlet advances positions and velocities at 1 fs, with one native force evaluation per step after the initial evaluation.

The 200 × 200 × 125 workload has 5,000,000 atoms in an 80 × 80 × 50 nm box at 15.625 atoms/nm³. Smaller lattice shapes have the same density and model. The workload exercises the public Python `GPUVerletPlan` spatial path with force shifting and requires real Metal hardware.

From the repository root, build the native libraries and use a Python environment with NumPy.

```sh
scale_build_dir="$(mktemp -d /tmp/biology-mm-metal.XXXXXX)"
cmake -S native -B "$scale_build_dir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$scale_build_dir" --parallel
export BIOLOGY_MM_LIB_DIR="$PWD/julia/lib"
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python python/benchmarks/laptop_spatial_lj.py --shape 10 10 10 --reference \
  --lattice-reference --warmup 1 --steps 3 --checkpoint /tmp/biology-mm-lj-small.npz
```

Check system memory with macOS `memory_pressure` before the larger run. The checkpoint takes roughly 240 MB of disk at 5 million atoms. The process reports native Metal's recommended GPU working-set size alongside the host memory indicators.

```sh
/usr/bin/time -l python python/benchmarks/laptop_spatial_lj.py \
  --shape 200 200 125 --warmup 2 --steps 40 --lattice-reference \
  --checkpoint /tmp/biology-mm-lj-5m.npz > /tmp/biology-mm-lj-5m.jsonl
```

The script emits one JSON record per event. The step timer includes CPU drifts, kicks, periodic wrapping, neighbor-list checks, GPU force and potential evaluation, and force transfer. It excludes initialization, warmup, full-cell gradient validation, and checkpoint operations. It reports median and p95 measured step latency and simulated ns/day at the stated timestep. Process peak RSS includes plan creation and simulation, with further high-water measurements after validation and restart. RSS measures resident process memory. macOS system memory pressure and Metal's recommended GPU working-set size describe different scopes and do not measure GPU-specific allocation peaks.

For up to 4,096 atoms, `--reference` checks total energy, every force component, and all nine cell-gradient components using a separate Float64 enumeration. At any size, `--lattice-reference` checks the same outputs with a Float64 enumeration of lattice offsets. It first verifies that every atom is within 0.05 nm per axis of its original site under periodic wrapping. This bound guarantees that sites separated by three or more lattice intervals in any axis cannot interact. Every size also checks sampled force vectors against a separate Float64 scan over all atoms. A new plan checks full-array force, energy, and cell-gradient parity at the final coordinates. With `--checkpoint`, the script saves the completed positions, velocities, box, and step count, reloads them, and compares one more step against continuation from the original plan. To continue in a separate process, replace `--shape` with `--restart /tmp/biology-mm-lj-5m.npz`.

The 250 × 200 × 200 case has 10,000,000 interacting atoms in a 100 × 80 × 80 nm box at the same density. This is a perturbed lattice with seeded velocities. A run with two warmup steps and 40 measured steps advances 42 fs total. Keep roughly 0.5 GB of scratch disk space available for the checkpoint.

```sh
scale_run_dir="$(mktemp -d /tmp/biology-mm-lj-10m.XXXXXX)"
python python/benchmarks/laptop_spatial_lj.py --memory-guard \
  --shape 250 200 200 --warmup 2 --steps 40 --lattice-reference \
  --checkpoint "$scale_run_dir/state.npz" > "$scale_run_dir/run.jsonl" &&
python python/benchmarks/laptop_spatial_lj.py --memory-guard \
  --restart "$scale_run_dir/state.npz" --warmup 0 --steps 3 --lattice-reference \
  > "$scale_run_dir/restart.jsonl"
```

`--memory-guard` checks macOS memory before launching and samples child RSS and macOS system-wide free memory about every 0.75 seconds. It stops the child above 12 GiB sampled RSS or below 20% free memory. The benchmark itself emits process high-water RSS after each phase, including the full Float64 oracle and checkpoint reload. Metal also reports a recommended working-set size for GPU resources.

These workloads qualify fixed-topology neutral Lennard-Jones dynamics on a slightly perturbed lattice. A finite-temperature fluid, charged systems, long-range electrostatics, biomolecular force fields, and live Studio insertion require separate measurements.

## Charged lattice with cutoff DSF

Add `--dsf` to combine the same Lennard-Jones model with damped shifted force electrostatics. The box has checkerboard charges of ±0.15 e, zero net charge, damping α = 0.35 nm⁻¹, a 1.0 nm cutoff, and the analytic DSF self-energy. The full Float64 reference evaluates the DSF pair kernel with SciPy's `erfc` and adds the position-independent self-energy. This experiment uses finite-range DSF electrostatics. PME and other long-range models have separate accuracy and performance requirements.

Use a Python environment with NumPy and SciPy for this case. The same `--memory-guard` supervises both commands.

```sh
dsf_run_dir="$(mktemp -d /tmp/biology-mm-dsf-10m.XXXXXX)"
python python/benchmarks/laptop_spatial_lj.py --memory-guard --dsf \
  --shape 250 200 200 --warmup 2 --steps 40 --lattice-reference \
  --checkpoint "$dsf_run_dir/state.npz" > "$dsf_run_dir/run.jsonl" &&
python python/benchmarks/laptop_spatial_lj.py --memory-guard \
  --restart "$dsf_run_dir/state.npz" --warmup 0 --steps 3 --lattice-reference \
  > "$dsf_run_dir/restart.jsonl"
```

The saved state carries the model selection. For an exhaustive Float64 all-pairs check, use `--dsf --shape 16 16 16 --warmup 1 --steps 3 --reference --lattice-reference`.

## Compact resident stepping

See [measured phase profiles](PHASE_PROFILE.md) and [engine model contracts](ENGINE_CONTRACTS.md).
The compact spatial SDK plan accepts `run_batched_steps(..., resident=True)` on
Apple Metal. It reports the resident and host step counts. Binding a new
library is required. The default remains Float64 host integration with Metal
forces. The device path uses compensated coordinate and momentum updates and
checks each proposed drift before it can use the current candidate list.
An unsafe proposal returns the last completed step, and the host advances
that step with a fresh force evaluation. A malformed or unsupported native
segment leaves the supplied state unchanged for host fallback.

Compare the two paths under the same model, timestep and initial state.

```sh
export PYTHONPATH="$PWD/python"
run_dir="$(mktemp -d)"
python python/benchmarks/laptop_resident_verlet.py --memory-guard \
  --shape 250 200 200 --batches 4 --batch-steps 8 --reference --mode host \
  --save "$run_dir/host.npz" > "$run_dir/host.log"
python python/benchmarks/laptop_resident_verlet.py --memory-guard \
  --shape 250 200 200 --batches 4 --batch-steps 8 --reference --mode resident \
  --compare-host "$run_dir/host.npz" > "$run_dir/resident.log"
```

Pass `--dsf` to both commands for the cutoff DSF model. Timing samples include
whole batch calls and copy costs. The independent energy, force and cell
reference runs after the timed window. The reported energy drift samples
batch boundaries. Run without competing large GPU or CPU workloads.

The 24 GiB Apple M5 ran two warmup steps and four measured batches of eight
1 fs steps per path. Every measured resident step ran on the GPU.

| 10M model | Host p50 / p95, s/step | Resident p50 / p95, s/step | Host / resident peak RSS, GiB |
| --- | --- | --- | --- |
| LJ | 0.595 / 0.597 | 0.440 / 0.447 | 3.24 / 3.94 |
| LJ and cutoff DSF | 0.636 / 0.642 | 0.474 / 0.487 | 3.46 / 3.62 |

The largest final resident-to-host position and velocity differences across
the two fixtures were 3.66e−9 nm and 1.38e−7 nm/ps. Independent Float64
force-component errors were at most 0.00604 kJ/mol/nm using the same force
acceptance bounds as the host benchmarks. These measurements use a perturbed
lattice and prove the listed short-range models at their stated density and step.

## Custom physics through the SDK and Studio

[`laptop_custom_physics.py`](laptop_custom_physics.py) provides two named
benchmarks. The SDK runs a trusted local Python callback for a pinned
crystal with harmonic springs and a periodic substrate. The Studio case
registers a Float64 session and evaluates a radial pair expression through
the local REST API at fixed coordinates.

```sh
PYTHONPATH=python python python/benchmarks/laptop_custom_physics.py sdk --shape 250 200 200
PYTHONPATH=python:studio/backend python python/benchmarks/laptop_custom_physics.py studio --shape 100 100 100
```

Use `--help` for input shapes and SDK step counts. Run large jobs one at a
time with the SDK and Studio dependencies available in the Python environment.

## Live insertion in the Studio backend

The separate insertion workload starts with two vacant sites in the same lattice. It submits a neutral bonded pair through `POST /api/sessions/{sid}/molecules` while the Studio manager's normal worker is advancing the host. The atoms have supplied velocities, masses of 32 and 36 Da, and a harmonic bond with rest length 0.39 nm. The bonded pair is excluded from the nonbonded evaluation. The benchmark uses an in-process ASGI test client, with two steps of session history and no connected viewer.

Use a Python environment with the Studio backend dependencies, then run from the repository root.

```sh
export PYTHONPATH="$PWD/python:$PWD/studio/backend${PYTHONPATH:+:$PYTHONPATH}"
python python/benchmarks/laptop_spatial_insert.py --shape 40 50 50
/usr/bin/time -l python python/benchmarks/laptop_spatial_insert.py \
  --shape 200 200 125 > /tmp/biology-mm-lj-insert-5m.jsonl
```

The 5M case inserts into 4,999,998 existing atoms and then observes at least three more playback ticks. The script measures process RSS immediately before insertion and peak RSS through commit, the HTTP reply, and continued playback. HTTP latency includes lock wait, frame publication, and benchmark instrumentation. Separate fields report the engine's insertion time and time spent instrumenting the commit. After closing the live session, the script rebuilds a fresh spatial Metal plan from the exact committed state and independently adds the harmonic bond. It compares energy and every force component immediately after insertion and after the first playback tick. The latter comparison also checks positions and momenta. Both plans must report the spatial streaming path.
