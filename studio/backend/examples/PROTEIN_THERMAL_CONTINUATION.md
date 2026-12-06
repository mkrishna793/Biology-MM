# 1XEP thermal continuation

Run the [solvated 1XEP workflow](README.md#solvated-proteinligand-workflow)
first. Use its completed output directory as `prepared_run`. The continuation
checks the authored input hashes and reloads the saved positions, velocities,
box, and force field. It uses fixed-cell BAOAB at 298 K with 0.5 ps⁻¹ friction,
0.5 fs steps, a 0.9–1.0 nm LJ switch, and PME error tolerance `1e-6`.

```sh
export PYTHONPATH=python:studio/backend
thermal_dir="$(mktemp -d)"
python studio/backend/examples/protein_thermal_continuation.py \
  --source "$prepared_run" --output "$thermal_dir" \
  --platform Reference --burn-ps 4 --measure-ps 4 \
  --dt-ps .0005 --sample-ps .05 --block-ps 1 \
  --seeds 17 29 43 --workers 3 --wall-seconds 16500 --save-coordinates
```

The three replicas share one prepared configuration and use separate
thermostat noise streams. Each discards 4 ps and measures 4 ps. The report
compares kinetic temperature and variance with the canonical distribution.
It checks fixed first and second measurement halves for changes in potential
energy per site, Cα RMSD, protein-aligned ligand RMSD, and the ligand hydration
shell. The diagnostics retain fixed 1 ps blocks and require them to resolve
the measured autocorrelation. The protocol file records the predeclared
limits. Passage is specific to the chosen observables and window.

Each complete analysis block persists the thermostat checkpoint and accumulated
measurements. A clean wall-limit stop also retains the latest complete sample.
Run the command again with the same arguments, source, output directory, and
OpenMM platform to resume from the saved checkpoint. The run exports final
positions, velocities, and box in NPZ format. With `--save-coordinates`, it
also exports an XTC trajectory for each seed. Force
and energy comparisons with Reference run at the initial and final coordinates.

Reference is the validated platform for this workflow. On the test M5,
OpenMM CPU6 evaluated the same 1XEP preparation and three production snapshots
with maximum force-component errors of 0.0333–0.0545 kJ/mol/nm. All four
exceeded the existing 0.003 kJ/mol/nm component limit. Its resident pilot cost
0.055 s/step versus 0.520 s/step on Reference. The shorter CPU pilot exercises
a different numerical precision regime. Use Reference for the command above.

Thermal stationarity and reversible ligand association have separate sampling
requirements. [Binding sampling audit](PROTEIN_BINDING_CONVERGENCE.md)
