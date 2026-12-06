# Authored AMBER aqueous verification

## Extended multi-system stability campaign

Run the following in the clean Python 3.12 environment described below. The
runner uses independent source systems constructed with OpenMM, compares
same-coordinate energies and all force components, verifies the decoded force
inventory, minimizes and prepares each system, then advances two fixed-cell
NVE paths from the same exported state at a timestep and its half. PDB and XTC
are read back. A fresh AMBER restart continues the last coarse step.

```sh
export PYTHONPATH=python:studio/backend
work="$(mktemp -d)"
runner=studio/backend/examples/molecular_campaign.py
python "$runner" --fixture molecular_campaign_aqueous:water_ions_fixture --output "$work/water" \
  --dt-ps 0.001 --lj-switch-width-nm 0.1
# This baseline writes the prepared state and reports the default-PME convergence failure.
python "$runner" --fixture molecular_campaign_aqueous:neutral_tracer_fixture --output "$work/tracer-default" \
  --dt-ps 0.001 --lj-switch-width-nm 0.1
python "$runner" --fixture molecular_campaign_aqueous:neutral_tracer_fixture --output "$work/tracer-tight" \
  --dt-ps 0.001 --lj-switch-width-nm 0.1 --ewald-error-tolerance 1e-6 \
  --prepared-from "$work/tracer-default"
python "$runner" --fixture molecular_campaign_peptide:make_fixture --output "$work/peptide" \
  --dt-ps 0.001 --lj-switch-width-nm 0.1
python "$runner" --fixture molecular_campaign_membrane:make_fixture --output "$work/membrane" \
  --duration-ps 5 --dt-ps 0.001 --warmup-ps 0.5 --temperature-k 323 \
  --min-iterations 1000 --max-wall-seconds 3480 --lj-switch-width-nm 0.1
python studio/backend/examples/authored_amber_nvt.py --preparation-ps 25 --output "$work/nvt"
python studio/backend/examples/authored_amber_nvt.py --preparation-ps 25 \
  --dt-ps 0.0005 --output "$work/nvt-fine"
python studio/backend/examples/authored_amber_nvt.py --preparation-ps 25 \
  --production-ps 40 --dt-ps 0.00025 --seeds 17 29 43 --output "$work/nvt-replicates"
```

The three smaller models use 20 ps per timestep with a 1 fs coarse step.
The water and ion fixture uses flexible TIP3P with an AMBER NaCl ion pair.
The neutral tracer is an explicitly synthetic torsional solute. The capped
alanine uses ff14SB/TIP3P. The membrane provider makes a small periodic,
hydrated lipid21/TIP3P DPPC patch from OpenMM's bundled bilayer coordinates,
with a separately parameterized reference and a seam-relaxation preparation.
Its short patch trajectories qualify this finite geometry and force field.

The explicit LJ switch begins 0.1 nm below the periodic cutoff. The tracer also
requests a PME error tolerance of 1e-6. The runner applies these choices to the
independent system, API session and fresh restart. Supply the same numerical
options when reloading AMBER coordinate files, which contain no solver
settings. Without the switch, the 20 ps water and tracer runs passed force and reload checks but
failed the preselected NVE timestep-halving ratio. The unswitched LJ energy has
a discontinuity at the cutoff. A switched 1 ps water pilot passed the ratio
at 1 fs and 0.5 fs. The separate finer-timestep pilot and original unswitched
results remain part of the evidence.

The NVE acceptance criteria are declared in `molecular_campaign.py`.
Inspect `report.json` for energy excursions, their coarse-to-fine ratio,
sampled forces and local trajectory checks, even when a case fails. The NVT
check reports kinetic-temperature moments and descriptive time-block
variation from the authored BAOAB path. These fixed-cell, unconstrained
stability runs do not establish equilibrium observables, pressure, NPT,
membrane transport, or biochemical efficacy.

The runner writes an atomic report after preparation and after the coarse
path. Use `--prepared-from <previous-output>` with a new output directory to
reuse validated coordinates and velocities after an interrupted run. The
runner compares the full topology payload, excluding only the timestamped
AMBER header, and revalidates the saved state at the first sample. Use the
same integration and nonbonded options to resume a prior run. The tracer
accuracy comparison deliberately changed the PME tolerance while reusing the
original prepared state. PDB validation checks
the written atom names directly because OpenMM normalizes some names on
readback, including methyl hydrogens in NME. OpenMM separately checks element
order and coordinate precision.

On the 24 GiB Apple M5, the 20 ps switched water/ion and capped-alanine
trajectories passed at 1 fs and 0.5 fs. Their maximum sampled NVE excursions
per atom were 0.02740 → 0.008568 kJ/mol and 0.03014 → 0.007212 kJ/mol. The
176-site synthetic tracer at the default PME tolerance of 5e-4 passed force
and reload checks but failed the 0.400 excursion ratio ceiling at 0.439731.
From the same prepared state, an independent integrator produced ratios of
0.305649 on the original in-memory source model and 0.400233 on the exact
decoded AMBER model. Tightening the PME tolerance to 1e-6 with the same
prepared coordinates, velocities, force-field parameters and cutoff gave
0.031261 → 0.010739 kJ/mol/atom at 1 fs and 0.5 fs over 20 ps each. The ratio
of 0.343518 passed. The independent sampled force error peaked at 5.81e-5
kJ/mol/nm and the relative norm at 3.42e-8. Export readback and a fresh
restart passed. Public steps averaged 6.67 and 6.61 ms, the campaign took
401 s, and peak process RSS was 0.161 GiB. The default-tolerance result
remains outside the qualified tracer convergence set.

The 3,520-site hydrated DPPC patch passed 5 ps each at 1 fs and 0.5 fs. Its
maximum sampled NVE excursion dropped from 0.006567 to 0.001217 kJ/mol/atom.
Independent same-coordinate force components agreed within 0.000234
kJ/mol/nm. The recovered run used the original prepared coordinates and
velocities, then passed PDB/XTC readback and a fresh AMBER next-step check.
Measured public-step intervals averaged 69.2 and 75.9 ms per step. The whole
recovered campaign took 1,177 s and peaked at 0.314 GiB process RSS.

The 188-site water/ion NVT check used 25 ps of preparation and 20 ps of
observation at each timestep. At a 300 K bath, the sampled kinetic means
were 289.04 K at 1 fs and 305.12 K at 0.5 fs. Descriptive 2 ps block standard
errors were 3.31 K and 1.71 K. The same-noise step anchor agreed with the
independently parameterized OpenMM force evaluator within 3.51e-8 nm/ps
at both timesteps. Three 0.25 fs replicates with independent seeds
17, 29 and 43 used 25 ps preparation and 40 ps observation per seed. The
means were 296.72, 298.35 and 300.57 K. The pooled mean was 298.55 K, with a
1.39 K uncertainty estimate from the larger of the 5 ps batch and replicate
standard errors. The kinetic-temperature standard deviation was 0.924 times
the canonical prediction. The prespecified mean and standard deviation checks passed
for this water/ion configuration. Other systems, configurational observables
and longer equilibration times require separate validation.

## Solvated protein–ligand workflow

The offline fixture uses the checked-in 1XEP lysozyme–catechol AMBER parameters.
The preparation keeps the authored solute masses, charges, bonded terms, LJ
pair coefficients, exclusions and scaled 1–4 terms. It adds flexible TIP3P
water and eight chloride counterions with deterministic placement. The default
0.6 nm padding on each face gives 1.2 nm solute-image clearance before motion
with a 1 nm PME real-space cutoff. The solvent model and source hashes are
recorded in `provenance.json`. [Structure and experimental provenance](https://www.rcsb.org/structure/1XEP)

Run from the repository root in the Python 3.12 environment below.

```sh
run_dir="$(mktemp -d)"
PYTHONPATH=python:studio/backend python studio/backend/examples/molecular_campaign_protein_ligand.py \
  --output "$run_dir"
```

The script uploads the periodic topology and coordinates through Studio,
minimizes the cell at fixed volume, and uses seeded BAOAB for 0.5 ps of
preparation with a friction of 0.5 ps⁻¹. It then starts both 1 ps NVE trajectories from the saved AMBER
state at 1 fs and 0.5 fs. Both use an explicit LJ switch from 0.9 to 1.0 nm and
PME tolerance `1e-6`. The report includes independent same-coordinate comparisons,
one-step checks, energy drift, ligand contact and ring geometry, PDB/XTC
readback, and a continued step from a fresh AMBER restart upload. The default
0.05 ps output interval fits the Studio history budget for this cell. Increase
the interval when extending runs to retain the full export window.

The default run passed on an Apple M5 with 15,643 sites. The sampled NVE
energy excursion decreased from 0.0031692 to 0.00086347 kJ/mol/site with
timestep halving, a ratio of 0.2725 against a limit of 0.4. Across six production
frames, the largest same-coordinate force-component error was 0.0000591
kJ/mol/nm. The nearest sampled ligand–protein contact stayed within
0.2585–0.2851 nm, with maximum ligand ring-bond change 0.00718 nm.
Both trajectories exported 23 verified frames. AMBER reload and a continued
step passed. Wall time was 30.3 minutes with 0.747 GiB peak process RSS while
verification jobs also ran. [Measured parameters and provenance](1xep_protein_ligand_manifest.json)

Use `--help` for the physical settings and `--prepared-from` with the original
options to reuse the exact-topology prepared checkpoint. The short, fixed-cell
workflow checks numerical stability and local ligand association over the
sampled window. During the 0.5 ps preparation at a 298 K bath, the mean
temperature rose from 145.65 K in the first 0.1 ps block to 177.34 K in the final
block. Equilibrium binding and solvent observables require longer preparation
and sampling with separate convergence checks.

## 1XEP thermal continuation

Continue the exact saved state with seeded fixed-cell BAOAB and prespecified
kinetic, structural, and block-stationarity checks. The workflow saves restart
checkpoints and optional XTC trajectories by replica. [Thermal continuation command](PROTEIN_THERMAL_CONTINUATION.md)

## 1XEP binding sampling audit

The binding sampling command checks the original catechol trajectories for
reversible pocket-to-bulk sampling and pocket rotamer coverage. Both 1 ps
paths stayed in the pocket with zero bulk visits. A binding free energy remains
undefined from these runs. [Reproduction, measured results and convergence requirements](PROTEIN_BINDING_CONVERGENCE.md)

## Short aqueous example

Run from the repository root in a Python 3.12 virtual environment.

```sh
python3.12 -m venv .venv-authored
. .venv-authored/bin/activate
python -m pip install -r studio/backend/requirements.txt openmm==8.6.1 parmed==4.3.1
run_dir="$(mktemp -d)"
PYTHONPATH=python:studio/backend python studio/backend/examples/authored_amber_experiment.py \
  --output "$run_dir"
```

The same setup was verified in a fresh Python 3.12 environment created with
`uv venv`. For that setup use `uv pip install --python <venv>/bin/python`
with the same requirements and pinned force-field packages. The generated
report records the resolved versions used by the experiment.

The experiment constructs an independent OpenMM System and converts it to AMBER.
The periodic fixture contains flexible three-site water, a synthetic four-site
torsional solute with scaled Coulomb and Lennard–Jones 1–4 interactions, and a
neutral probe. All parameters, the seed, and the starting geometry are in
`authored_amber_experiment.py`. The report records package versions and SHA-256
hashes of the generated topology and restart files.

The public Studio ASGI API loads the raw pair and minimizes its potential.
`POST /api/sessions/{id}/minimize` accepts a force tolerance and an iteration
cap and reports the observed RMS force and whether it meets the request.
The operation retains velocities, time and step count, and resets the
scrub history and energy-drift baseline at the minimized state.
OpenMM separately prepares a short seeded Langevin segment. A new public Studio
session loads those coordinates and velocities and runs fixed-cell NVE with an
undamped 0.25 fs step and flexible bonds. The script evaluates energy and every
force component against the independently constructed System, and compares the
production positions and velocities with a separate velocity Verlet loop. Both
evaluators use OpenMM Reference for forces. The comparison tests AMBER model
fidelity, state handling, and integration.

The output contains PDB and XTC files, AMBER inputs, recovery coordinates and
velocities, and `report.json`. OpenMM reads back the exported PDB. The XTC
reader verifies cell vectors, coordinates within format precision, and irregular
frame times. Loading the final coordinates and velocities into a new session
reproduces the next NVE step within ASCII restart precision. The new session has
its own step counter. The report carries the original run length and timestep.

The model's probe distance and solute torsion describe a short, correlated
trajectory. The fixture does not supply experimental force-field validation,
converged equilibration, binding affinity, or an equilibrium confidence
interval. The tested Studio authored path supports a fixed orthorhombic cell,
flexible bonded terms, and PME. Constraints, virtual sites, pressure or stress
reporting, and NPT on authored sessions are outside this workflow.

## Picosecond stability and timestep convergence

Run the matched-duration stability check in the same environment.

```sh
run_dir="$(mktemp -d)"
PYTHONPATH=python:studio/backend python studio/backend/examples/authored_amber_stability.py \
  --output "$run_dir"
```

The same 176-site aqueous model is minimized through Studio and prepared for
0.5 ps at 298 K using seeded OpenMM Langevin dynamics. Two fresh public
Studio sessions import the same prepared restart and run fixed-cell NVE for
2 ps each. The 1 fs and 0.5 fs paths take 2,000 and 4,000 steps, respectively.
A separate OpenMM context uses the original independently constructed force
field and an explicit synchronized velocity Verlet integrator. The check
compares every force component and potential energy at the same initial,
midpoint and terminal coordinates. It also restarts the reference integrator
from Studio's initial and midpoint states and compares positions and velocities
after each synchronized 0.01 ps window. The continuously integrated reference
reports its own NVE band and pointwise separation over 2 ps. Small differences
between the serialized models can grow in these coupled trajectories, so the
pointwise long-horizon differences are descriptive. Both evaluators use OpenMM
Reference, so the check exercises serialization, dynamics and the Studio API.

The report saves the sampled energy and temperature bounds, along with probe
distance and torsion cosine sampled every 0.01 ps. The NVE excursion is the
maximum sample deviation from the initial energy per atom. The finer step
must reduce this excursion at the same physical duration. The report also
records seed, input SHA-256 hashes, full-state numerical errors and wall time.

The two trajectories share the same initial condition for numerical comparison.
Five 0.4 ps blocks summarize within-trajectory variability for each observable.
The descriptive block standard error treats those block means as independent;
the adjacent-block correlation is reported because the five blocks can remain
correlated. The short synthetic trajectories establish stability for this
fixture and time horizon. Equilibrium uncertainty needs independently prepared
replicates and longer statistical sampling.

On the Apple M5, halving the step reduced the sampled Studio energy excursion
from 0.030265 to 0.007812 kJ/mol/atom. The separate OpenMM comparison showed a
similar ratio of 0.2584. The largest same-coordinate force component difference
was 5.86e−5 kJ/mol/nm. The synchronized short windows agreed within 3.26e−10 nm
in position and 9.50e−8 nm/ps in velocity. The fine-run probe distance averaged
0.402 nm with a descriptive block standard error of 0.013 nm and adjacent-block
correlation of 0.45.
