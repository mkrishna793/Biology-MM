# 1XEP binding sampling

The paired 1XEP workflow generated two 1 ps trajectories from one prepared
state. The original authored parameters, explicit LJ switch, fixed solvent
cell and PME tolerance are recorded in the [workflow manifest](1xep_protein_ligand_manifest.json).

```sh
PYTHONPATH=python python studio/backend/examples/molecular_campaign_protein_binding.py \
  "$run_dir" --output "$(mktemp -d)/binding-audit.json"
```

The audit uses all evenly spaced saved frames at 0.05 ps intervals. The pocket
mask requires a nearest protein–catechol heavy-atom contact at most 0.45 nm
and changes of at most 0.25 nm in all three distances from the ligand heavy-atom
centroid to the crystallographic pocket Cα anchors. The geometric bulk mask
requires all such contacts to be at least 1.0 nm. All distances use periodic
minimum images. The audit reports visits within each path without joining paths at
their boundaries. The audit requires at least two independent paths with five
basin transitions in each direction per path as a prerequisite for direct equilibrium
population analysis.

Each measured path had 21 pocket frames, zero bulk frames and zero transitions
in either direction. Both paths shared their prepared state. Val103 χ1 and
Leu118 χ1 and χ2 stayed in their respective starting rotamer bins. Published
work on the polar cavity observed alternate Val103 and Leu118 rotamers in
catechol and 3-chlorophenol crystal structures and sampled those conformations
with umbrella restraints. The audit reports an undefined binding free energy
for these trajectories. [Measured audit](1xep_binding_sampling_audit.json) · [Primary polar-cavity binding study](https://pmc.ncbi.nlm.nih.gov/articles/PMC2788029/)

To audit completed thermal continuations from the same prepared checkpoint,
use the saved thermal results directory with `--thermal`.

```sh
PYTHONPATH=python python studio/backend/examples/molecular_campaign_protein_binding.py \
  "$run_dir" --thermal "$thermal_dir" --output "$(mktemp -d)/thermal-binding-audit.json"
```

This path expects the authored catechol complex with six carbon and two oxygen
heavy atoms, matched precursor topology and restart hashes, fixed periodic box,
the reported completed step schedule, and one saved XTC per seed. It checks the
initial coordinates against the shared restart. Burn includes its endpoint.
Measurement and its two non-overlapping halves report their own pose and
rotamer coverage without joining transitions across halves or seeds. Thermal
branches from this experiment share one prepared lineage even with distinct
thermostat noise. The analysis preserves that lineage and reports coverage
separately from thermal equilibration or binding convergence.

An absolute free-energy calculation can instead use restrained double
decoupling of the original catechol with separate restrained pocket and bulk
TIP3P legs. The physical endpoint retains the complete authored force field.
The intermediate states need separately verified PME electrostatic decoupling
and soft-core LJ, including consistent exceptions, intraligand interactions
and long-range terms. Use well-conditioned positional and orientational
restraints, their attach/release free energies, the 1 M standard-state
correction, and separate checks of binding modes and pocket rotamers. MBAR can
combine equilibrated, overlapping states. Statistical uncertainty must account
for correlation and variation across independent starts. [Restraint and standard-state derivation](https://pubs.acs.org/doi/10.1021/jp0217839) · [MBAR derivation](https://pmc.ncbi.nlm.nih.gov/articles/PMC2671659/)

Schedule proposals should predeclare sampling extensions, adjacent-state
overlap, effective sample sizes, confidence interval, independent-start
agreement and sensitivity to extending the trajectories. The SDK’s standalone
soft-core nonbonded factor does not implement this authored PME decoupling
path. At 0.52 seconds per Reference step, an exploratory allowance of 24
windows across both legs, two starts and 50 ps per window at 0.5 fs alone
would take about 29 serial days before setup, analysis or extensions. This
estimate is a cost illustration. A converged estimator for the original ligand
requires both the validated Hamiltonian path and adequate sampling.
