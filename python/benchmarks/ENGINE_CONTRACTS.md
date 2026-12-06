# Engine contracts and verification

## Model and state contracts

| Path | Supported model and boundary conditions | Integration and reporting |
| --- | --- | --- |
| Compact Metal Verlet | Fixed-topology LJ or cutoff DSF, orthorhombic minimum images, pair exclusions. The compact route rejects scaled 1–4 pairs. | Opt-in resident stepping for unbonded systems. The host checks the initial list, the device checks each candidate drift, and the host handles a step that needs new tiles. `eval` reports the full cell derivative when requested. |
| Studio authored AMBER | Flexible fixed-charge bonds, angles, torsions and authored 1–4 terms. OpenMM Reference NoCutoff for vacuum or PME electrostatics with LJ cutoff and dispersion correction in a fixed orthorhombic cell. | Authored-force minimization, fixed-cell dynamics and retained restart velocities. Zero target temperature selects undamped Verlet. Positive temperature and friction select BAOAB. Authored pressure, stress, force-model replacement, constraints, virtual sites and NPT are unavailable. |
| Julia PME dynamics benchmark | Scalar-charge PME for a periodic, replicated neutral synthetic motif, with an independent direct Ewald check. | Evolving positions and velocities, matched-duration timestep checks and recoverable checkpoints. This does not benchmark a complete solvated force field, a GPU PME integrator or an equilibrium ensemble. |
| Studio radial spline | Force-shifted radial potential and fixed active atom count in a Float64 session. The pair helper streams bounded CPU batches across periodic boundaries. | The displayed potential and force describe the same shifted spline. Compact and dynamic-topology sessions reject this replacement. |
| Trusted local SDK callback | The author supplies energy and forces and is responsible for their consistency. | Arbitrary callback complexity and cell derivatives depend on the supplied model. The scale test covers a specific harmonic spring and substrate model. |

The fixed-charge Metal and authored paths use nm, ps, daltons, kJ/mol and
kJ/mol/nm when the session uses MD units. The PME experiment uses Å and states
its energy and force conversion in the report. Cutoff DSF and PME have distinct
electrostatic Hamiltonians. Tightening a cutoff, damping parameter, mesh spacing
or timestep requires an accuracy and convergence check for the target system.

Authored AMBER uploads default to 0.5 fs and accept an explicit timestep
in ps. Standard periodic PME uploads can request `ewald_error_tolerance`
between 0 and 0.5, exclusive. OpenMM's default is 5e-4. A tighter tolerance
changes numerical accuracy and computational cost while preserving the
authored parameters and selected cutoff. The force-model metadata records
the effective tolerance and any explicit `lj_switch_nm` setting. A fresh
AMBER reload needs both choices supplied again. In-session snapshots preserve
thermostat parameters and RNG state for reproducible continuation. AMBER
coordinate exports carry positions, available velocities and box data.

Native `GPUVerletPlan.eval` returns the fixed-fractional cell derivative
`G[a,b] = ∂U/∂H[a,b]`, with lattice vectors as columns of `H`. Studio combines
configurational contributions in `W[a,b] = Σ_i r[i,a] F[i,b]`. The conversion
is `W = -H Gᵀ`. With an infinitesimal strain applied on the left of `H`, the
fixed-fractional energy derivative is `∂U/∂strain[a,b] = -W[b,a]`.
Studio's `stress_zz` is the configurational `Wzz / V` with positive sign for
repulsion along z. A thermodynamic pressure includes kinetic contributions.
Authored sessions and Studio states with an external field or additional bias
return null when a complete cell derivative is unavailable. The existing
`atomic-stress` coloring channel is a visualization scalar.

## Reproduce

The authored Studio examples include a 1XEP lysozyme–catechol workflow with the
committed protein and ligand parameters, flexible TIP3P, chloride neutralization,
and explicit fixed-cell preparation and dynamics. It records the generated and
source topology provenance and checks independent same-coordinate forces and
energies, PDB/XTC readback and AMBER restart. The 15,643-site check passed
one-ps paired NVE trajectories at 1 and 0.5 fs, after short thermal preparation.
[Protein–ligand command and measurements](../../studio/backend/examples/README.md#solvated-proteinligand-workflow)

Run the commands from the repository root. Build the native bridge with
`cmake -S native -B <build-dir>` and `cmake --build <build-dir> --parallel`.
Use an Apple Metal device for the compact path. On a clean Python 3.12
environment, install the SDK and Studio dependencies. The authored example
documents the pinned OpenMM and ParmEd versions, input hashes and recovery files.

- [Metal step timing, independent force validation and restart](README.md)
- [Authored AMBER aqueous research example](../../studio/backend/examples/README.md)
- [Julia PME evaluation and dynamics commands](../../julia/experiments/pme_scaling/README.md)

For each engine/model change, verify energy, all Cartesian force components and
the cell derivative where supported at identical states. Exercise exclusions,
periodic images, force-shift continuity, one complete step, trajectory
continuation and an independent physical oracle. Compare different timesteps
at the same elapsed simulation time. Save XTC when irregular frame spacing
matters. DCD replay uses a constant frame interval.
