"""Evaluate authored, fixed-charge AMBER topology/restart pairs with OpenMM."""

from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np


class AuthoredAmberError(ValueError):
    """The uploaded pair is invalid or outside the authored AMBER model."""


# OpenMM's reader can skip unknown sections. Restrict the upload contract to
# standard fixed-charge AMBER fields and metadata understood by this adapter.
_AMBER_FLAGS = frozenset("""
    TITLE POINTERS ATOM_NAME CHARGE ATOMIC_NUMBER MASS ATOM_TYPE_INDEX
    NUMBER_EXCLUDED_ATOMS NONBONDED_PARM_INDEX RESIDUE_LABEL RESIDUE_POINTER
    BOND_FORCE_CONSTANT BOND_EQUIL_VALUE ANGLE_FORCE_CONSTANT ANGLE_EQUIL_VALUE
    DIHEDRAL_FORCE_CONSTANT DIHEDRAL_PERIODICITY DIHEDRAL_PHASE SCEE_SCALE_FACTOR
    SCNB_SCALE_FACTOR SOLTY LENNARD_JONES_ACOEF LENNARD_JONES_BCOEF
    BONDS_INC_HYDROGEN BONDS_WITHOUT_HYDROGEN ANGLES_INC_HYDROGEN
    ANGLES_WITHOUT_HYDROGEN DIHEDRALS_INC_HYDROGEN DIHEDRALS_WITHOUT_HYDROGEN
    EXCLUDED_ATOMS_LIST HBOND_ACOEF HBOND_BCOEF HBCUT AMBER_ATOM_TYPE
    TREE_CHAIN_CLASSIFICATION JOIN_ARRAY IROTAT SOLVENT_POINTERS
    ATOMS_PER_MOLECULE BOX_DIMENSIONS RADIUS_SET RADII SCREEN IPOL
    RESIDUE_CHAINID RESIDUE_NUMBER RESIDUE_ICODE ATOM_NUMBER OCCUPANCY
    BFACTOR ATOM_ELEMENT
""".split())


def _check_topology_flags(prmtop_bytes):
    flags = set()
    section = None
    for line in prmtop_bytes.splitlines():
        if line.startswith(b"%FLAG "):
            section = line.split()[1].decode("ascii")
            if section not in _AMBER_FLAGS:
                raise AuthoredAmberError(f"Unsupported authored AMBER topology section {section}")
            if section in flags:
                raise AuthoredAmberError(f"Duplicate authored AMBER topology section {section}")
            flags.add(section)
        elif section == "IPOL" and line.strip() and not line.startswith(b"%"):
            if any(int(value) != 0 for value in line.split()):
                raise AuthoredAmberError("Authored AMBER polarizable topologies (IPOL) are unsupported")
    scales = {"SCEE_SCALE_FACTOR", "SCNB_SCALE_FACTOR"}
    if flags & scales and not scales <= flags:
        raise AuthoredAmberError("Authored AMBER 1–4 scaling requires both SCEE and SCNB factors")
    return "BOX_DIMENSIONS" in flags


def _create_openmm_context(mm, system, integrator, requested: str = "Reference"):
    """Create an OpenMM Context on `requested` platform (`auto` falls back CUDA -> OpenCL -> CPU -> Reference)."""
    req = str(requested or "Reference").strip()
    available = {
        mm.Platform.getPlatform(i).getName(): mm.Platform.getPlatform(i)
        for i in range(mm.Platform.getNumPlatforms())
    }
    if req.lower() == "auto":
        last_exc: Exception | None = None
        for candidate in ("CUDA", "OpenCL", "CPU", "Reference"):
            if candidate not in available:
                continue
            plat = available[candidate]
            props = {"Precision": "mixed"} if candidate in ("CUDA", "OpenCL") else {}
            try:
                return mm.Context(system, integrator, plat, props) if props else mm.Context(system, integrator, plat)
            except Exception as exc:
                last_exc = exc
        raise AuthoredAmberError(f"Failed to initialize any OpenMM platform: {last_exc}")

    for name, plat in available.items():
        if name.lower() == req.lower():
            props = {"Precision": "mixed"} if name in ("CUDA", "OpenCL") else {}
            return mm.Context(system, integrator, plat, props) if props else mm.Context(system, integrator, plat)
    raise AuthoredAmberError(f"Requested OpenMM platform '{requested}' is not available (found: {sorted(available)})")


class AuthoredAmberModel:
    """Fixed-topology classical AMBER physics in nm, kJ/mol, and daltons.

    Nonperiodic systems use untruncated vacuum electrostatics and LJ. Periodic
    systems use PME electrostatics (orthorhombic or triclinic) and OpenMM's
    cutoff LJ with dispersion correction. Supports double-precision Reference
    for validation as well as multi-core CPU / GPU (OpenCL/CUDA), optional
    HBonds constraints + HMR, and NPT MonteCarloBarostat.
    """

    def __init__(
        self,
        mm,
        unit,
        system,
        positions,
        velocities,
        box,
        prmtop_bytes,
        cutoff,
        lj_switch_nm=None,
        *,
        platform: str = "Reference",
        constraints: str = "none",
        hydrogen_mass_amu: float | None = None,
        pressure_bar: float | None = None,
        semi_isotropic: bool = False,
        temperature_k: float = 300.0,
    ):
        self._mm = mm
        self._minimize_context = mm.LocalEnergyMinimizer.minimize
        self._unit = unit
        self._system = system
        self.positions_nm = positions
        self.velocities_nm_ps = velocities
        self.box_nm = box
        self.periodic = box is not None
        self.n_atoms = system.getNumParticles()
        self.masses_dalton = np.array([
            system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(self.n_atoms)
        ])
        if np.any(~np.isfinite(self.masses_dalton)) or np.any(self.masses_dalton <= 0):
            raise AuthoredAmberError("Authored AMBER dynamics requires positive finite particle masses")
        constraints_norm = str(constraints or "none").strip().lower()
        if constraints_norm not in ("none", "hbonds"):
            raise AuthoredAmberError(f"Unsupported constraints '{constraints}'; expected 'none' or 'hbonds'")
        if constraints_norm == "none" and system.getNumConstraints():
            raise AuthoredAmberError("Authored AMBER constraints are unsupported unless constraints='hbonds' is enabled")
        if any(system.isVirtualSite(i) for i in range(self.n_atoms)):
            raise AuthoredAmberError("Authored AMBER virtual sites are unsupported")
        self.prmtop_bytes = prmtop_bytes
        self.rcut_nm = cutoff
        self.lj_switch_nm = lj_switch_nm
        self.constraints = constraints_norm
        self.hydrogen_mass_amu = float(hydrogen_mass_amu) if hydrogen_mass_amu is not None else None
        self.pressure_bar = float(pressure_bar) if pressure_bar is not None else None
        self.semi_isotropic = bool(semi_isotropic)
        self.uses_native_integrator = (self.constraints != "none") or (self.pressure_bar is not None)
        self.nonbonded_method = "PME" if self.periodic else "NoCutoff"
        self.ewald_error_tolerance = next((
            force.getEwaldErrorTolerance() for force in system.getForces()
            if isinstance(force, mm.NonbondedForce) and force.getNonbondedMethod() == mm.NonbondedForce.PME
        ), None)
        for array in (self.positions_nm, self.velocities_nm_ps, self.masses_dalton, self.box_nm):
            if array is not None:
                array.setflags(write=False)
        self._lock = Lock()
        self._integrator = mm.LangevinMiddleIntegrator(
            float(max(temperature_k, 0.0)) * unit.kelvin,
            1.0 / unit.picosecond,
            0.002 * unit.picosecond,
        ) if self.uses_native_integrator else mm.VerletIntegrator(0.001)
        self._context = _create_openmm_context(mm, system, self._integrator, platform)
        self.platform_name = self._context.getPlatform().getName()
        self.certification_tier = "certified_production"

    @classmethod
    def from_bytes(
        cls,
        prmtop_bytes,
        inpcrd_bytes,
        *,
        rcut_nm=None,
        lj_switch_nm=None,
        ewald_error_tolerance=None,
        platform: str = "Reference",
        constraints: str = "none",
        hydrogen_mass_amu: float | None = None,
        pressure_bar: float | None = None,
        barostat_interval: int = 25,
        temperature_k: float = 300.0,
        semi_isotropic: bool = False,
    ):
        """Load a standard AMBER topology and AmberInpcrdFile-compatible restart."""
        try:
            import openmm as mm
            from openmm import app, unit
        except ImportError as exc:
            raise AuthoredAmberError("Authored AMBER simulation requires OpenMM in the Studio backend") from exc

        try:
            has_topology_box = _check_topology_flags(prmtop_bytes)
            with TemporaryDirectory(prefix="studio-amber-") as directory:
                topology_path = Path(directory) / "model.prmtop"
                coordinates_path = Path(directory) / "model.rst7"
                topology_path.write_bytes(prmtop_bytes)
                coordinates_path.write_bytes(inpcrd_bytes)
                restart = app.AmberInpcrdFile(str(coordinates_path))
                # OpenMM signals a guessed legacy restart interpretation with
                # False. Two atoms on four ASCII lines can carry either a box
                # or velocities; the file has no field marker to distinguish them.
                if len(restart.positions) == 2 and (restart.boxVectors is False or restart.velocities is False):
                    raise AuthoredAmberError("Ambiguous two-atom AMBER restart: supply explicit box/velocity fields")
                restart_box = None if restart.boxVectors is False else restart.boxVectors
                if restart_box is not None and not has_topology_box:
                    raise AuthoredAmberError("Authored AMBER restart box requires a periodic topology")
                topology = app.AmberPrmtopFile(
                    str(topology_path), periodicBoxVectors=restart_box,
                )
                positions = np.asarray(restart.positions.value_in_unit(unit.nanometer), dtype=float)
                n_atoms = topology.topology.getNumAtoms()
                if n_atoms == 0 or positions.shape != (n_atoms, 3) or not np.isfinite(positions).all():
                    raise AuthoredAmberError("Authored AMBER positions must be finite and match the topology")
                velocities = None
                if restart.velocities is not None:
                    velocities = np.asarray(
                        restart.velocities.value_in_unit(unit.nanometer / unit.picosecond), dtype=float,
                    )
                    if velocities.shape != positions.shape or not np.isfinite(velocities).all():
                        raise AuthoredAmberError("Authored AMBER velocities must be finite and match the topology")
                vectors = topology.topology.getPeriodicBoxVectors()
                box = None if vectors is None else np.asarray(vectors.value_in_unit(unit.nanometer), dtype=float)
                cutoff = cls._periodic_cutoff(box, rcut_nm) if box is not None else None
                if box is None and rcut_nm is not None:
                    raise AuthoredAmberError("Nonperiodic authored AMBER uses NoCutoff")
                if ewald_error_tolerance is not None:
                    if box is None:
                        raise AuthoredAmberError("PME error tolerance requires a periodic PME model")
                    if not np.isfinite(ewald_error_tolerance) or not 0 < ewald_error_tolerance < 0.5:
                        raise AuthoredAmberError("PME error tolerance must be finite and between 0 and 0.5")
                if lj_switch_nm is not None and (
                    cutoff is None or not np.isfinite(lj_switch_nm) or not 0 < lj_switch_nm < cutoff
                ):
                    raise AuthoredAmberError("LJ switching requires a periodic AMBER model and a distance below its cutoff")
                constraints_norm = str(constraints or "none").strip().lower()
                if constraints_norm not in ("none", "hbonds"):
                    raise AuthoredAmberError(f"Unsupported constraints '{constraints}'; expected 'none' or 'hbonds'")
                if pressure_bar is not None:
                    if box is None:
                        raise AuthoredAmberError("NPT barostat requires a periodic AMBER system")
                    if not np.isfinite(pressure_bar) or float(pressure_bar) <= 0:
                        raise AuthoredAmberError("NPT pressure_bar must be positive and finite")
                create_kwargs = dict(
                    nonbondedMethod=app.NoCutoff if box is None else app.PME,
                    nonbondedCutoff=(1.0 if cutoff is None else cutoff) * unit.nanometer,
                    constraints=app.HBonds if constraints_norm == "hbonds" else None,
                    rigidWater=(constraints_norm == "hbonds"),
                    removeCMMotion=False,
                )
                if hydrogen_mass_amu is not None:
                    if not np.isfinite(hydrogen_mass_amu) or float(hydrogen_mass_amu) <= 0:
                        raise AuthoredAmberError("hydrogen_mass_amu must be positive and finite")
                    create_kwargs["hydrogenMass"] = float(hydrogen_mass_amu) * unit.amu
                system = topology.createSystem(**create_kwargs)
                if pressure_bar is not None:
                    if semi_isotropic:
                        barostat = mm.MonteCarloMembraneBarostat(
                            float(pressure_bar) * unit.bar,
                            0.0 * unit.bar * unit.nanometer,
                            float(max(temperature_k, 1.0)) * unit.kelvin,
                            mm.MonteCarloMembraneBarostat.XYIsotropic,
                            mm.MonteCarloMembraneBarostat.ZFree,
                            int(max(1, barostat_interval)),
                        )
                    else:
                        barostat = mm.MonteCarloBarostat(
                            float(pressure_bar) * unit.bar,
                            float(max(temperature_k, 1.0)) * unit.kelvin,
                            int(max(1, barostat_interval)),
                        )
                    system.addForce(barostat)
                if lj_switch_nm is not None or ewald_error_tolerance is not None:
                    forces = system.getForces()
                    nonbonded = [force for force in forces if isinstance(force, mm.NonbondedForce)]
                    if len(nonbonded) != 1 or nonbonded[0].getNonbondedMethod() != mm.NonbondedForce.PME:
                        raise AuthoredAmberError("LJ switching and PME error tolerance require one standard AMBER PME force")
                    force = nonbonded[0]
                    if lj_switch_nm is not None:
                        if any(isinstance(term, mm.CustomNonbondedForce) for term in forces):
                            raise AuthoredAmberError("LJ switching requires a standard AMBER nonbonded force")
                        force.setSwitchingDistance(lj_switch_nm * unit.nanometer)
                        force.setUseSwitchingFunction(True)
                    if ewald_error_tolerance is not None:
                        force.setEwaldErrorTolerance(ewald_error_tolerance)
            return cls(
                mm,
                unit,
                system,
                positions,
                velocities,
                box,
                prmtop_bytes,
                cutoff,
                lj_switch_nm,
                platform=platform,
                constraints=constraints_norm,
                hydrogen_mass_amu=hydrogen_mass_amu,
                pressure_bar=pressure_bar,
                semi_isotropic=semi_isotropic,
                temperature_k=temperature_k,
            )
        except AuthoredAmberError:
            raise
        except Exception as exc:
            # The OpenMM AMBER parser also raises plain Exception for some
            # unsupported potential terms, such as legacy 10–12 interactions.
            raise AuthoredAmberError(f"Invalid or unsupported authored AMBER pair: {exc}") from exc

    @staticmethod
    def _periodic_cutoff(box, requested):
        if box.shape != (3, 3) or not np.isfinite(box).all():
            raise AuthoredAmberError("Authored AMBER requires finite periodic box vectors")
        volume = np.linalg.det(box)
        if volume <= 0:
            raise AuthoredAmberError("Authored AMBER requires a positive periodic box volume")
        face_areas = np.linalg.norm(np.cross(box, np.roll(box, 1, axis=0)), axis=1)
        half_height = 0.5 * volume / np.max(face_areas)
        cutoff = min(1.0, 0.95 * half_height) if requested is None else float(requested)
        if not 0 < cutoff < half_height:
            raise AuthoredAmberError("Authored AMBER PME cutoff must be less than half the shortest box height")
        return cutoff

    def _validated_positions(self, positions_nm, box_nm):
        positions = np.asarray(positions_nm, dtype=float)
        if positions.shape != (self.n_atoms, 3) or not np.isfinite(positions).all():
            raise AuthoredAmberError("Authored AMBER positions must be finite and have shape (N, 3)")
        if box_nm is not None:
            box = np.asarray(box_nm, dtype=float)
            if box.shape == (3,):
                box = np.diag(box)
            if self.box_nm is None or box.shape != (3, 3) or (
                self.pressure_bar is None and not np.allclose(box, self.box_nm, rtol=0, atol=1e-7)
            ):
                raise AuthoredAmberError("Authored AMBER uses its fixed imported periodic cell")
        return positions

    def _energy_forces(self, state):
        energy = state.getPotentialEnergy().value_in_unit(self._unit.kilojoule_per_mole)
        force_unit = self._unit.kilojoule_per_mole / self._unit.nanometer
        forces = state.getForces(asNumpy=True).value_in_unit(force_unit)
        if not np.isfinite(energy) or not np.isfinite(forces).all():
            raise AuthoredAmberError("Authored AMBER produced nonfinite energy or forces")
        return float(energy), forces

    def evaluate(self, positions_nm, box_nm=None):
        """Return the potential energy and (N, 3) forces for current positions."""
        positions = self._validated_positions(positions_nm, box_nm)
        with self._lock:
            if self._context is None:
                raise AuthoredAmberError("Authored AMBER model is closed")
            self._context.setPositions(positions * self._unit.nanometer)
            state = self._context.getState(getEnergy=True, getForces=True)
        return self._energy_forces(state)

    def minimize(self, positions_nm, box_nm=None, *, tolerance_kj_mol_nm=10.0, max_iterations=100):
        """Return candidate positions, potential energy and forces from the same model."""
        positions = self._validated_positions(positions_nm, box_nm)
        tolerance = float(tolerance_kj_mol_nm)
        try:
            iterations = index(max_iterations)
        except TypeError as exc:
            raise AuthoredAmberError("Maximum minimization iterations must be a positive integer") from exc
        if iterations < 1:
            raise AuthoredAmberError("Maximum minimization iterations must be a positive integer")
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise AuthoredAmberError("Minimization tolerance must be positive and finite")

        initial = positions * self._unit.nanometer
        force_unit = self._unit.kilojoule_per_mole / self._unit.nanometer
        with self._lock:
            if self._context is None:
                raise AuthoredAmberError("Authored AMBER model is closed")
            self._context.setPositions(initial)
            try:
                self._minimize_context(self._context, tolerance * force_unit, iterations)
                state = self._context.getState(getPositions=True, getEnergy=True, getForces=True)
                relaxed = state.getPositions(asNumpy=True).value_in_unit(self._unit.nanometer)
                energy, forces = self._energy_forces(state)
                if not np.isfinite(relaxed).all():
                    raise AuthoredAmberError("Authored AMBER produced nonfinite optimized positions")
            except AuthoredAmberError:
                raise
            except Exception as exc:
                raise AuthoredAmberError(f"Authored AMBER minimization failed: {exc}") from exc
            finally:
                self._context.setPositions(initial)
        return relaxed, energy, forces

    def step_native(
        self,
        positions_nm,
        velocities_nm_ps,
        n_steps: int,
        dt_ps: float,
        temperature_k: float,
        *,
        gamma_per_ps: float = 1.0,
        box_nm=None,
    ):
        """Advance dynamics natively inside OpenMM (supports HBonds constraints, HMR, and NPT barostat)."""
        positions = self._validated_positions(positions_nm, box_nm)
        velocities = np.asarray(velocities_nm_ps, dtype=float)
        if velocities.shape != (self.n_atoms, 3) or not np.isfinite(velocities).all():
            raise AuthoredAmberError("Authored AMBER velocities must be finite and have shape (N, 3)")
        steps = int(n_steps)
        if steps < 1:
            raise AuthoredAmberError("n_steps must be >= 1")
        with self._lock:
            if self._context is None or self._integrator is None:
                raise AuthoredAmberError("Authored AMBER model is closed")
            if self.periodic and box_nm is not None:
                b = np.asarray(box_nm, dtype=float)
                if b.shape == (3,):
                    b = np.diag(b)
                self._context.setPeriodicBoxVectors(
                    self._mm.Vec3(*b[0]) * self._unit.nanometer,
                    self._mm.Vec3(*b[1]) * self._unit.nanometer,
                    self._mm.Vec3(*b[2]) * self._unit.nanometer,
                )
            self._context.setPositions(positions * self._unit.nanometer)
            self._context.setVelocities(velocities * (self._unit.nanometer / self._unit.picosecond))
            if hasattr(self._integrator, "setStepSize"):
                self._integrator.setStepSize(float(dt_ps) * self._unit.picosecond)
            if hasattr(self._integrator, "setTemperature"):
                self._integrator.setTemperature(float(max(temperature_k, 0.0)) * self._unit.kelvin)
            if hasattr(self._integrator, "setFriction"):
                self._integrator.setFriction(float(max(gamma_per_ps, 0.01)) / self._unit.picosecond)
            if self.pressure_bar is not None:
                self._context.setParameter(self._mm.MonteCarloBarostat.Temperature(), float(max(temperature_k, 1.0)))
            self._integrator.step(steps)
            state = self._context.getState(getPositions=True, getVelocities=True, getEnergy=True, getForces=True)
            pos_out = state.getPositions(asNumpy=True).value_in_unit(self._unit.nanometer)
            vel_out = state.getVelocities(asNumpy=True).value_in_unit(self._unit.nanometer / self._unit.picosecond)
            pe = state.getPotentialEnergy().value_in_unit(self._unit.kilojoule_per_mole)
            ke = state.getKineticEnergy().value_in_unit(self._unit.kilojoule_per_mole)
            frc_unit = self._unit.kilojoule_per_mole / self._unit.nanometer
            frc_out = state.getForces(asNumpy=True).value_in_unit(frc_unit)
            vecs = state.getPeriodicBoxVectors()
            box_out = np.asarray(vecs.value_in_unit(self._unit.nanometer), dtype=float) if self.periodic else None
            if not np.isfinite(pe) or not np.isfinite(ke) or not np.isfinite(pos_out).all() or not np.isfinite(frc_out).all():
                raise AuthoredAmberError("Authored AMBER produced nonfinite native integration state")
        return pos_out, vel_out, box_out, float(pe), float(ke), frc_out

    def close(self):
        """Release the OpenMM context before its integrator."""
        with self._lock:
            self._context = None
            self._integrator = None
            self._system = None
