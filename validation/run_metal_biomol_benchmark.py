#!/usr/bin/env python3
"""Head-to-head Apple M5 Metal GPU vs OpenMM CPU benchmark on a 21,000+ atom TIP3P water box.

Measures:
  1. Single-point energy & force parity vs OpenMM Reference FP64
  2. Warm MD throughput (ms/step and ns/day @ 2 fs) over 50 steps after 5 warmup steps:
     - MetalBiomolEngine (Apple M5 Metal GPU + Accelerate 3D FFT + GPU SETTLE + GPU Verlet)
     - OpenMM CPU Platform (VerletIntegrator, PME, rigid SETTLE)
  3. Exact speedup factor, saved to validation/metal_biomol_benchmark_results.json
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from biology_mm.metal_biomol import MetalBiomolEngine  # noqa: E402
from biology_mm.native import probe_hardware  # noqa: E402

BOX_NM = 6.00
RCUT_NM = 0.85
GRID = (64, 64, 64)
DT_PS = 0.002
WARMUP_STEPS = 5
BENCH_STEPS = 50
OUT_PATH = REPO_ROOT / "validation" / "metal_biomol_benchmark_results.json"


def build_tip3p_benchmark_system():
    ff = app.ForceField("amber14/tip3p.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(
        ff,
        model="tip3p",
        boxSize=mm.Vec3(BOX_NM, BOX_NM, BOX_NM) * unit.nanometers,
    )
    system = ff.createSystem(
        mod.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=RCUT_NM * unit.nanometer,
        rigidWater=True,
        removeCMMotion=False,
    )
    for f in system.getForces():
        if isinstance(f, mm.NonbondedForce):
            f.setUseDispersionCorrection(False)

    # Brief minimization + 300 K velocity initialization on OpenMM CPU
    cpu_plat = mm.Platform.getPlatformByName("CPU")
    integ = mm.VerletIntegrator(DT_PS * unit.picosecond)
    ctx = mm.Context(system, integ, cpu_plat)
    ctx.setPositions(mod.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=50)
    ctx.setVelocitiesToTemperature(300.0 * unit.kelvin, 2026)
    st = ctx.getState(getPositions=True, getVelocities=True)
    pos_nm = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
    vel_nm_ps = np.asarray(st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond), dtype=np.float64)
    box_vecs = st.getPeriodicBoxVectors()
    box_nm = np.asarray([v.value_in_unit(unit.nanometer) for v in box_vecs], dtype=np.float64)
    return system, mod.topology, pos_nm, vel_nm_ps, box_nm


def main() -> None:
    hw = probe_hardware()
    system, topology, pos0, vel0, box_nm = build_tip3p_benchmark_system()
    n_atoms = system.getNumParticles()
    n_waters = topology.getNumResidues()

    # 1. OpenMM Reference FP64 single-point parity check
    ref_plat = mm.Platform.getPlatformByName("Reference")
    ref_integ = mm.VerletIntegrator(DT_PS * unit.picosecond)
    ref_ctx = mm.Context(system, ref_integ, ref_plat)
    ref_ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) * unit.nanometer for r in box_nm])
    ref_ctx.setPositions(pos0 * unit.nanometer)
    ref_state = ref_ctx.getState(getEnergy=True, getForces=True)
    e_ref = float(ref_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    f_ref = np.asarray(
        ref_state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
        dtype=np.float64,
    )

    # 2. MetalBiomolEngine parity + warm single-eval + 50-step MD benchmark
    with MetalBiomolEngine.from_openmm_system(system, topology, rcut_nm=RCUT_NM, grid=GRID) as eng:
        e_metal, f_metal, terms_metal = eng.eval_forces(pos0, box_nm)
        rel_energy_err = abs(e_metal - e_ref) / max(abs(e_ref), 1.0)
        rel_force_err = float(np.linalg.norm(f_metal - f_ref)) / max(float(np.linalg.norm(f_ref)), 1.0)

        # Warmup single-point eval & time 20 evals
        for _ in range(3):
            eng.eval_forces(pos0, box_nm)
        t0 = time.perf_counter()
        for _ in range(20):
            eng.eval_forces(pos0, box_nm)
        metal_pme_eval_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

        # MD warmup + timed 50 steps
        pos_m = pos0.copy()
        vel_m = eng.apply_settle_velocities(pos_m, vel0.copy(), box_nm)
        _, _, _, f_warm = eng.step_verlet(pos_m, vel_m, box_nm, DT_PS, n_steps=WARMUP_STEPS)
        t0 = time.perf_counter()
        pos_m, vel_m, e_m_end, _ = eng.step_verlet(
            pos_m, vel_m, box_nm, DT_PS, n_steps=BENCH_STEPS, forces_nm=f_warm
        )
        metal_elapsed_s = time.perf_counter() - t0

    metal_ms_per_step = (metal_elapsed_s * 1000.0) / BENCH_STEPS
    metal_ns_per_day = (DT_PS * 86400.0) / metal_ms_per_step

    # 3. OpenMM CPU Platform benchmark (5 warmup + 50 timed steps)
    cpu_plat = mm.Platform.getPlatformByName("CPU")
    cpu_integ = mm.VerletIntegrator(DT_PS * unit.picosecond)
    cpu_ctx = mm.Context(system, cpu_integ, cpu_plat)
    cpu_ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) * unit.nanometer for r in box_nm])
    cpu_ctx.setPositions(pos0 * unit.nanometer)
    cpu_ctx.setVelocities(vel0 * unit.nanometer / unit.picosecond)

    cpu_integ.step(WARMUP_STEPS)
    _ = cpu_ctx.getState(getEnergy=True).getPotentialEnergy()
    t0 = time.perf_counter()
    cpu_integ.step(BENCH_STEPS)
    _ = cpu_ctx.getState(getEnergy=True).getPotentialEnergy()
    cpu_elapsed_s = time.perf_counter() - t0

    cpu_ms_per_step = (cpu_elapsed_s * 1000.0) / BENCH_STEPS
    cpu_ns_per_day = (DT_PS * 86400.0) / cpu_ms_per_step
    speedup = cpu_ms_per_step / metal_ms_per_step

    results = {
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "gpu_device": hw.device_name,
            "gpu_backend": hw.backend,
            "unified_memory": hw.unified_memory,
        },
        "system": {
            "model": "TIP3P (amber14/tip3p.xml)",
            "n_atoms": int(n_atoms),
            "n_waters": int(n_waters),
            "box_nm": [float(box_nm[0, 0]), float(box_nm[1, 1]), float(box_nm[2, 2])],
            "rcut_nm": RCUT_NM,
            "pme_grid": list(GRID),
            "dt_ps": DT_PS,
            "constraints": "SETTLE",
        },
        "parity_vs_openmm_reference": {
            "openmm_version": mm.__version__,
            "energy_openmm_ref_kj_mol": e_ref,
            "energy_metal_kj_mol": e_metal,
            "rel_energy_err": rel_energy_err,
            "rel_force_l2_err": rel_force_err,
            "metal_terms_kj_mol": terms_metal,
        },
        "benchmark": {
            "warmup_steps": WARMUP_STEPS,
            "measured_steps": BENCH_STEPS,
            "metal_pme_eval_ms": metal_pme_eval_ms,
            "metal_md_ms_per_step": metal_ms_per_step,
            "metal_ns_per_day": metal_ns_per_day,
            "openmm_cpu_md_ms_per_step": cpu_ms_per_step,
            "openmm_cpu_ns_per_day": cpu_ns_per_day,
            "speedup_metal_vs_openmm_cpu": speedup,
        },
    }

    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
