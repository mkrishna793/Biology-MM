#!/usr/bin/env python3
"""Bulk water thermophysics benchmark for rigid 4-site water models in OpenMM.

Simulates TIP4P-Ew, OPC, and TIP4P/2005 in explicit periodic boxes at 300 K, 1 bar
(NPT, PME rcut=0.85 nm, 2 fs timestep, CPU platform) and computes:
  1. Density (g/cm^3) +/- block SE (5 blocks)
  2. O-O RDF first peak position (nm)
  3. Delta H_vap (kJ/mol) = -<U_pot>/N_waters + R*T
  4. Diffusion coefficient D_pbc and Yeh-Hummer D_inf (1e-5 cm^2/s)
  5. Static dielectric constant epsilon +/- block SE (5 blocks)
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

# Fundamental physical constants (CODATA 2018 / SI exact)
AVOGADRO = 6.02214076e23          # mol^-1
K_BOLTZMANN = 1.380649e-23        # J / K
R_GAS_KJ = 8.31446261815324e-3    # kJ / (mol * K)
E_CHARGE = 1.602176634e-19        # C
EPSILON_0 = 8.8541878128e-12      # C^2 / (J * m)
YEH_HUMMER_XI = 2.837297

TEMPERATURE_K = 300.0
PRESSURE_BAR = 1.0
CUTOFF_NM = 0.85
BOX_NM = 1.98
TIMESTEP_PS = 0.002
EQUIL_STEPS = 25000     # 50 ps
PROD_STEPS = 100000     # 200 ps
SAMPLE_EVERY = 100      # 0.2 ps -> 1000 frames
N_BLOCKS = 5
MSD_FIT_MIN_PS = 10.0
MSD_FIT_MAX_PS = 60.0
RDF_DR_NM = 0.002
RDF_RMAX_NM = 0.90

OUT_PATH = Path("/Users/mohana/Desktop/Biology-MM/validation/water_thermophysics_results.json")

LITERATURE = {
    "TIP4P-Ew": {
        "density_g_cm3": 0.995,
        "delta_h_vap_kj_mol": 44.3,
        "viscosity_mpa_s": 0.742,
    },
    "OPC": {
        "density_g_cm3": 0.997,
        "delta_h_vap_kj_mol": 44.3,
        "viscosity_mpa_s": 0.789,
    },
    "TIP4P/2005": {
        "density_g_cm3": 0.997,
        "delta_h_vap_kj_mol": 44.8,
        "viscosity_mpa_s": 0.855,
    },
}


def build_tip4pew_system():
    ff = app.ForceField("amber14/tip4pew.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(
        ff,
        model="tip4pew",
        boxSize=mm.Vec3(BOX_NM, BOX_NM, BOX_NM) * unit.nanometers,
    )
    system = ff.createSystem(
        mod.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=CUTOFF_NM * unit.nanometers,
        rigidWater=True,
    )
    return mod.topology, mod.positions, system


def build_opc_system():
    # OpenMM 8.6 Modeller.addSolvent only bundles tip3p/spce/tip4pew/tip5p/swm4ndp PDBs,
    # so we build the 4-site HOH topology with model="tip4pew" and parameterize with amber14/opc.xml.
    ff_opc = app.ForceField("amber14/opc.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(
        ff_opc,
        model="tip4pew",
        boxSize=mm.Vec3(BOX_NM, BOX_NM, BOX_NM) * unit.nanometers,
    )
    system = ff_opc.createSystem(
        mod.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=CUTOFF_NM * unit.nanometers,
        rigidWater=True,
    )
    return mod.topology, mod.positions, system


def build_tip4p2005_system():
    # Start from amber14/tip4pew.xml Modeller.addSolvent coordinates and build exact TIP4P/2005 System.
    ff_ref = app.ForceField("amber14/tip4pew.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(
        ff_ref,
        model="tip4pew",
        boxSize=mm.Vec3(BOX_NM, BOX_NM, BOX_NM) * unit.nanometers,
    )

    r_OH = 0.09572
    theta = 1.8242181341844732
    r_HH = 2.0 * r_OH * math.sin(theta / 2.0)
    q_H = 0.5564
    q_M = -1.1128
    sigma_O = 0.3158414135551131
    eps_O = 0.7748768
    m_O = 15.9994
    m_H = 1.008
    d_OM = 0.01546
    w_H = d_OM / (2.0 * r_OH * math.cos(theta / 2.0))
    w_O = 1.0 - 2.0 * w_H

    system = mm.System()
    box_vecs = mod.topology.getPeriodicBoxVectors()
    system.setDefaultPeriodicBoxVectors(*box_vecs)

    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(CUTOFF_NM * unit.nanometers)
    nb.setUseDispersionCorrection(True)
    nb.setEwaldErrorTolerance(0.0005)

    for res in mod.topology.residues():
        atoms = list(res.atoms())
        assert [a.name for a in atoms] == ["O", "H1", "H2", "M"], f"Unexpected water atoms: {[a.name for a in atoms]}"
        idx_O = system.addParticle(m_O)
        idx_H1 = system.addParticle(m_H)
        idx_H2 = system.addParticle(m_H)
        idx_M = system.addParticle(0.0)

        system.setVirtualSite(
            idx_M,
            mm.ThreeParticleAverageSite(idx_O, idx_H1, idx_H2, w_O, w_H, w_H),
        )
        system.addConstraint(idx_O, idx_H1, r_OH)
        system.addConstraint(idx_O, idx_H2, r_OH)
        system.addConstraint(idx_H1, idx_H2, r_HH)

        nb.addParticle(0.0, sigma_O, eps_O)
        nb.addParticle(q_H, 1.0, 0.0)
        nb.addParticle(q_H, 1.0, 0.0)
        nb.addParticle(q_M, 1.0, 0.0)

        # Zero all intra-molecular 1-2, 1-3, 1-4 (including virtual site) pairs
        mol_indices = (idx_O, idx_H1, idx_H2, idx_M)
        for i in range(4):
            for j in range(i + 1, 4):
                nb.addException(mol_indices[i], mol_indices[j], 0.0, 1.0, 0.0)

    system.addForce(nb)
    system.addForce(mm.CMMotionRemover(1))
    return mod.topology, mod.positions, system


def extract_model_charges_and_masses(topology, system):
    n_waters = topology.getNumResidues()
    nb = next(
        system.getForce(i)
        for i in range(system.getNumForces())
        if isinstance(system.getForce(i), mm.NonbondedForce)
    )
    charges = np.array(
        [nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(system.getNumParticles())],
        dtype=np.float64,
    )
    total_mass_g_mol = sum(
        system.getParticleMass(i).value_in_unit(unit.dalton)
        for i in range(system.getNumParticles())
    )
    o_indices = np.arange(0, 4 * n_waters, 4, dtype=np.int64)
    return n_waters, charges, total_mass_g_mol, o_indices


def block_mean_se(values, n_blocks=N_BLOCKS):
    arr = np.asarray(values, dtype=np.float64)
    blocks = np.array_split(arr, n_blocks)
    block_means = np.array([b.mean() for b in blocks], dtype=np.float64)
    return float(arr.mean()), float(block_means.std(ddof=1) / math.sqrt(n_blocks))


def compute_oo_rdf_first_peak(o_traj, box_traj, dr=RDF_DR_NM, r_max=RDF_RMAX_NM):
    n_frames, n_waters, _ = o_traj.shape
    edges = np.arange(0.0, r_max + dr * 0.5, dr)
    r_mid = 0.5 * (edges[:-1] + edges[1:])
    hist_total = np.zeros(len(r_mid), dtype=np.float64)
    iu, ju = np.triu_indices(n_waters, k=1)

    for f in range(n_frames):
        box = box_traj[f]
        vol = float(box[0] * box[1] * box[2])
        rho = n_waters / vol
        pos = o_traj[f]
        diff = pos[ju] - pos[iu]
        diff -= box * np.round(diff / box)
        dists = np.linalg.norm(diff, axis=1)
        counts, _ = np.histogram(dists, bins=edges)
        # Each unique pair i<j contributes 2 to pair sum over all ordered pairs i!=j
        shell_vol = 4.0 * math.pi * (r_mid ** 2) * dr
        hist_total += (2.0 * counts) / (n_waters * rho * shell_vol)

    g_r = hist_total / n_frames
    # Restrict peak search to 0.22 - 0.36 nm to avoid any edge artifacts
    mask = (r_mid >= 0.22) & (r_mid <= 0.36)
    sub_idx = np.where(mask)[0]
    peak_idx = int(sub_idx[np.argmax(g_r[sub_idx])])
    return float(r_mid[peak_idx]), float(g_r[peak_idx])


def compute_einstein_diffusion(o_traj, dt_ps, fit_min_ps, fit_max_ps, eta_mpa_s, mean_box_nm):
    n_frames = o_traj.shape[0]
    lag_min = int(round(fit_min_ps / dt_ps))
    lag_max = int(round(fit_max_ps / dt_ps))
    lags = np.arange(lag_min, lag_max + 1, dtype=np.int64)
    taus_ps = lags * dt_ps
    msd_nm2 = np.empty(len(lags), dtype=np.float64)

    for idx, lag in enumerate(lags):
        disp = o_traj[lag:] - o_traj[:-lag]
        msd_nm2[idx] = float(np.mean(np.sum(disp * disp, axis=2)))

    slope_nm2_ps, _ = np.polyfit(taus_ps, msd_nm2, 1)
    # 1 nm^2 / ps = 1e-2 cm^2 / s = 1000 * (1e-5 cm^2 / s)
    d_pbc_1e5 = (slope_nm2_ps / 6.0) * 1000.0

    # Yeh-Hummer finite-size correction:
    # Delta D = (xi * k_B * T) / (6 * pi * eta * L), in m^2/s -> * 1e9 for 1e-5 cm^2/s
    eta_pa_s = eta_mpa_s * 1e-3
    l_m = mean_box_nm * 1e-9
    yh_corr_m2_s = (YEH_HUMMER_XI * K_BOLTZMANN * TEMPERATURE_K) / (6.0 * math.pi * eta_pa_s * l_m)
    yh_corr_1e5 = yh_corr_m2_s * 1e9
    d_inf_1e5 = d_pbc_1e5 + yh_corr_1e5
    return float(d_pbc_1e5), float(d_inf_1e5)


def compute_dielectric(dipoles_e_nm, volumes_nm3, n_blocks=N_BLOCKS):
    prefactor_c2m2 = (E_CHARGE * 1e-9) ** 2
    denom_const = 3.0 * EPSILON_0 * 1e-27 * K_BOLTZMANN * TEMPERATURE_K

    def _eps(d_slice, v_slice):
        m2_mean = float(np.mean(np.sum(d_slice * d_slice, axis=1)))
        m_mean = np.mean(d_slice, axis=0)
        m_mean_sq = float(np.dot(m_mean, m_mean))
        v_mean = float(np.mean(v_slice))
        return 1.0 + ((m2_mean - m_mean_sq) * prefactor_c2m2) / (denom_const * v_mean)

    eps_full = _eps(dipoles_e_nm, volumes_nm3)
    d_blocks = np.array_split(dipoles_e_nm, n_blocks)
    v_blocks = np.array_split(volumes_nm3, n_blocks)
    eps_blocks = np.array([_eps(db, vb) for db, vb in zip(d_blocks, v_blocks)], dtype=np.float64)
    eps_se = float(eps_blocks.std(ddof=1) / math.sqrt(n_blocks))
    return float(eps_full), eps_se


def run_model(name, builder_fn, seed):
    t_start = time.perf_counter()
    topology, positions, system = builder_fn()
    n_waters, charges, total_mass_g_mol, o_indices = extract_model_charges_and_masses(topology, system)

    barostat = mm.MonteCarloBarostat(PRESSURE_BAR * unit.bar, TEMPERATURE_K * unit.kelvin, 25)
    barostat.setRandomNumberSeed(seed)
    system.addForce(barostat)

    integrator = mm.LangevinMiddleIntegrator(
        TEMPERATURE_K * unit.kelvin,
        1.0 / unit.picosecond,
        TIMESTEP_PS * unit.picosecond,
    )
    integrator.setRandomNumberSeed(seed + 100)

    platform = mm.Platform.getPlatformByName("CPU")
    context = mm.Context(system, integrator, platform)
    context.setPositions(positions)
    context.applyConstraints(1e-6)
    context.computeVirtualSites()

    mm.LocalEnergyMinimizer.minimize(context, maxIterations=200)
    context.setVelocitiesToTemperature(TEMPERATURE_K * unit.kelvin, seed + 200)

    # Equilibration: 50 ps
    integrator.step(EQUIL_STEPS)

    # Production: 200 ps, 1000 frames @ 0.2 ps
    n_frames = PROD_STEPS // SAMPLE_EVERY
    densities = np.empty(n_frames, dtype=np.float64)
    u_pots = np.empty(n_frames, dtype=np.float64)
    volumes_nm3 = np.empty(n_frames, dtype=np.float64)
    boxes_nm = np.empty((n_frames, 3), dtype=np.float64)
    o_traj_nm = np.empty((n_frames, n_waters, 3), dtype=np.float64)
    dipoles_e_nm = np.empty((n_frames, 3), dtype=np.float64)

    q_mol = charges.reshape(n_waters, 4, 1)
    max_step_disp_nm = 0.0

    for f in range(n_frames):
        integrator.step(SAMPLE_EVERY)
        state = context.getState(
            getPositions=True,
            getEnergy=True,
            enforcePeriodicBox=False,
        )
        pos_nm = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box_vecs = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        box_diag = np.array([box_vecs[0, 0], box_vecs[1, 1], box_vecs[2, 2]], dtype=np.float64)
        vol_nm3 = float(state.getPeriodicBoxVolume().value_in_unit(unit.nanometer ** 3))
        u_pot_kj = float(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))

        # Whole-molecule positions relative to each molecule's O to guarantee zero intramolecular PBC split
        mol_pos = pos_nm.reshape(n_waters, 4, 3)
        rel_pos = mol_pos - mol_pos[:, 0:1, :]
        # Safety check on intramolecular geometry (should be << box/2)
        rel_pos -= box_diag * np.round(rel_pos / box_diag)
        mol_dipole = np.sum(q_mol * rel_pos, axis=(0, 1))

        o_pos = mol_pos[:, 0, :]
        if f > 0:
            step_disp = float(np.max(np.linalg.norm(o_pos - o_traj_nm[f - 1], axis=1)))
            if step_disp > max_step_disp_nm:
                max_step_disp_nm = step_disp

        densities[f] = (total_mass_g_mol / AVOGADRO) / (vol_nm3 * 1e-21)
        u_pots[f] = u_pot_kj
        volumes_nm3[f] = vol_nm3
        boxes_nm[f] = box_diag
        o_traj_nm[f] = o_pos
        dipoles_e_nm[f] = mol_dipole

    runtime_s = time.perf_counter() - t_start
    lit = LITERATURE[name]

    dens_mean, dens_se = block_mean_se(densities)
    oo_peak_nm, oo_peak_g = compute_oo_rdf_first_peak(o_traj_nm, boxes_nm)
    rt_kj_mol = R_GAS_KJ * TEMPERATURE_K
    dh_vap_mean = float(-np.mean(u_pots) / n_waters + rt_kj_mol)
    dh_vap_samples = -u_pots / n_waters + rt_kj_mol
    _, dh_vap_se = block_mean_se(dh_vap_samples)

    mean_box_nm = float(np.mean(volumes_nm3 ** (1.0 / 3.0)))
    dt_sample_ps = SAMPLE_EVERY * TIMESTEP_PS
    d_pbc, d_inf = compute_einstein_diffusion(
        o_traj_nm,
        dt_ps=dt_sample_ps,
        fit_min_ps=MSD_FIT_MIN_PS,
        fit_max_ps=MSD_FIT_MAX_PS,
        eta_mpa_s=lit["viscosity_mpa_s"],
        mean_box_nm=mean_box_nm,
    )
    eps_mean, eps_se = compute_dielectric(dipoles_e_nm, volumes_nm3)

    return {
        "n_waters": int(n_waters),
        "box_mean_nm": round(mean_box_nm, 5),
        "max_frame_o_step_nm": round(max_step_disp_nm, 5),
        "density_g_cm3": round(dens_mean, 5),
        "density_se_g_cm3": round(dens_se, 5),
        "lit_density_g_cm3": lit["density_g_cm3"],
        "oo_rdf_first_peak_nm": round(oo_peak_nm, 4),
        "oo_rdf_first_peak_g": round(oo_peak_g, 3),
        "delta_h_vap_kj_mol": round(dh_vap_mean, 3),
        "delta_h_vap_se_kj_mol": round(dh_vap_se, 3),
        "lit_delta_h_vap_kj_mol": lit["delta_h_vap_kj_mol"],
        "D_pbc_1e5_cm2_s": round(d_pbc, 4),
        "D_inf_1e5_cm2_s": round(d_inf, 4),
        "lit_viscosity_mpa_s": lit["viscosity_mpa_s"],
        "dielectric_eps": round(eps_mean, 2),
        "dielectric_eps_se": round(eps_se, 2),
        "runtime_s": round(runtime_s, 2),
    }


def main():
    t0 = time.perf_counter()
    models = [
        ("TIP4P-Ew", build_tip4pew_system, 101),
        ("OPC", build_opc_system, 202),
        ("TIP4P/2005", build_tip4p2005_system, 303),
    ]
    results = {}
    for name, builder, seed in models:
        results[name] = run_model(name, builder, seed)

    payload = {
        "protocol": {
            "platform": "CPU",
            "temperature_K": TEMPERATURE_K,
            "pressure_bar": PRESSURE_BAR,
            "cutoff_nm": CUTOFF_NM,
            "timestep_ps": TIMESTEP_PS,
            "equil_ps": EQUIL_STEPS * TIMESTEP_PS,
            "prod_ps": PROD_STEPS * TIMESTEP_PS,
            "n_frames": PROD_STEPS // SAMPLE_EVERY,
            "n_blocks": N_BLOCKS,
            "msd_fit_ps": [MSD_FIT_MIN_PS, MSD_FIT_MAX_PS],
        },
        "total_runtime_s": round(time.perf_counter() - t0, 2),
        "models": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")

    concise = {
        "total_runtime_s": payload["total_runtime_s"],
        "models": {
            k: {
                "n_waters": v["n_waters"],
                "density": f"{v['density_g_cm3']:.4f}±{v['density_se_g_cm3']:.4f}",
                "oo_peak_nm": v["oo_rdf_first_peak_nm"],
                "dH_vap": v["delta_h_vap_kj_mol"],
                "D_pbc": v["D_pbc_1e5_cm2_s"],
                "D_inf": v["D_inf_1e5_cm2_s"],
                "eps": f"{v['dielectric_eps']:.1f}±{v['dielectric_eps_se']:.1f}",
                "s": v["runtime_s"],
            }
            for k, v in results.items()
        },
    }
    print(json.dumps(concise, indent=2))


if __name__ == "__main__":
    main()
