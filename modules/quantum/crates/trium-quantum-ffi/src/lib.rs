//! Isolated 5-Function C ABI Entry Point (`libtrium_quantum.{so,dylib}`).

use std::slice;
use trium_nonadiabatic::MashSpinBoson;
use trium_rpmd::RingPolymer1D;
use trium_spin::compute_radical_pair_singlet_yield;
use trium_xtb::eval_scc_tb_embedded;

#[repr(C)]
pub struct TriumQuantumObservables {
    pub quantum_energy_kj_mol: f64,
    pub zpe_or_kinetic_kj_mol: f64,
    pub primary_observable: f64,
    pub secondary_observable: f64,
    pub step_count: u64,
}

pub struct TriumQuantumHandle {
    mode: i32,
    rpmd: Option<RingPolymer1D>,
    mash: Option<MashSpinBoson>,
    last_obs: TriumQuantumObservables,
}

#[no_mangle]
pub extern "C" fn trium_quantum_init(mode: i32, n_dof: i32, temperature_k: f64, dt_ps: f64) -> *mut TriumQuantumHandle {
    let rpmd = if mode == 0 { Some(RingPolymer1D::new(n_dof.max(4) as usize, 1.008, temperature_k, dt_ps)) } else { None };
    let mash = if mode == 2 { Some(MashSpinBoson::new(dt_ps)) } else { None };
    let handle = Box::new(TriumQuantumHandle {
        mode,
        rpmd,
        mash,
        last_obs: TriumQuantumObservables {
            quantum_energy_kj_mol: 0.0,
            zpe_or_kinetic_kj_mol: 0.0,
            primary_observable: 0.0,
            secondary_observable: 0.0,
            step_count: 0,
        },
    });
    Box::into_raw(handle)
}

#[no_mangle]
pub unsafe extern "C" fn trium_quantum_eval_embedded(
    handle: *mut TriumQuantumHandle,
    n_qm: i32,
    qm_pos_nm: *const f64,
    qm_atomic_numbers: *const i32,
    n_mm: i32,
    mm_pos_nm: *const f64,
    mm_charges: *const f64,
    out_qm_forces: *mut f64,
    out_mm_forces: *mut f64,
    out_energy_kj_mol: *mut f64,
) -> i32 {
    if handle.is_null() || n_qm <= 0 || qm_pos_nm.is_null() || qm_atomic_numbers.is_null() {
        return -1;
    }
    let h = &mut *handle;
    let nq = n_qm as usize;
    let nm = n_mm.max(0) as usize;
    let qpos_flat = slice::from_raw_parts(qm_pos_nm, nq * 3);
    let qz = slice::from_raw_parts(qm_atomic_numbers, nq);
    let qpos: Vec<[f64; 3]> = qpos_flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let mpos: Vec<[f64; 3]> = if nm > 0 && !mm_pos_nm.is_null() {
        slice::from_raw_parts(mm_pos_nm, nm * 3).chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
    } else { vec![] };
    let mq: &[f64] = if nm > 0 && !mm_charges.is_null() { slice::from_raw_parts(mm_charges, nm) } else { &[] };

    let res = eval_scc_tb_embedded(&qpos, qz, &mpos, mq);
    if !out_qm_forces.is_null() {
        let out_q = slice::from_raw_parts_mut(out_qm_forces, nq * 3);
        for (i, f) in res.qm_forces.iter().enumerate() {
            out_q[3*i] = f[0]; out_q[3*i + 1] = f[1]; out_q[3*i + 2] = f[2];
        }
    }
    if nm > 0 && !out_mm_forces.is_null() {
        let out_m = slice::from_raw_parts_mut(out_mm_forces, nm * 3);
        for (i, f) in res.mm_forces.iter().enumerate() {
            out_m[3*i] = f[0]; out_m[3*i + 1] = f[1]; out_m[3*i + 2] = f[2];
        }
    }
    if !out_energy_kj_mol.is_null() {
        *out_energy_kj_mol = res.energy_kj_mol;
    }
    let mut net = [0.0; 3];
    for f in res.qm_forces.iter().chain(res.mm_forces.iter()) {
        net[0] += f[0]; net[1] += f[1]; net[2] += f[2];
    }
    h.last_obs.quantum_energy_kj_mol = res.energy_kj_mol;
    h.last_obs.primary_observable = res.scc_residual;
    h.last_obs.secondary_observable = (net[0]*net[0] + net[1]*net[1] + net[2]*net[2]).sqrt();
    h.last_obs.step_count += 1;
    0
}

#[no_mangle]
pub unsafe extern "C" fn trium_quantum_step_quantum_dof(
    handle: *mut TriumQuantumHandle,
    n_steps: i32,
    param_a: f64,
    param_b: f64,
) -> i32 {
    if handle.is_null() { return -1; }
    let h = &mut *handle;
    let steps = n_steps.max(1) as usize;
    match h.mode {
        0 => {
            if let Some(rp) = h.rpmd.as_mut() {
                let k_ext = if param_a > 0.0 { param_a } else { 350_000.0 };
                for _ in 0..steps { rp.step_harmonic(k_ext); }
                let (c, spread) = rp.centroid_and_spread();
                h.last_obs.zpe_or_kinetic_kj_mol = rp.exact_quantum_harmonic_energy(k_ext);
                h.last_obs.primary_observable = spread;
                h.last_obs.secondary_observable = c;
                h.last_obs.step_count = rp.step_count;
            }
        }
        2 => {
            if let Some(mash) = h.mash.as_mut() {
                for _ in 0..steps { mash.step_bloch(param_a, param_b); }
                h.last_obs.primary_observable = mash.excited_population();
                h.last_obs.secondary_observable = mash.bloch_norm();
                h.last_obs.step_count = mash.step_count;
            }
        }
        3 => {
            let (phi_s, phi_t) = compute_radical_pair_singlet_yield(param_a, param_b, 10.0, 0.0, 1.0, steps, 0.015);
            h.last_obs.primary_observable = phi_s;
            h.last_obs.secondary_observable = phi_t;
            h.last_obs.step_count += steps as u64;
        }
        _ => {}
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn trium_quantum_get_observables(
    handle: *const TriumQuantumHandle,
    out_obs: *mut TriumQuantumObservables,
) -> i32 {
    if handle.is_null() || out_obs.is_null() { return -1; }
    let h = &*handle;
    *out_obs = TriumQuantumObservables { ..h.last_obs };
    0
}

#[no_mangle]
pub unsafe extern "C" fn trium_quantum_destroy(handle: *mut TriumQuantumHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}
