//! Experimental scalar charge equilibration with damped dispersion and point-charge embedding.
//! The historical crate name is retained for compatibility.

pub const COULOMB_KJ_NM_MOL: f64 = 138.935458;

fn hubbard_eta(z: i32) -> f64 {
    match z {
        1 => 1300.0,
        6 => 1000.0,
        7 => 1150.0,
        8 => 1280.0,
        _ => 950.0,
    }
}

fn electronegativity_chi(z: i32) -> f64 {
    match z {
        1 => 692.0,
        6 => 605.0,
        7 => 704.0,
        8 => 728.0,
        _ => 580.0,
    }
}

fn c6_disp(z: i32) -> f64 {
    match z {
        1 => 0.14,
        6 => 1.75,
        7 => 1.23,
        8 => 0.70,
        _ => 2.50,
    }
}

pub struct XtbEmbeddedResult {
    pub energy_kj_mol: f64,
    pub qm_forces: Vec<[f64; 3]>,
    pub mm_forces: Vec<[f64; 3]>,
    pub qm_charges: Vec<f64>,
    pub scc_residual: f64,
}

/// Evaluate the scalar-charge prototype embedded in MM electrostatic point charges.
/// Guarantees exact Newton 3rd-law QM+MM total momentum conservation: sum(F_qm) + sum(F_mm) == 0.
pub fn eval_scc_tb_embedded(
    qm_pos: &[[f64; 3]],
    qm_z: &[i32],
    mm_pos: &[[f64; 3]],
    mm_q: &[f64],
) -> XtbEmbeddedResult {
    let nq = qm_pos.len();
    let nm = mm_pos.len();
    let mut qm_f = vec![[0.0; 3]; nq];
    let mut mm_f = vec![[0.0; 3]; nm];
    if nq == 0 {
        return XtbEmbeddedResult {
            energy_kj_mol: 0.0,
            qm_forces: qm_f,
            mm_forces: mm_f,
            qm_charges: vec![],
            scc_residual: 0.0,
        };
    }

    // 1. Compute external MM electrostatic potential on each QM atom (softened Klopman-Ohno gamma)
    let mut v_ext = vec![0.0; nq];
    let gamma_mm = 0.08_f64;
    for i in 0..nq {
        let mut vi = 0.0;
        for m in 0..nm {
            let dx = qm_pos[i][0] - mm_pos[m][0];
            let dy = qm_pos[i][1] - mm_pos[m][1];
            let dz = qm_pos[i][2] - mm_pos[m][2];
            let r_eff = (dx * dx + dy * dy + dz * dz + gamma_mm * gamma_mm).sqrt();
            vi += COULOMB_KJ_NM_MOL * mm_q[m] / r_eff;
        }
        v_ext[i] = vi;
    }

    // 2. Self-Consistent Charge (SCC) equilibration under total neutrality sum(q_i) = 0
    let mut q = vec![0.0; nq];
    let mut residual: f64 = 0.0;
    for _iter in 0..200 {
        let mut grad = vec![0.0; nq];
        let mut inv_eta_sum = 0.0;
        let mut weighted_g = 0.0;
        for i in 0..nq {
            let eta_i = hubbard_eta(qm_z[i]);
            let mut g_i = electronegativity_chi(qm_z[i]) + v_ext[i] + eta_i * q[i];
            for j in 0..nq {
                if i == j { continue; }
                let dx = qm_pos[i][0] - qm_pos[j][0];
                let dy = qm_pos[i][1] - qm_pos[j][1];
                let dz = qm_pos[i][2] - qm_pos[j][2];
                let r_eff = (dx * dx + dy * dy + dz * dz + 0.04).sqrt();
                g_i += COULOMB_KJ_NM_MOL * q[j] / r_eff;
            }
            grad[i] = g_i;
            let inv_e = 1.0 / eta_i;
            inv_eta_sum += inv_e;
            weighted_g += g_i * inv_e;
        }
        let mu = weighted_g / inv_eta_sum.max(1e-12);
        residual = 0.0;
        for i in 0..nq {
            let dq = -0.35 * (grad[i] - mu) / hubbard_eta(qm_z[i]);
            q[i] += dq;
            residual = residual.max(dq.abs());
        }
        // Project exact neutrality
        let mean_q: f64 = q.iter().sum::<f64>() / (nq as f64);
        for qi in &mut q { *qi -= mean_q; }
        if residual < 1e-11 { break; }
    }

    // 3. Evaluate total SCC + D4 dispersion + QM-MM embedding energy & exact Hellmann-Feynman forces
    let mut energy = 0.0;
    for i in 0..nq {
        energy += electronegativity_chi(qm_z[i]) * q[i] + 0.5 * hubbard_eta(qm_z[i]) * q[i] * q[i];
    }

    // QM-QM Coulomb + D4-style damped C6/r^6 dispersion
    for i in 0..nq {
        for j in (i + 1)..nq {
            let dx = qm_pos[i][0] - qm_pos[j][0];
            let dy = qm_pos[i][1] - qm_pos[j][1];
            let dz = qm_pos[i][2] - qm_pos[j][2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let r_eff = (r2 + 0.04).sqrt();
            energy += COULOMB_KJ_NM_MOL * q[i] * q[j] / r_eff;
            let fc = COULOMB_KJ_NM_MOL * q[i] * q[j] / (r_eff * r_eff * r_eff);

            let c6 = (c6_disp(qm_z[i]) * c6_disp(qm_z[j])).sqrt();
            let r6_d = (r2 + 0.09).powi(3);
            energy -= c6 / r6_d;
            let fd = -6.0 * c6 / ((r2 + 0.09) * r6_d);

            let f_tot = fc + fd;
            qm_f[i][0] += f_tot * dx; qm_f[i][1] += f_tot * dy; qm_f[i][2] += f_tot * dz;
            qm_f[j][0] -= f_tot * dx; qm_f[j][1] -= f_tot * dy; qm_f[j][2] -= f_tot * dz;
        }
    }

    // QM-MM Electrostatic Embedding (exact equal-and-opposite Hellmann-Feynman forces)
    for i in 0..nq {
        for m in 0..nm {
            let dx = qm_pos[i][0] - mm_pos[m][0];
            let dy = qm_pos[i][1] - mm_pos[m][1];
            let dz = qm_pos[i][2] - mm_pos[m][2];
            let r_eff = (dx * dx + dy * dy + dz * dz + gamma_mm * gamma_mm).sqrt();
            energy += COULOMB_KJ_NM_MOL * q[i] * mm_q[m] / r_eff;
            let f_over_r = COULOMB_KJ_NM_MOL * q[i] * mm_q[m] / (r_eff * r_eff * r_eff);
            qm_f[i][0] += f_over_r * dx; qm_f[i][1] += f_over_r * dy; qm_f[i][2] += f_over_r * dz;
            mm_f[m][0] -= f_over_r * dx; mm_f[m][1] -= f_over_r * dy; mm_f[m][2] -= f_over_r * dz;
        }
    }

    XtbEmbeddedResult { energy_kj_mol: energy, qm_forces: qm_f, mm_forces: mm_f, qm_charges: q, scc_residual: residual }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scc_convergence_and_exact_qmmm_momentum_conservation() {
        let qm_pos = [[0.0, 0.0, 0.0], [0.096, 0.0, 0.0], [-0.024, 0.093, 0.0]];
        let qm_z = [8, 1, 1];
        let mm_pos = [[0.35, 0.12, -0.05], [0.42, -0.18, 0.10]];
        let mm_q = [0.5, -0.5];
        let res = eval_scc_tb_embedded(&qm_pos, &qm_z, &mm_pos, &mm_q);
        assert!(res.scc_residual < 1e-10, "SCC did not converge: {}", res.scc_residual);
        let mut net = [0.0; 3];
        for f in res.qm_forces.iter().chain(res.mm_forces.iter()) {
            net[0] += f[0]; net[1] += f[1]; net[2] += f[2];
        }
        let net_norm = (net[0]*net[0] + net[1]*net[1] + net[2]*net[2]).sqrt();
        assert!(net_norm < 1e-12, "QM+MM total momentum not conserved: {}", net_norm);
    }
}
