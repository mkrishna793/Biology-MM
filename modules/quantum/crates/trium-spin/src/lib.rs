//! Sub-Phase 7d: Open-Quantum Radical-Pair Spin Density Matrix & Haberkorn Singlet Yield.
//!
//! Propagates the 2-electron + 1-nucleus (8x8 complex) spin density matrix rho_S(t) under
//! Zeeman + anisotropic hyperfine tensor A = diag(A_perp, A_perp, A_par) + Haberkorn
//! singlet/triplet recombination: d(rho)/dt = -i[H, rho] - (k_S/2){P_S, rho} - (k_T/2){P_T, rho}.

#[derive(Clone, Copy, Default)]
pub struct C64 { pub re: f64, pub im: f64 }

impl C64 {
    pub const fn new(re: f64, im: f64) -> Self { Self { re, im } }
    pub fn add(self, o: Self) -> Self { Self::new(self.re + o.re, self.im + o.im) }
    pub fn sub(self, o: Self) -> Self { Self::new(self.re - o.re, self.im - o.im) }
    pub fn mul(self, o: Self) -> Self { Self::new(self.re*o.re - self.im*o.im, self.re*o.im + self.im*o.re) }
    pub fn scale(self, s: f64) -> Self { Self::new(self.re * s, self.im * s) }
}

const DIM: usize = 8; // |e1 in {up,dn}, e2 in {up,dn}, nuc in {up,dn}>

fn mat_mul(a: &[[C64; DIM]; DIM], b: &[[C64; DIM]; DIM]) -> [[C64; DIM]; DIM] {
    let mut c = [[C64::default(); DIM]; DIM];
    for i in 0..DIM {
        for k in 0..DIM {
            let aik = a[i][k];
            if aik.re == 0.0 && aik.im == 0.0 { continue; }
            for j in 0..DIM {
                c[i][j] = c[i][j].add(aik.mul(b[k][j]));
            }
        }
    }
    c
}

/// Compute singlet yield Phi_S(theta_rad, b_field_uT) for an anisotropic radical pair (cryptochrome).
pub fn compute_radical_pair_singlet_yield(
    theta_rad: f64,
    b_field_ut: f64,
    a_par_mhz: f64,
    a_perp_mhz: f64,
    k_recomb: f64,
    n_steps: usize,
    dt: f64,
) -> (f64, f64) {
    // Electron Larmor frequency ~ 0.028 MHz/uT -> angular frequency in rad/us
    let omega_0 = 2.0 * std::f64::consts::PI * 0.028 * b_field_ut;
    let bx = omega_0 * theta_rad.sin();
    let bz = omega_0 * theta_rad.cos();
    let ax = 2.0 * std::f64::consts::PI * a_perp_mhz;
    let az = 2.0 * std::f64::consts::PI * a_par_mhz;

    // Build 8x8 Spin Hamiltonian H = B.(S1 + S2) + S1 . A . I
    let mut h = [[C64::default(); DIM]; DIM];
    for r in 0..DIM {
        let e1 = if (r >> 2) & 1 == 0 { 0.5 } else { -0.5 };
        let e2 = if (r >> 1) & 1 == 0 { 0.5 } else { -0.5 };
        let nu = if r & 1 == 0 { 0.5 } else { -0.5 };
        // Diagonal Z terms: Bz*(S1z + S2z) + Az*S1z*Iz
        h[r][r] = C64::new(bz * (e1 + e2) + az * e1 * nu, 0.0);
        // X Zeeman flips on e1 and e2
        let r_e1 = r ^ 4;
        h[r][r_e1] = h[r][r_e1].add(C64::new(0.5 * bx, 0.0));
        let r_e2 = r ^ 2;
        h[r][r_e2] = h[r][r_e2].add(C64::new(0.5 * bx, 0.0));
        // Transverse hyperfine Ax*(S1x*Ix + S1y*Iy) = 0.5*Ax*(S1+ I- + S1- I+)
        let b_e1 = (r >> 2) & 1;
        let b_nu = r & 1;
        if b_e1 != b_nu {
            let r_flip = r ^ 5;
            h[r][r_flip] = h[r][r_flip].add(C64::new(0.5 * ax, 0.0));
        }
    }

    // Singlet projector P_S = |S><S| x I_nuc, where |S> = (|01> - |10>)/sqrt(2)
    let mut ps = [[C64::default(); DIM]; DIM];
    let mut rho = [[C64::default(); DIM]; DIM];
    for nuc in 0..2 {
        let i01 = (0 << 2) | (1 << 1) | nuc;
        let i10 = (1 << 2) | (0 << 1) | nuc;
        ps[i01][i01] = C64::new(0.5, 0.0);
        ps[i10][i10] = C64::new(0.5, 0.0);
        ps[i01][i10] = C64::new(-0.5, 0.0);
        ps[i10][i01] = C64::new(-0.5, 0.0);
        // Initial state: thermal singlet rho(0) = P_S / 2
        rho[i01][i01] = C64::new(0.25, 0.0);
        rho[i10][i10] = C64::new(0.25, 0.0);
        rho[i01][i10] = C64::new(-0.25, 0.0);
        rho[i10][i01] = C64::new(-0.25, 0.0);
    }

    // RK4 integration of d(rho)/dt = -i[H, rho] - k_recomb * rho (symmetric Haberkorn k_S = k_T = k_recomb)
    let deriv = |r_mat: &[[C64; DIM]; DIM]| -> [[C64; DIM]; DIM] {
        let hr = mat_mul(&h, r_mat);
        let rh = mat_mul(r_mat, &h);
        let mut dr = [[C64::default(); DIM]; DIM];
        for i in 0..DIM {
            for j in 0..DIM {
                let comm = hr[i][j].sub(rh[i][j]);
                // -i * (re + i*im) = im - i*re
                let liouv = C64::new(comm.im, -comm.re);
                dr[i][j] = liouv.sub(r_mat[i][j].scale(k_recomb));
            }
        }
        dr
    };

    let mut phi_s = 0.0;
    let mut phi_t = 0.0;
    for _ in 0..n_steps {
        // Accumulate singlet & triplet yields
        let mut tr_ps = 0.0;
        let mut tr_tot = 0.0;
        for i in 0..DIM {
            tr_tot += rho[i][i].re;
            for k in 0..DIM {
                tr_ps += ps[i][k].mul(rho[k][i]).re;
            }
        }
        phi_s += k_recomb * tr_ps * dt;
        phi_t += k_recomb * (tr_tot - tr_ps) * dt;

        // RK4 step
        let k1 = deriv(&rho);
        let mut tmp = [[C64::default(); DIM]; DIM];
        for i in 0..DIM { for j in 0..DIM { tmp[i][j] = rho[i][j].add(k1[i][j].scale(0.5 * dt)); } }
        let k2 = deriv(&tmp);
        for i in 0..DIM { for j in 0..DIM { tmp[i][j] = rho[i][j].add(k2[i][j].scale(0.5 * dt)); } }
        let k3 = deriv(&tmp);
        for i in 0..DIM { for j in 0..DIM { tmp[i][j] = rho[i][j].add(k3[i][j].scale(dt)); } }
        let k4 = deriv(&tmp);
        for i in 0..DIM {
            for j in 0..DIM {
                let sum = k1[i][j].add(k2[i][j].scale(2.0)).add(k3[i][j].scale(2.0)).add(k4[i][j]);
                rho[i][j] = rho[i][j].add(sum.scale(dt / 6.0));
            }
        }
    }
    (phi_s, phi_t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cryptochrome_radical_pair_anisotropy_and_conservation() {
        let (s0, t0) = compute_radical_pair_singlet_yield(0.0, 50.0, 10.0, 0.0, 1.0, 400, 0.015);
        let (s90, t90) = compute_radical_pair_singlet_yield(std::f64::consts::FRAC_PI_2, 50.0, 10.0, 0.0, 1.0, 400, 0.015);
        // Total probability Phi_S + Phi_T converges to ~1.0 (1 - exp(-k*T))
        assert!((s0 + t0 - 1.0).abs() < 0.01, "Total yield not conserved: {}", s0 + t0);
        assert!((s90 + t90 - 1.0).abs() < 0.01);
        // Anisotropic hyperfine tensor MUST produce a measurable geomagnetic compass anisotropy |Phi_S(0) - Phi_S(90)| > 0.01
        assert!((s0 - s90).abs() > 0.01, "Expected radical-pair magnetic compass anisotropy: s0={} s90={}", s0, s90);
    }
}
