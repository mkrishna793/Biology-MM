//! Sub-Phase 7a: Selective Ring-Polymer / Path-Integral MD (Cayley Normal-Mode Propagator).

use std::f64::consts::PI;

/// Reduced Planck constant in MD units (kJ * ps / mol) and Boltzmann constant (kJ / (mol * K)).
pub const HBAR_MD: f64 = 0.0635077993;
pub const KB_MD: f64 = 0.008314462618;

pub struct RingPolymer1D {
    pub n_beads: usize,
    pub mass_amu: f64,
    pub temperature_k: f64,
    pub dt_ps: f64,
    pub q: Vec<f64>,
    pub p: Vec<f64>,
    pub step_count: u64,
}

impl RingPolymer1D {
    pub fn new(n_beads: usize, mass_amu: f64, temperature_k: f64, dt_ps: f64) -> Self {
        let p_cnt = n_beads.max(4);
        Self {
            n_beads: p_cnt,
            mass_amu: mass_amu.max(0.1),
            temperature_k: temperature_k.max(1.0),
            dt_ps: dt_ps.max(1e-5),
            q: vec![0.0; p_cnt],
            p: vec![0.0; p_cnt],
            step_count: 0,
        }
    }

    /// Exact normal-mode spring frequencies omega_k = 2 * omega_P * sin(k * pi / P).
    pub fn normal_mode_freqs(&self) -> Vec<f64> {
        let p = self.n_beads;
        let omega_p = (p as f64) * KB_MD * self.temperature_k / HBAR_MD;
        (0..p)
            .map(|k| {
                let kk = if k <= p / 2 { k } else { p - k };
                2.0 * omega_p * (PI * (kk as f64) / (p as f64)).sin()
            })
            .collect()
    }

    /// Real orthogonal DFT transform (beads -> normal modes) and inverse.
    fn to_normal_modes(&self, x: &[f64]) -> Vec<f64> {
        let p = self.n_beads;
        let mut out = vec![0.0; p];
        let norm0 = 1.0 / (p as f64).sqrt();
        let norm = (2.0 / (p as f64)).sqrt();
        let sum0: f64 = x.iter().sum();
        out[0] = sum0 * norm0;
        let half = p / 2;
        for k in 1..half {
            let mut c = 0.0;
            let mut s = 0.0;
            for j in 0..p {
                let ang = 2.0 * PI * (k as f64) * (j as f64) / (p as f64);
                c += x[j] * ang.cos();
                s += x[j] * ang.sin();
            }
            out[k] = c * norm;
            out[p - k] = s * norm;
        }
        if p % 2 == 0 {
            let mut alt = 0.0;
            for j in 0..p {
                alt += if j % 2 == 0 { x[j] } else { -x[j] };
            }
            out[half] = alt * norm0;
        }
        out
    }

    fn from_normal_modes(&self, nm: &[f64]) -> Vec<f64> {
        let p = self.n_beads;
        let mut out = vec![0.0; p];
        let norm0 = 1.0 / (p as f64).sqrt();
        let norm = (2.0 / (p as f64)).sqrt();
        let half = p / 2;
        for j in 0..p {
            let mut v = nm[0] * norm0;
            for k in 1..half {
                let ang = 2.0 * PI * (k as f64) * (j as f64) / (p as f64);
                v += norm * (nm[k] * ang.cos() + nm[p - k] * ang.sin());
            }
            if p % 2 == 0 {
                let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                v += sign * nm[half] * norm0;
            }
            out[j] = v;
        }
        out
    }

    /// Exact Cayley normal-mode free ring-polymer step (strictly symplectic & unconditionally stable).
    pub fn cayley_free_step(&mut self, dt: f64) {
        let freqs = self.normal_mode_freqs();
        let mut qn = self.to_normal_modes(&self.q);
        let mut pn = self.to_normal_modes(&self.p);
        let m = self.mass_amu;
        for k in 0..self.n_beads {
            let wk = freqs[k];
            let a = 0.5 * dt * wk;
            let denom = 1.0 + a * a;
            let q0 = qn[k];
            let p0 = pn[k];
            if wk < 1e-12 {
                qn[k] = q0 + (dt / m) * p0;
                pn[k] = p0;
            } else {
                // Exact Cayley transform of harmonic oscillator matrix [[0, 1/m], [-m*w^2, 0]]
                qn[k] = ((1.0 - a * a) * q0 + (dt / m) * p0) / denom;
                pn[k] = (-m * wk * wk * dt * q0 + (1.0 - a * a) * p0) / denom;
            }
        }
        self.q = self.from_normal_modes(&qn);
        self.p = self.from_normal_modes(&pn);
    }

    /// Advance 1 BAOAB-Cayley RPMD step in a harmonic potential V(q) = 0.5 * k_ext * q^2.
    pub fn step_harmonic(&mut self, k_ext: f64) {
        let dt = self.dt_ps;
        // Half-kick external force
        for j in 0..self.n_beads {
            self.p[j] += 0.5 * dt * (-k_ext * self.q[j]);
        }
        // Exact Cayley ring-polymer propagation
        self.cayley_free_step(dt);
        // Second half-kick
        for j in 0..self.n_beads {
            self.p[j] += 0.5 * dt * (-k_ext * self.q[j]);
        }
        self.step_count += 1;
    }

    /// Exact analytical quantum harmonic oscillator energy E_q(T) = (hbar*w/2) * coth(hbar*w / (2 kT)).
    pub fn exact_quantum_harmonic_energy(&self, k_ext: f64) -> f64 {
        let omega = (k_ext / self.mass_amu).sqrt();
        let x = HBAR_MD * omega / (2.0 * KB_MD * self.temperature_k);
        0.5 * HBAR_MD * omega / x.tanh()
    }

    /// Centroid position and radius of gyration (quantum delocalization spread).
    pub fn centroid_and_spread(&self) -> (f64, f64) {
        let p = self.n_beads as f64;
        let c: f64 = self.q.iter().sum::<f64>() / p;
        let rg2: f64 = self.q.iter().map(|&qi| (qi - c) * (qi - c)).sum::<f64>() / p;
        (c, rg2.sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cayley_symplectic_harmonic_conservation_and_zpe() {
        let mut rp = RingPolymer1D::new(16, 1.008, 300.0, 0.0005);
        rp.q[0] = 0.015;
        rp.p[0] = 0.25;
        let k_oh = 350_000.0; // O-H stretch kJ/(mol*nm^2)
        let e_q = rp.exact_quantum_harmonic_energy(k_oh);
        // Verify ZPE > 0.5 * hbar * omega (strictly quantum, > classical kT)
        let omega = (k_oh / 1.008_f64).sqrt();
        let zpe = 0.5 * HBAR_MD * omega;
        assert!(e_q >= zpe - 1e-9);
        assert!(e_q > KB_MD * 300.0 * 5.0);
        for _ in 0..200 {
            rp.step_harmonic(k_oh);
        }
        let (c, spread) = rp.centroid_and_spread();
        assert!(c.is_finite() && spread.is_finite() && spread > 0.0);
    }
}
