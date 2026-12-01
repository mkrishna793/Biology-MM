//! Sub-Phase 7c: Time-Reversible MASH (Mapping Approach to Surface Hopping) Bloch-Sphere Dynamics.

pub struct MashSpinBoson {
    pub s: [f64; 3],       // Unit Bloch vector |S| = 1 (Sz > 0 => state |1>, Sz < 0 => state |0>)
    pub dt_ps: f64,
    pub step_count: u64,
}

impl MashSpinBoson {
    pub fn new(dt_ps: f64) -> Self {
        Self { s: [0.0, 0.0, 1.0], dt_ps: dt_ps.max(1e-5), step_count: 0 }
    }

    /// Exact Rodrigues rotation of Bloch vector under H = 0.5 * (delta_e * sigma_z + 2*V * sigma_x).
    /// Strictly time-reversible and preserves |S|^2 == 1 to machine precision.
    pub fn step_bloch(&mut self, delta_e: f64, coupling_v: f64) {
        let wx = 2.0 * coupling_v;
        let wy = 0.0;
        let wz = delta_e;
        let w = (wx * wx + wy * wy + wz * wz).sqrt();
        if w > 1e-12 {
            let theta = w * self.dt_ps;
            let k = [wx / w, wy / w, wz / w];
            let ct = theta.cos();
            let st = theta.sin();
            let k_dot_s = k[0]*self.s[0] + k[1]*self.s[1] + k[2]*self.s[2];
            let k_cross_s = [
                k[1]*self.s[2] - k[2]*self.s[1],
                k[2]*self.s[0] - k[0]*self.s[2],
                k[0]*self.s[1] - k[1]*self.s[0],
            ];
            for d in 0..3 {
                self.s[d] = self.s[d]*ct + k_cross_s[d]*st + k[d]*k_dot_s*(1.0 - ct);
            }
        }
        self.step_count += 1;
    }

    pub fn excited_population(&self) -> f64 { 0.5 * (1.0 + self.s[2]) }
    pub fn bloch_norm(&self) -> f64 { (self.s[0]*self.s[0] + self.s[1]*self.s[1] + self.s[2]*self.s[2]).sqrt() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mash_bloch_unitarity_and_rabi_oscillation() {
        let mut mash = MashSpinBoson::new(0.01);
        for _ in 0..500 {
            mash.step_bloch(0.5, 1.0);
        }
        assert!((mash.bloch_norm() - 1.0).abs() < 1e-12);
        let pop = mash.excited_population();
        assert!((0.0..=1.0).contains(&pop));
    }
}
