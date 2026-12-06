# Biology-MM Research Validation Report (Phases 1–3)

Overall Status: **PASS**

| Tier | Status | Key Empirical Metrics | Runtime |
| :--- | :--- | :--- | ---: |
| Tier 1: Force/Energy Parity & NVE Conservation | **PASS** | `platform=CPU`, `n_atoms=849`, `rel_energy_err=1.8867033870415338e-07`, `rel_force_err=8.630246705089953e-06`, `nve_rel_drift_60steps=0.0015726079321421427` | 0.738 s |
| Tier 2: Explicit TIP3P Water Thermophysics (300 K, 1 bar NPT) | **PASS** | `platform=CPU`, `n_waters=346`, `density_g_cm3=0.9999`, `density_std=0.0056`, `oo_rdf_first_peak_nm=0.275`, `pe_per_water_kj_mol=-39.418` | 11.936 s |
| Tier 3: Alchemical Soft-Core BAR/MBAR Consistency | **PASS** | `dg_mbar_kj_mol=-20.1846`, `dg_bar_kj_mol=-20.769`, `bar_mbar_diff_kj_mol=0.5844`, `min_adjacent_overlap=0.134` | 0.206 s |
| Tier 4: Solvated Peptide NPT (4 fs HMR + HBonds) | **PASS** | `platform=CPU`, `n_atoms=962`, `n_waters=308`, `solute_rmsd_nm=0.1555`, `temperature_K=302.17`, `potential_energy_kj_mol=-13759.0` | 2.553 s |
