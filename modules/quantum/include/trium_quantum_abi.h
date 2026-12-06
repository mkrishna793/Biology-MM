/* Biology-MM experimental quantum prototype ABI.
 *
 * Isolation Contract:
 *   Compiled in a separate Cargo workspace (`modules/quantum/`) to `libtrium_quantum.{so,dylib}`.
 *   The classical engine neither links to nor loads this library.
 */

#ifndef TRIUM_QUANTUM_ABI_H
#define TRIUM_QUANTUM_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TRIUM_QMODE_RPMD = 0,          /* 7a: Selective Ring-Polymer / Path-Integral MD (Cayley) */
    TRIUM_QMODE_SCALAR_CHARGE = 1, /* Scalar charge equilibration and damped dispersion */
    TRIUM_QMODE_XTB = TRIUM_QMODE_SCALAR_CHARGE, /* Legacy ABI name */
    TRIUM_QMODE_NONADIABATIC = 2,  /* 7c: Time-Reversible MASH Bloch-Sphere / FMO Exciton */
    TRIUM_QMODE_SPIN = 3           /* 7d: Open-Quantum Radical-Pair Spin Density Matrix */
} TriumQuantumMode;

typedef struct TriumQuantumHandle TriumQuantumHandle;

typedef struct {
    double quantum_energy_kj_mol;
    double zpe_or_kinetic_kj_mol;
    double primary_observable;     /* 7a: bead_spread_nm | 7b: scc_residual | 7c: excited_pop | 7d: singlet_yield */
    double secondary_observable;   /* 7a: centroid_x_nm  | 7b: qm_mm_net_f  | 7c: bloch_norm  | 7d: triplet_yield */
    uint64_t step_count;
} TriumQuantumObservables;

/* 1. Initialize an isolated quantum engine instance for `mode` and `n_dof` (beads/atoms/sites). */
TriumQuantumHandle* trium_quantum_init(int32_t mode, int32_t n_dof, double temperature_k, double dt_ps);

/* 2. Evaluate embedded quantum energy & forces coupled to classical MM positions/charges. */
int32_t trium_quantum_eval_embedded(
    TriumQuantumHandle* handle,
    int32_t n_qm,
    const double* qm_pos_nm,
    const int32_t* qm_atomic_numbers,
    int32_t n_mm,
    const double* mm_pos_nm,
    const double* mm_charges,
    double* out_qm_forces,
    double* out_mm_forces,
    double* out_energy_kj_mol
);

/* 3. Advance internal quantum degrees of freedom (beads, Bloch vector, or spin density matrix). */
int32_t trium_quantum_step_quantum_dof(TriumQuantumHandle* handle, int32_t n_steps, double param_a, double param_b);

/* 4. Read quantum observables (ZPE, singlet yield, coherence/population, SCC residual). */
int32_t trium_quantum_get_observables(const TriumQuantumHandle* handle, TriumQuantumObservables* out_obs);

/* 5. Destroy handle and release all memory cleanly. */
void trium_quantum_destroy(TriumQuantumHandle* handle);

#ifdef __cplusplus
}
#endif

#endif /* TRIUM_QUANTUM_ABI_H */
