/-
Exact algebraic identities for two-level Particle-Mesh Ewald / split-operator
blending `E + c * L` over `V3` and over lists of mode pairs `(E_k, L_k)`.
-/

import Init.Grind
import Foundation.Vec3
import Foundation.Shadow

namespace Foundation

open V3

/-- Non-negativity of `normSq u` in exact rational arithmetic. -/
theorem normSq_nonneg (u : V3) : 0 ≤ normSq u := by
  cases u with
  | mk x y z =>
    simp only [normSq, dot]
    have hx := sq_nonneg_rat x
    have hy := sq_nonneg_rat y
    have hz := sq_nonneg_rat z
    exact Rat.add_nonneg (Rat.add_nonneg hx hy) hz

/-- **Two-PME quadratic identity (single mode).** -/
theorem two_pme_quadratic_identity (E L : V3) (c : Rat) :
    normSq (add E (smul c L)) + (1 - c * c) * normSq L =
      normSq E + 2 * c * dot E L + normSq L := by
  cases E; cases L
  simp only [normSq, dot, add, smul]
  grind

/-- **Non-negativity of the residual term** for `c^2 ≤ 1`. -/
theorem two_pme_residual_nonneg (L : V3) (c : Rat) (hc : c * c ≤ 1) :
    0 ≤ (1 - c * c) * normSq L := by
  have h1 : 0 ≤ 1 - c * c := by grind
  exact Rat.mul_nonneg h1 (normSq_nonneg L)

/-- Endpoint at `c = 1`: recovers `‖E + L‖²`. -/
theorem two_pme_endpoint_one (E L : V3) :
    normSq (add E (smul 1 L)) + (1 - 1 * 1) * normSq L = normSq (add E L) := by
  rw [smul_one]
  grind

/-- Endpoint at `c = 0`: recovers `‖E‖² + ‖L‖²`. -/
theorem two_pme_endpoint_zero (E L : V3) :
    normSq (add E (smul 0 L)) + (1 - 0 * 0) * normSq L = normSq E + normSq L := by
  rw [zero_smul, add_zero]
  grind

/-- **Two-PME endpoint evaluations** at `c = 1` and `c = 0`. -/
theorem two_pme_endpoints (E L : V3) :
    (normSq (add E (smul 1 L)) + (1 - 1 * 1) * normSq L = normSq (add E L)) ∧
    (normSq (add E (smul 0 L)) + (1 - 0 * 0) * normSq L = normSq E + normSq L) :=
  ⟨two_pme_endpoint_one E L, two_pme_endpoint_zero E L⟩

/-- **List-level sum version** over mode pairs `(E_k, L_k)`. -/
theorem two_pme_modes_identity (modes : List (V3 × V3)) (c : Rat) :
    ssum (modes.map (fun p => normSq (add p.1 (smul c p.2))))
      + (1 - c * c) * ssum (modes.map (fun p => normSq p.2))
    = ssum (modes.map (fun p => normSq p.1))
      + 2 * c * ssum (modes.map (fun p => dot p.1 p.2))
      + ssum (modes.map (fun p => normSq p.2)) := by
  induction modes with
  | nil =>
    simp only [List.map_nil, ssum_nil]
    grind
  | cons p rest ih =>
    rcases p with ⟨E, L⟩
    simp only [List.map_cons, ssum_cons] at ih ⊢
    have hpt := two_pme_quadratic_identity E L c
    grind

end Foundation
