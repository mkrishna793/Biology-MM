/-
Weighted multi-group harmonic decomposition, per-site forces, and exact
momentum conservation.

Extends `Harmonic.lean` and `General.lean` to weighted sites `WSite := Rat × V3`
with total weight `wSum`, weighted moment `wMoment`, weighted residual `wResid`,
and weighted residual vector sum `wResSum`.
-/

import Init.Grind
import Foundation.Vec3
import Foundation.Harmonic
import Foundation.Forces

namespace Foundation

open V3

/-- A weighted 3D site `(weight, position)`. -/
abbrev WSite := Rat × V3

/-- Total weight `∑ w_i`. -/
def wSum (A : List WSite) : Rat :=
  ssum (A.map (fun s => s.1))

/-- Weighted first moment `∑ w_i q_i`. -/
def wMoment (A : List WSite) : V3 :=
  vsum (A.map (fun s => V3.smul s.1 s.2))

/-- Weighted squared residual `∑ w_i ‖q_i - a‖²`. -/
def wResid (A : List WSite) (a : V3) : Rat :=
  ssum (A.map (fun s => s.1 * V3.normSq (V3.sub s.2 a)))

/-- Weighted residual vector sum `∑ w_i (q_i - a)`. -/
def wResSum (A : List WSite) (a : V3) : V3 :=
  vsum (A.map (fun s => V3.smul s.1 (V3.sub s.2 a)))

/-- Weighted bipartite squared-distance sum `∑_{i,j} w_i w_j ‖q_i - q_j‖²`. -/
def wPairSum (A B : List WSite) : Rat :=
  ssum (A.map (fun s => ssum (B.map (fun t => s.1 * t.1 * V3.normSq (V3.sub s.2 t.2)))))

/-! ### List helpers over `WSite` -/

theorem w_ssum_map_congr (l : List WSite) (f g : WSite → Rat) (h : ∀ x, f x = g x) :
    ssum (l.map f) = ssum (l.map g) := by
  induction l with
  | nil => rfl
  | cons x xs ih => simp only [List.map_cons, ssum_cons, h x, ih]

theorem w_ssum_map_mul_left (c : Rat) (l : List WSite) (f : WSite → Rat) :
    ssum (l.map (fun x => c * f x)) = c * ssum (l.map f) := by
  induction l with
  | nil => simp only [List.map_nil, ssum_nil]; grind
  | cons x xs ih => simp only [List.map_cons, ssum_cons, ih]; grind

theorem w_ssum_map6 (l : List WSite) (f1 f2 f3 f4 f5 f6 : WSite → Rat) :
    ssum (l.map (fun x => f1 x + f2 x + f3 x + f4 x - f5 x - f6 x)) =
      ssum (l.map f1) + ssum (l.map f2) + ssum (l.map f3) + ssum (l.map f4)
        - ssum (l.map f5) - ssum (l.map f6) := by
  induction l with
  | nil => simp only [List.map_nil, ssum_nil]; grind
  | cons x xs ih => simp only [List.map_cons, ssum_cons, ih]; grind

theorem w_ssum_dot_vsum (l : List WSite) (u : V3) (f : WSite → V3) :
    ssum (l.map (fun x => V3.dot u (f x))) = V3.dot u (vsum (l.map f)) := by
  induction l with
  | nil => simp only [List.map_nil, vsum_nil, ssum_nil, V3.dot_zero_right]
  | cons x xs ih =>
    simp only [List.map_cons, vsum_cons, ssum_cons, ih]
    rw [V3.dot_add_right]

theorem w_ssum_vsum_dot (l : List WSite) (u : V3) (f : WSite → V3) :
    ssum (l.map (fun x => V3.dot (f x) u)) = V3.dot (vsum (l.map f)) u := by
  induction l with
  | nil => simp only [List.map_nil, vsum_nil, ssum_nil, V3.dot_zero_left]
  | cons x xs ih =>
    simp only [List.map_cons, vsum_cons, ssum_cons, ih]
    rw [V3.dot_add_left]

theorem w_vsum_map_congr (l : List WSite) (f g : WSite → V3) (h : ∀ x, f x = g x) :
    vsum (l.map f) = vsum (l.map g) := by
  induction l with
  | nil => rfl
  | cons x xs ih => simp only [List.map_cons, vsum_cons, h x, ih]

theorem w_vsum_map_smul (c : Rat) (l : List WSite) (f : WSite → V3) :
    vsum (l.map (fun x => V3.smul c (f x))) = V3.smul c (vsum (l.map f)) := by
  induction l with
  | nil => simp only [List.map_nil, vsum_nil, V3.smul_zero]
  | cons x xs ih =>
    simp only [List.map_cons, vsum_cons, ih]
    rw [V3.smul_add]

theorem w_vsum_map_sub (l : List WSite) (f g : WSite → V3) :
    vsum (l.map (fun x => V3.sub (f x) (g x))) =
      V3.sub (vsum (l.map f)) (vsum (l.map g)) := by
  induction l with
  | nil => simp only [List.map_nil, vsum_nil, V3.sub_self]
  | cons x xs ih =>
    simp only [List.map_cons, vsum_cons, ih]
    apply V3.ext <;> simp only [V3.add, V3.sub] <;> grind

theorem w_dot_smul_right (c : Rat) (u v : V3) :
    V3.dot u (V3.smul c v) = c * V3.dot u v := by
  cases u; cases v; simp only [V3.dot, V3.smul]; grind

theorem w_dot_smul_left (c : Rat) (u v : V3) :
    V3.dot (V3.smul c u) v = c * V3.dot u v := by
  cases u; cases v; simp only [V3.dot, V3.smul]; grind

/-! ### Weighted centroid/residual decomposition -/

theorem weighted_pointwise_decomp (w1 w2 : Rat) (q r a b : V3) :
    w1 * w2 * V3.normSq (V3.sub q r) =
      (w1 * w2) * V3.normSq (V3.sub a b)
        + w2 * (w1 * V3.normSq (V3.sub q a))
        + w1 * (w2 * V3.normSq (V3.sub r b))
        + 2 * w2 * V3.dot (V3.sub a b) (V3.smul w1 (V3.sub q a))
        - 2 * w1 * V3.dot (V3.sub a b) (V3.smul w2 (V3.sub r b))
        - 2 * V3.dot (V3.smul w1 (V3.sub q a)) (V3.smul w2 (V3.sub r b)) := by
  have hp := V3.pointwise_decomp q r a b
  rw [hp, w_dot_smul_right, w_dot_smul_right, w_dot_smul_left, w_dot_smul_right]
  grind

theorem weighted_inner_decomp (B : List WSite) (a b : V3) (s : WSite) :
    ssum (B.map (fun t => s.1 * t.1 * V3.normSq (V3.sub s.2 t.2))) =
      s.1 * wSum B * V3.normSq (V3.sub a b)
        + wSum B * (s.1 * V3.normSq (V3.sub s.2 a))
        + s.1 * wResid B b
        + 2 * wSum B * V3.dot (V3.sub a b) (V3.smul s.1 (V3.sub s.2 a))
        - 2 * s.1 * V3.dot (V3.sub a b) (wResSum B b)
        - 2 * V3.dot (V3.smul s.1 (V3.sub s.2 a)) (wResSum B b) := by
  rw [w_ssum_map_congr B _ _ (fun t => weighted_pointwise_decomp s.1 t.1 s.2 t.2 a b)]
  rw [w_ssum_map6]
  have h1 : ssum (B.map (fun t => (s.1 * t.1) * V3.normSq (V3.sub a b))) =
      s.1 * wSum B * V3.normSq (V3.sub a b) := by
    rw [w_ssum_map_congr B _ (fun t => (s.1 * V3.normSq (V3.sub a b)) * t.1) (fun t => by grind)]
    rw [w_ssum_map_mul_left]
    simp only [wSum]; grind
  have h2 : ssum (B.map (fun t => t.1 * (s.1 * V3.normSq (V3.sub s.2 a)))) =
      wSum B * (s.1 * V3.normSq (V3.sub s.2 a)) := by
    rw [w_ssum_map_congr B _ (fun t => (s.1 * V3.normSq (V3.sub s.2 a)) * t.1) (fun t => by grind)]
    rw [w_ssum_map_mul_left]
    simp only [wSum]; grind
  have h3 : ssum (B.map (fun t => s.1 * (t.1 * V3.normSq (V3.sub t.2 b)))) =
      s.1 * wResid B b := by
    rw [w_ssum_map_mul_left]
    rfl
  have h4 : ssum (B.map (fun t => 2 * t.1 * V3.dot (V3.sub a b) (V3.smul s.1 (V3.sub s.2 a)))) =
      2 * wSum B * V3.dot (V3.sub a b) (V3.smul s.1 (V3.sub s.2 a)) := by
    rw [w_ssum_map_congr B _
      (fun t => (2 * V3.dot (V3.sub a b) (V3.smul s.1 (V3.sub s.2 a))) * t.1) (fun t => by grind)]
    rw [w_ssum_map_mul_left]
    simp only [wSum]; grind
  have h5 : ssum (B.map (fun t => 2 * s.1 * V3.dot (V3.sub a b) (V3.smul t.1 (V3.sub t.2 b)))) =
      2 * s.1 * V3.dot (V3.sub a b) (wResSum B b) := by
    rw [w_ssum_map_mul_left, w_ssum_dot_vsum]
    rfl
  have h6 : ssum (B.map (fun t => 2 * V3.dot (V3.smul s.1 (V3.sub s.2 a)) (V3.smul t.1 (V3.sub t.2 b)))) =
      2 * V3.dot (V3.smul s.1 (V3.sub s.2 a)) (wResSum B b) := by
    rw [w_ssum_map_mul_left, w_ssum_dot_vsum]
    rfl
  rw [h1, h2, h3, h4, h5, h6]

/-- **General exact weighted centroid/residual + cross-correction identity.** -/
theorem weighted_pairSum_decomp (A B : List WSite) (a b : V3) :
    wPairSum A B =
      wSum A * wSum B * V3.normSq (V3.sub a b)
        + wSum B * wResid A a
        + wSum A * wResid B b
        + 2 * wSum B * V3.dot (V3.sub a b) (wResSum A a)
        - 2 * wSum A * V3.dot (V3.sub a b) (wResSum B b)
        - 2 * V3.dot (wResSum A a) (wResSum B b) := by
  rw [wPairSum]
  rw [w_ssum_map_congr A _ _ (fun s => weighted_inner_decomp B a b s)]
  rw [w_ssum_map6]
  have h1 : ssum (A.map (fun s => s.1 * wSum B * V3.normSq (V3.sub a b))) =
      wSum A * wSum B * V3.normSq (V3.sub a b) := by
    rw [w_ssum_map_congr A _ (fun s => (wSum B * V3.normSq (V3.sub a b)) * s.1) (fun s => by grind)]
    rw [w_ssum_map_mul_left]
    simp only [wSum]; grind
  have h2 : ssum (A.map (fun s => wSum B * (s.1 * V3.normSq (V3.sub s.2 a)))) =
      wSum B * wResid A a := by
    rw [w_ssum_map_mul_left]
    rfl
  have h3 : ssum (A.map (fun s => s.1 * wResid B b)) = wSum A * wResid B b := by
    rw [w_ssum_map_congr A _ (fun s => wResid B b * s.1) (fun s => by grind)]
    rw [w_ssum_map_mul_left]
    simp only [wSum]; grind
  have h4 : ssum (A.map (fun s => 2 * wSum B * V3.dot (V3.sub a b) (V3.smul s.1 (V3.sub s.2 a)))) =
      2 * wSum B * V3.dot (V3.sub a b) (wResSum A a) := by
    rw [w_ssum_map_mul_left, w_ssum_dot_vsum]
    rfl
  have h5 : ssum (A.map (fun s => 2 * s.1 * V3.dot (V3.sub a b) (wResSum B b))) =
      2 * wSum A * V3.dot (V3.sub a b) (wResSum B b) := by
    rw [w_ssum_map_congr A _ (fun s => (2 * V3.dot (V3.sub a b) (wResSum B b)) * s.1) (fun s => by grind)]
    rw [w_ssum_map_mul_left]
    simp only [wSum]; grind
  have h6 : ssum (A.map (fun s => 2 * V3.dot (V3.smul s.1 (V3.sub s.2 a)) (wResSum B b))) =
      2 * V3.dot (wResSum A a) (wResSum B b) := by
    rw [w_ssum_map_mul_left, w_ssum_vsum_dot]
    rfl
  rw [h1, h2, h3, h4, h5, h6]

/-- Specialization when `a`, `b` are weighted centroids (`wResSum A a = 0`, `wResSum B b = 0`). -/
theorem weighted_pairSum_decomp_centroid (A B : List WSite) (a b : V3)
    (hA : wResSum A a = V3.zero) (hB : wResSum B b = V3.zero) :
    wPairSum A B =
      wSum A * wSum B * V3.normSq (V3.sub a b)
        + wSum B * wResid A a
        + wSum A * wResid B b := by
  rw [weighted_pairSum_decomp A B a b, hA, hB, V3.dot_zero_right, V3.dot_zero_left]
  grind

/-! ### Weighted per-site forces and momentum conservation -/

/-- Weighted force-sum accumulation `∑_{j ∈ B} w_j (q - q_j)`. -/
def wForceSum (B : List WSite) (q : V3) : V3 :=
  vsum (B.map (fun t => V3.smul t.1 (V3.sub q t.2)))

/-- Force on a weighted site `s = (w_i, q_i)` from group `B` with stiffness `k`:
`F_i = -k * w_i * ∑_{j ∈ B} w_j (q_i - q_j)`. -/
def wForceOnA (B : List WSite) (k : Rat) (s : WSite) : V3 :=
  V3.smul (-(k * s.1)) (wForceSum B s.2)

theorem wForceSum_eq (B : List WSite) (q : V3) :
    wForceSum B q = V3.sub (V3.smul (wSum B) q) (wMoment B) := by
  induction B with
  | nil =>
    simp only [wForceSum, wSum, wMoment, List.map_nil, vsum_nil, ssum_nil, V3.zero_smul, V3.sub_self]
  | cons t ts ih =>
    simp only [wForceSum, wSum, wMoment, List.map_cons, vsum_cons, ssum_cons] at ih ⊢
    rw [ih]
    apply V3.ext <;> simp only [V3.add, V3.sub, V3.smul] <;> grind

/-- **Exact weighted per-site force:** `F_i = -k * w_i * (W_B * q_i - M_B)`. -/
theorem weighted_forceOnA_eq (B : List WSite) (k : Rat) (s : WSite) :
    wForceOnA B k s =
      V3.smul (-(k * s.1)) (V3.sub (V3.smul (wSum B) s.2) (wMoment B)) := by
  rw [wForceOnA, wForceSum_eq]

/-- Total force on group `A` due to group `B`. -/
def wTotalForceA (A B : List WSite) (k : Rat) : V3 :=
  vsum (A.map (fun s => wForceOnA B k s))

/-- Total force on group `B` due to group `A`. -/
def wTotalForceB (A B : List WSite) (k : Rat) : V3 :=
  vsum (B.map (fun t => wForceOnA A k t))

theorem wTotalForceA_eq (A B : List WSite) (k : Rat) :
    wTotalForceA A B k =
      V3.smul (-k) (V3.sub (V3.smul (wSum B) (wMoment A)) (V3.smul (wSum A) (wMoment B))) := by
  induction A with
  | nil =>
    simp only [wTotalForceA, wSum, wMoment, List.map_nil, vsum_nil, ssum_nil,
      V3.smul_zero, V3.zero_smul, V3.sub_self]
  | cons s ss ih =>
    simp only [wTotalForceA, List.map_cons, vsum_cons] at ih ⊢
    rw [ih, weighted_forceOnA_eq]
    simp only [wSum, wMoment, List.map_cons, vsum_cons, ssum_cons]
    apply V3.ext <;> simp only [V3.add, V3.sub, V3.smul] <;> grind

theorem wTotalForceB_eq (A B : List WSite) (k : Rat) :
    wTotalForceB A B k =
      V3.smul (-k) (V3.sub (V3.smul (wSum A) (wMoment B)) (V3.smul (wSum B) (wMoment A))) :=
  wTotalForceA_eq B A k

/-- **Exact internal momentum conservation for weighted groups:**
`totalForceA + totalForceB = V3.zero`. -/
theorem weighted_total_force_zero (A B : List WSite) (k : Rat) :
    V3.add (wTotalForceA A B k) (wTotalForceB A B k) = V3.zero := by
  rw [wTotalForceA_eq, wTotalForceB_eq]
  apply V3.ext <;> simp only [V3.add, V3.sub, V3.smul, V3.zero] <;> grind

end Foundation
