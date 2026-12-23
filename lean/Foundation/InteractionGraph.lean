/-
Composable interaction-graph factors over multi-atom configurations, and
multi-mode Verlet shadow Hamiltonian conservation.

A `Factor` packages an energy `U : State → Rat`, per-atom force
`F : State → State`, and quadratic curvature form `Q : State → State → Rat`,
together with proofs of the exact rational perturbation/gradient law and exact
internal momentum conservation. List composition (`compositeU`, `compositeF`,
`compositeQ`) preserves both invariants by structural induction on `List Factor`.
-/

import Init.Grind
import Foundation.Vec3
import Foundation.Shadow

namespace Foundation

open V3

/-- Configuration state: list of 3-vector site positions. -/
abbrev State := List V3

/-- Pointwise addition of two state vectors (truncates to the shorter list). -/
def addState (q v : State) : State :=
  List.zipWith V3.add q v

/-- Uniform scalar multiplication of a state vector. -/
def smulState (t : Rat) (v : State) : State :=
  v.map (V3.smul t)

/-- Euclidean inner product on configuration states. -/
def dotState (u v : State) : Rat :=
  ssum (List.zipWith V3.dot u v)

/-- Zero-padded vector addition for accumulating per-atom force lists. -/
def addForce : State → State → State
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => V3.add x y :: addForce xs ys

theorem vsum_addForce (xs ys : State) :
    vsum (addForce xs ys) = V3.add (vsum xs) (vsum ys) := by
  induction xs generalizing ys with
  | nil =>
    simp only [addForce, vsum_nil, V3.zero_add]
  | cons x xs ih =>
    cases ys with
    | nil =>
      simp only [addForce, vsum_nil, V3.add_zero]
    | cons y ys =>
      simp only [addForce, vsum_cons, ih]
      exact V3.add_comm4 x y (vsum xs) (vsum ys)

theorem dotState_nil_left (v : State) : dotState [] v = 0 := by
  simp only [dotState, List.zipWith_nil_left, ssum_nil]

theorem dotState_nil_right (u : State) : dotState u [] = 0 := by
  cases u <;> simp only [dotState, List.zipWith_nil_right, ssum_nil]

theorem dotState_addForce (xs ys v : State) :
    dotState (addForce xs ys) v = dotState xs v + dotState ys v := by
  induction xs generalizing ys v with
  | nil =>
    simp only [addForce, dotState_nil_left]; grind
  | cons x xs ih =>
    cases ys with
    | nil =>
      simp only [addForce, dotState_nil_left]; grind
    | cons y ys =>
      cases v with
      | nil =>
        simp only [addForce, dotState_nil_right]; grind
      | cons z zs =>
        simp only [addForce, dotState, List.zipWith_cons_cons, ssum_cons] at ih ⊢
        rw [V3.dot_add_left, ih]
        grind

/-- A composable interaction factor with exact energy/force consistency and
internal momentum conservation. -/
structure Factor where
  U : State → Rat
  F : State → State
  Q : State → State → Rat
  pert : ∀ (q v : State) (t : Rat),
    U (addState q (smulState t v)) = U q - t * dotState (F q) v + t * t * Q q v
  mom : ∀ (q : State), vsum (F q) = V3.zero

/-- Composite potential energy of a list of factors. -/
def compositeU (fs : List Factor) (q : State) : Rat :=
  ssum (fs.map (fun f => f.U q))

/-- Composite per-atom force of a list of factors. -/
def compositeF (fs : List Factor) (q : State) : State :=
  fs.foldr (fun f acc => addForce (f.F q) acc) []

/-- Composite quadratic curvature form of a list of factors. -/
def compositeQ (fs : List Factor) (q v : State) : Rat :=
  ssum (fs.map (fun f => f.Q q v))

@[simp] theorem compositeU_nil (q : State) : compositeU [] q = 0 := rfl
@[simp] theorem compositeU_cons (f : Factor) (fs : List Factor) (q : State) :
    compositeU (f :: fs) q = f.U q + compositeU fs q := rfl

@[simp] theorem compositeF_nil (q : State) : compositeF [] q = [] := rfl
@[simp] theorem compositeF_cons (f : Factor) (fs : List Factor) (q : State) :
    compositeF (f :: fs) q = addForce (f.F q) (compositeF fs q) := rfl

@[simp] theorem compositeQ_nil (q v : State) : compositeQ [] q v = 0 := rfl
@[simp] theorem compositeQ_cons (f : Factor) (fs : List Factor) (q v : State) :
    compositeQ (f :: fs) q v = f.Q q v + compositeQ fs q v := rfl

/-- **Composite perturbation/gradient law.**  For any list of factors,
displacing `q` by `t * v` satisfies the exact second-order identity with
linear coefficient `-dotState (compositeF fs q) v` and quadratic coefficient
`compositeQ fs q v`. -/
theorem composite_pert (fs : List Factor) (q v : State) (t : Rat) :
    compositeU fs (addState q (smulState t v)) =
      compositeU fs q - t * dotState (compositeF fs q) v + t * t * compositeQ fs q v := by
  induction fs with
  | nil =>
    simp only [compositeU_nil, compositeF_nil, compositeQ_nil, dotState_nil_left]
    grind
  | cons f fs ih =>
    simp only [compositeU_cons, compositeF_cons, compositeQ_cons]
    rw [f.pert q v t, ih, dotState_addForce]
    grind

/-- **Composite momentum conservation.**  The total internal force of any
list of momentum-conserving factors vanishes identically. -/
theorem composite_total_force_zero (fs : List Factor) (q : State) :
    vsum (compositeF fs q) = V3.zero := by
  induction fs with
  | nil =>
    simp only [compositeF_nil, vsum_nil]
  | cons f fs ih =>
    simp only [compositeF_cons, vsum_addForce, f.mom q, ih, V3.zero_add]

/-- Composition of a list of factors is itself a `Factor`. -/
def compositeFactor (fs : List Factor) : Factor where
  U := compositeU fs
  F := compositeF fs
  Q := compositeQ fs
  pert := composite_pert fs
  mom := composite_total_force_zero fs

/-! ### Multi-mode Verlet shadow invariant -/

/-- Advance one independent 1-D harmonic mode `(w2, q, p)` by step `h`. -/
def stepMode (h : Rat) (m : Rat × Rat × Rat) : Rat × Rat × Rat :=
  let (w2, q, p) := m
  let (q', p') := verletStep h w2 q p
  (w2, q', p')

/-- Shadow Hamiltonian of a single mode `(w2, q, p)` at step size `h`. -/
def modeShadowH (h : Rat) (m : Rat × Rat × Rat) : Rat :=
  let (w2, q, p) := m
  shadowH (w2 * (1 - h * h * w2 / 4)) q p

/-- Total shadow Hamiltonian summed over independent modes. -/
def totalShadowH (h : Rat) (ms : List (Rat × Rat × Rat)) : Rat :=
  ssum (ms.map (modeShadowH h))

/-- **Multi-mode shadow conservation.**  Simultaneously stepping a list of
independent 1-D harmonic modes `(w2, q, p)` with velocity Verlet leaves the
sum of their shadow Hamiltonians exactly unchanged. -/
theorem multi_mode_shadow_invariant (h : Rat) (ms : List (Rat × Rat × Rat)) :
    totalShadowH h (ms.map (stepMode h)) = totalShadowH h ms := by
  induction ms with
  | nil => rfl
  | cons m rest ih =>
    rcases m with ⟨w2, q, p⟩
    simp only [totalShadowH, List.map_cons, ssum_cons] at ih ⊢
    rw [ih]
    simp only [stepMode, modeShadowH]
    rw [shadow_invariant h w2 q p]

end Foundation
