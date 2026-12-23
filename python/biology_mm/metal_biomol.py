"""Apple Metal + Accelerate GPU biomolecular force-field & MD engine.

Wraps the 12 native C ABI functions ``xbt_gpu_biomol_*`` exported by
``libtrium_gpu_bridge.dylib`` (compiled from ``native/src/trium_gpu_biomol_metal.mm``):
  - Bonded interactions (harmonic bonds, harmonic angles, periodic torsions/impropers,
    1-4 scaled LJ + Coulomb pairs)
  - Analytical Miyamoto-Kollman SETTLE (positions & velocities) for rigid 3-site water
  - Matrix-free Hess 1997 LINCS (positions & velocities) for general bond constraints
  - Particle-Mesh Ewald (PME) electrostatics (Metal B-spline spread/gather + Accelerate
    vDSP 3D FFT + linked-cell CSR direct-space erfc/LJ + exclusions)
  - Beutler soft-core LJ + quadratic two-PME alchemical decoupling (``eval_alchemical``)
  - Unified-memory Verlet kick-drift integrator helper (``step_verlet``)
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .native import _discover_library

__all__ = ["MetalBiomolEngine", "discover_gpu_bridge_library"]

_COULOMB_KJ_NM_MOL_E2: float = 138.93545764438198


def discover_gpu_bridge_library(lib_path: Optional[Union[str, Path]] = None) -> Path:
    """Locate ``libtrium_gpu_bridge.dylib`` via explicit path, native discovery, or repo fallback."""
    if lib_path is not None:
        p = Path(lib_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"libtrium_gpu_bridge library not found at {p}")

    found = _discover_library("libtrium_gpu_bridge")
    if found is not None and found.is_file():
        return found

    repo_root = Path(__file__).resolve().parents[2]
    for candidate in (
        repo_root / "julia" / "lib" / "libtrium_gpu_bridge.dylib",
        repo_root / "native" / "build" / "libtrium_gpu_bridge.dylib",
    ):
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Could not locate libtrium_gpu_bridge.dylib in BIOLOGY_MM_LIB_DIR, julia/lib, or native/build"
    )


def _bind_biomol_symbols(lib: ctypes.CDLL) -> None:
    """Bind ctypes argtypes/restypes for all 12 ``xbt_gpu_biomol_*`` C ABI symbols."""
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    # 1. Bonded plan
    lib.xbt_gpu_biomol_bonded_create.argtypes = [
        ctypes.c_size_t,  # n_atoms
        ctypes.c_size_t, c_i32_p, c_f64_p, c_f64_p,  # bonds
        ctypes.c_size_t, c_i32_p, c_f64_p, c_f64_p,  # angles
        ctypes.c_size_t, c_i32_p, c_f64_p, c_i32_p, c_f64_p,  # torsions
        ctypes.c_size_t, c_i32_p, c_f64_p, c_f64_p, c_f64_p,  # pairs14
    ]
    lib.xbt_gpu_biomol_bonded_create.restype = ctypes.c_void_p

    lib.xbt_gpu_biomol_bonded_eval.argtypes = [
        ctypes.c_void_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.xbt_gpu_biomol_bonded_eval.restype = ctypes.c_double

    lib.xbt_gpu_biomol_bonded_destroy.argtypes = [ctypes.c_void_p]
    lib.xbt_gpu_biomol_bonded_destroy.restype = None

    # 2. SETTLE & LINCS constraints
    lib.xbt_gpu_biomol_settle_positions.argtypes = [
        ctypes.c_size_t,
        c_i32_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_f64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.xbt_gpu_biomol_settle_positions.restype = ctypes.c_int32

    lib.xbt_gpu_biomol_settle_velocities.argtypes = [
        ctypes.c_size_t,
        c_i32_p,
        ctypes.c_double,
        ctypes.c_double,
        c_f64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.xbt_gpu_biomol_settle_velocities.restype = ctypes.c_int32

    lib.xbt_gpu_biomol_lincs_positions.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i32_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.xbt_gpu_biomol_lincs_positions.restype = ctypes.c_int32

    lib.xbt_gpu_biomol_lincs_velocities.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        c_i32_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        ctypes.c_int32,
    ]
    lib.xbt_gpu_biomol_lincs_velocities.restype = ctypes.c_int32

    # 3. PME electrostatics & LJ
    lib.xbt_gpu_biomol_pme_create.argtypes = [
        ctypes.c_size_t,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_size_t,
        c_u64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.xbt_gpu_biomol_pme_create.restype = ctypes.c_void_p

    lib.xbt_gpu_biomol_pme_eval.argtypes = [
        ctypes.c_void_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
    ]
    lib.xbt_gpu_biomol_pme_eval.restype = ctypes.c_double

    lib.xbt_gpu_biomol_pme_destroy.argtypes = [ctypes.c_void_p]
    lib.xbt_gpu_biomol_pme_destroy.restype = None

    # 4. Alchemical Beutler soft-core LJ + quadratic two-PME
    lib.xbt_gpu_biomol_alchemical_eval.argtypes = [
        ctypes.c_void_p,
        c_f64_p,
        c_f64_p,
        c_i32_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_f64_p,
        c_f64_p,
    ]
    lib.xbt_gpu_biomol_alchemical_eval.restype = ctypes.c_double

    # 5. Verlet kick-drift helper
    lib.xbt_gpu_biomol_verlet_kick_drift.argtypes = [
        ctypes.c_size_t,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        c_f64_p,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.xbt_gpu_biomol_verlet_kick_drift.restype = ctypes.c_int32

    # 6. Resident GPU batched MD runner
    lib.xbt_gpu_biomol_md_batch_run.argtypes = [
        ctypes.c_void_p,   # pme_plan_ptr
        ctypes.c_void_p,   # bonded_plan_ptr_opt
        ctypes.c_size_t,   # n_atoms
        c_f64_p,           # io_pos_xyz
        c_f64_p,           # io_vel_xyz
        c_f64_p,           # inv_mass
        c_f64_p,           # box_col9
        ctypes.c_double,   # dt_ps
        ctypes.c_size_t,   # n_steps
        ctypes.c_size_t, c_i32_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,  # settle
        ctypes.c_size_t, c_i32_p, c_f64_p, ctypes.c_int32, ctypes.c_int32,  # lincs
        c_f64_p,           # out_last_energy
        c_f64_p,           # out_last_forces_xyz
    ]
    lib.xbt_gpu_biomol_md_batch_run.restype = ctypes.c_int32


def _ptr_f64(arr: Optional[np.ndarray]):
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: Optional[np.ndarray]):
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_int32)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _ptr_u64(arr: Optional[np.ndarray]):
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_uint64)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


def _to_box_col9(box_nm: Optional[Any]) -> Optional[np.ndarray]:
    """Convert box lengths ``(3,)`` or OpenMM row-vector ``(3, 3)`` matrix to ABI column-major 9-vector."""
    if box_nm is None:
        return None
    if hasattr(box_nm, "value_in_unit"):
        from openmm import unit

        box_nm = box_nm.value_in_unit(unit.nanometer)
    arr = np.asarray(box_nm, dtype=np.float64)
    if arr.shape == (3,):
        lx, ly, lz = float(arr[0]), float(arr[1]), float(arr[2])
        if not (math.isfinite(lx) and math.isfinite(ly) and math.isfinite(lz)) or lx <= 0.0 or ly <= 0.0 or lz <= 0.0:
            raise ValueError(f"Box lengths must be positive and finite, got {arr}")
        return np.array([lx, 0.0, 0.0, 0.0, ly, 0.0, 0.0, 0.0, lz], dtype=np.float64)
    if arr.shape == (3, 3):
        if not np.all(np.isfinite(arr)):
            raise ValueError("Box matrix contains non-finite values")
        if abs(float(np.linalg.det(arr))) < 1e-15:
            raise ValueError("Box matrix is singular")
        # OpenMM stores lattice vectors a, b, c as rows; C-contiguous ravel puts a in [0..2], b in [3..5], c in [6..8].
        return np.ascontiguousarray(arr, dtype=np.float64).reshape(9)
    if arr.shape == (9,):
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise ValueError(f"box_nm must be None, (3,), (3, 3), or (9,); got shape {arr.shape}")


def _to_xyz_f64(arr: Any, n_atoms: int, name: str) -> np.ndarray:
    if hasattr(arr, "value_in_unit"):
        from openmm import unit

        u = unit.nanometer / unit.picosecond if "vel" in name else unit.nanometer
        arr = arr.value_in_unit(u)
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if out.shape != (n_atoms, 3):
        raise ValueError(f"{name} must have shape ({n_atoms}, 3), got {out.shape}")
    return out


def _next_pow2_min4(n: int) -> int:
    v = max(4, int(n))
    return 1 << (v - 1).bit_length()


class MetalBiomolEngine:
    """High-speed Apple Metal + Accelerate GPU biomolecular force & MD engine."""

    def __init__(
        self,
        *,
        n_atoms: int,
        masses_da: np.ndarray,
        charges_e: np.ndarray,
        sigma_nm: np.ndarray,
        epsilon_kj: np.ndarray,
        bond_ij: Optional[np.ndarray] = None,
        bond_k: Optional[np.ndarray] = None,
        bond_r0: Optional[np.ndarray] = None,
        angle_ijk: Optional[np.ndarray] = None,
        angle_k: Optional[np.ndarray] = None,
        angle_theta0: Optional[np.ndarray] = None,
        torsion_ijkl: Optional[np.ndarray] = None,
        torsion_k: Optional[np.ndarray] = None,
        torsion_n: Optional[np.ndarray] = None,
        torsion_phase: Optional[np.ndarray] = None,
        pair14_ij: Optional[np.ndarray] = None,
        pair14_sigma: Optional[np.ndarray] = None,
        pair14_eps: Optional[np.ndarray] = None,
        pair14_qq: Optional[np.ndarray] = None,
        excl_keys: Optional[np.ndarray] = None,
        settle_triples: Optional[np.ndarray] = None,
        settle_d_oh: float = 0.09572,
        settle_d_hh: float = 0.15139,
        settle_m_o: float = 15.9994,
        settle_m_h: float = 1.008,
        lincs_ij: Optional[np.ndarray] = None,
        lincs_d0: Optional[np.ndarray] = None,
        rcut_nm: float = 0.9,
        alpha: Optional[float] = None,
        grid: Tuple[int, int, int] = (32, 32, 32),
        is_periodic: bool = True,
        default_box_nm: Optional[Any] = None,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.lib_path = discover_gpu_bridge_library(lib_path)
        self.lib = ctypes.CDLL(str(self.lib_path))
        _bind_biomol_symbols(self.lib)

        self.n_atoms = int(n_atoms)
        if self.n_atoms <= 0:
            raise ValueError(f"n_atoms must be positive, got {n_atoms}")

        self.masses_da = np.ascontiguousarray(masses_da, dtype=np.float64).reshape(self.n_atoms)
        self.inv_mass = np.ascontiguousarray(
            np.where(self.masses_da > 0.0, 1.0 / self.masses_da, 0.0),
            dtype=np.float64,
        )
        self.charges_e = np.ascontiguousarray(charges_e, dtype=np.float64).reshape(self.n_atoms)
        self.sigma_nm = np.ascontiguousarray(sigma_nm, dtype=np.float64).reshape(self.n_atoms)
        self.epsilon_kj = np.ascontiguousarray(epsilon_kj, dtype=np.float64).reshape(self.n_atoms)

        # Keep arrays alive on Python side for ctypes calls
        self._bond_ij = np.ascontiguousarray(
            np.empty((0, 2), dtype=np.int32) if bond_ij is None else bond_ij, dtype=np.int32
        ).reshape(-1, 2)
        self._bond_k = np.ascontiguousarray(
            np.empty(0, dtype=np.float64) if bond_k is None else bond_k, dtype=np.float64
        ).reshape(-1)
        self._bond_r0 = np.ascontiguousarray(
            np.empty(0, dtype=np.float64) if bond_r0 is None else bond_r0, dtype=np.float64
        ).reshape(-1)

        self._angle_ijk = np.ascontiguousarray(
            np.empty((0, 3), dtype=np.int32) if angle_ijk is None else angle_ijk, dtype=np.int32
        ).reshape(-1, 3)
        self._angle_k = np.ascontiguousarray(
            np.empty(0, dtype=np.float64) if angle_k is None else angle_k, dtype=np.float64
        ).reshape(-1)
        self._angle_theta0 = np.ascontiguousarray(
            np.empty(0, dtype=np.float64) if angle_theta0 is None else angle_theta0, dtype=np.float64
        ).reshape(-1)

        self._torsion_ijkl = np.ascontiguousarray(
            np.empty((0, 4), dtype=np.int32) if torsion_ijkl is None else torsion_ijkl, dtype=np.int32
        ).reshape(-1, 4)
        self._torsion_k = np.ascontiguousarray(
            np.empty(0, dtype=np.float64) if torsion_k is None else torsion_k, dtype=np.float64
        ).reshape(-1)
        self._torsion_n = np.ascontiguousarray(
            np.empty(0, dtype=np.int32) if torsion_n is None else torsion_n, dtype=np.int32
        ).reshape(-1)
        self._torsion_phase = np.ascontiguousarray(
            np.empty(0, dtype=np.float64) if torsion_phase is None else torsion_phase, dtype=np.float64
        ).reshape(-1)

        self._pair14_ij = np.ascontiguousarray(
            np.empty((0, 2), dtype=np.int32) if pair14_ij is None else pair14_ij, dtype=np.int32
        ).reshape(-1, 2)
        self._pair14_sigma = np.ascontiguousarray(
            np.empty(0, dtype=np.float64) if pair14_sigma is None else pair14_sigma, dtype=np.float64
        ).reshape(-1)
        self._pair14_eps = np.ascontiguousarray(
            np.empty(0, dtype=np.float64) if pair14_eps is None else pair14_eps, dtype=np.float64
        ).reshape(-1)
        self._pair14_qq = np.ascontiguousarray(
            np.empty(0, dtype=np.float64) if pair14_qq is None else pair14_qq, dtype=np.float64
        ).reshape(-1)

        self._excl_keys = np.ascontiguousarray(
            np.empty(0, dtype=np.uint64) if excl_keys is None else excl_keys, dtype=np.uint64
        ).reshape(-1)

        self._settle_triples = np.ascontiguousarray(
            np.empty((0, 3), dtype=np.int32) if settle_triples is None else settle_triples, dtype=np.int32
        ).reshape(-1, 3)
        self.settle_d_oh = float(settle_d_oh)
        self.settle_d_hh = float(settle_d_hh)
        self.settle_m_o = float(settle_m_o)
        self.settle_m_h = float(settle_m_h)

        self._lincs_ij = np.ascontiguousarray(
            np.empty((0, 2), dtype=np.int32) if lincs_ij is None else lincs_ij, dtype=np.int32
        ).reshape(-1, 2)
        self._lincs_d0 = np.ascontiguousarray(
            np.empty(0, dtype=np.float64) if lincs_d0 is None else lincs_d0, dtype=np.float64
        ).reshape(-1)

        self.rcut_nm = float(rcut_nm)
        self.alpha = float(alpha) if alpha is not None else (2.62826088487846 / max(self.rcut_nm, 1e-6))
        self.grid = (
            _next_pow2_min4(grid[0]),
            _next_pow2_min4(grid[1]),
            _next_pow2_min4(grid[2]),
        )
        self.is_periodic = bool(is_periodic)
        self.default_box_nm = None if default_box_nm is None else np.asarray(default_box_nm, dtype=np.float64)

        self.n_bonds = int(self._bond_ij.shape[0])
        self.n_angles = int(self._angle_ijk.shape[0])
        self.n_torsions = int(self._torsion_ijkl.shape[0])
        self.n_pairs14 = int(self._pair14_ij.shape[0])
        self.n_waters = int(self._settle_triples.shape[0])
        self.n_lincs = int(self._lincs_ij.shape[0])
        self.has_bonded = (self.n_bonds + self.n_angles + self.n_torsions + self.n_pairs14) > 0
        self.has_nonbonded = bool(
            np.any(self.charges_e != 0.0) or np.any(self.epsilon_kj > 0.0)
        )

        self._bonded_plan: Optional[int] = None
        self._pme_plan: Optional[int] = None

        if self.has_bonded:
            ptr = self.lib.xbt_gpu_biomol_bonded_create(
                ctypes.c_size_t(self.n_atoms),
                ctypes.c_size_t(self.n_bonds),
                _ptr_i32(self._bond_ij),
                _ptr_f64(self._bond_k),
                _ptr_f64(self._bond_r0),
                ctypes.c_size_t(self.n_angles),
                _ptr_i32(self._angle_ijk),
                _ptr_f64(self._angle_k),
                _ptr_f64(self._angle_theta0),
                ctypes.c_size_t(self.n_torsions),
                _ptr_i32(self._torsion_ijkl),
                _ptr_f64(self._torsion_k),
                _ptr_i32(self._torsion_n),
                _ptr_f64(self._torsion_phase),
                ctypes.c_size_t(self.n_pairs14),
                _ptr_i32(self._pair14_ij),
                _ptr_f64(self._pair14_sigma),
                _ptr_f64(self._pair14_eps),
                _ptr_f64(self._pair14_qq),
            )
            if not ptr:
                raise RuntimeError("xbt_gpu_biomol_bonded_create failed to initialize Metal plan")
            self._bonded_plan = int(ptr)

        if self.has_nonbonded or self.is_periodic:
            ptr = self.lib.xbt_gpu_biomol_pme_create(
                ctypes.c_size_t(self.n_atoms),
                _ptr_f64(self.charges_e),
                _ptr_f64(self.sigma_nm),
                _ptr_f64(self.epsilon_kj),
                ctypes.c_double(self.rcut_nm),
                ctypes.c_double(self.alpha),
                ctypes.c_int32(self.grid[0]),
                ctypes.c_int32(self.grid[1]),
                ctypes.c_int32(self.grid[2]),
                ctypes.c_size_t(self._excl_keys.size),
                _ptr_u64(self._excl_keys),
                ctypes.POINTER(ctypes.c_double)(),  # w_lj_opt = NULL -> 0 (1-4 LJ evaluated in bonded)
                ctypes.POINTER(ctypes.c_double)(),  # w_coul_opt = NULL -> 0 (1-4 Coul evaluated in bonded)
            )
            if not ptr:
                self.close()
                raise RuntimeError("xbt_gpu_biomol_pme_create failed to initialize Metal PME plan")
            self._pme_plan = int(ptr)

        # Reusable output buffers
        self._out_f_bonded = np.zeros((self.n_atoms, 3), dtype=np.float64)
        self._out_f_pme = np.zeros((self.n_atoms, 3), dtype=np.float64)
        self._out_e4 = np.zeros(4, dtype=np.float64)
        self._out_t5 = np.zeros(5, dtype=np.float64)

        # Precompute exclusion pair set for small nonperiodic NoCutoff evaluation
        self._excl_pair_set: Optional[set[Tuple[int, int]]] = None

    @classmethod
    def from_openmm_system(
        cls,
        system: Any,
        topology: Any,
        *,
        rcut_nm: Optional[float] = None,
        alpha: Optional[float] = None,
        grid: Optional[Tuple[int, int, int]] = None,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "MetalBiomolEngine":
        """Build a ``MetalBiomolEngine`` directly from an OpenMM ``System`` and ``Topology``."""
        import openmm as mm
        from openmm import unit

        n_atoms = int(system.getNumParticles())
        masses = np.array(
            [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n_atoms)],
            dtype=np.float64,
        )

        # 1. Extract constraints and partition water SETTLE triangles vs LINCS bonds
        raw_constraints: List[Tuple[int, int, float]] = []
        cons_lookup: Dict[Tuple[int, int], float] = {}
        for c_idx in range(system.getNumConstraints()):
            p1, p2, dist = system.getConstraintParameters(c_idx)
            d0 = float(dist.value_in_unit(unit.nanometer))
            a, b = (int(p1), int(p2)) if int(p1) < int(p2) else (int(p2), int(p1))
            raw_constraints.append((a, b, d0))
            cons_lookup[(a, b)] = d0

        settle_triples: List[Tuple[int, int, int]] = []
        settle_cons_pairs: set[Tuple[int, int]] = set()
        settle_d_oh: Optional[float] = None
        settle_d_hh: Optional[float] = None
        settle_m_o: Optional[float] = None
        settle_m_h: Optional[float] = None

        water_names = {"HOH", "WAT", "TIP3", "TP3", "SOL", "SPC", "SPCE"}
        for res in topology.residues():
            atoms = list(res.atoms())
            if len(atoms) != 3:
                continue
            is_water_res = res.name.strip().upper() in water_names
            if not is_water_res:
                elems = [a.element.atomic_number if a.element is not None else 0 for a in atoms]
                if sorted(elems) != [1, 1, 8]:
                    continue
            o_atoms = [a for a in atoms if (a.element is not None and a.element.atomic_number == 8) or masses[a.index] > 12.0]
            h_atoms = [a for a in atoms if a not in o_atoms]
            if len(o_atoms) != 1 or len(h_atoms) != 2:
                continue
            io, ih1, ih2 = int(o_atoms[0].index), int(h_atoms[0].index), int(h_atoms[1].index)
            k_oh1 = (min(io, ih1), max(io, ih1))
            k_oh2 = (min(io, ih2), max(io, ih2))
            k_hh = (min(ih1, ih2), max(ih1, ih2))
            if k_oh1 in cons_lookup and k_oh2 in cons_lookup and k_hh in cons_lookup:
                d1 = cons_lookup[k_oh1]
                d2 = cons_lookup[k_oh2]
                dhh = cons_lookup[k_hh]
                if abs(d1 - d2) < 1e-6:
                    if settle_d_oh is None:
                        settle_d_oh = d1
                        settle_d_hh = dhh
                        settle_m_o = float(masses[io])
                        settle_m_h = float(masses[ih1])
                    if (
                        abs(d1 - settle_d_oh) < 1e-5
                        and abs(dhh - settle_d_hh) < 1e-5
                        and abs(masses[io] - settle_m_o) < 1e-4
                        and abs(masses[ih1] - settle_m_h) < 1e-4
                        and abs(masses[ih2] - settle_m_h) < 1e-4
                    ):
                        settle_triples.append((io, ih1, ih2))
                        settle_cons_pairs.update((k_oh1, k_oh2, k_hh))

        lincs_ij: List[Tuple[int, int]] = []
        lincs_d0: List[float] = []
        for a, b, d0 in raw_constraints:
            if (a, b) not in settle_cons_pairs:
                lincs_ij.append((a, b))
                lincs_d0.append(d0)

        # 2. Extract bonded forces (HarmonicBondForce, HarmonicAngleForce, PeriodicTorsionForce)
        bond_ij: List[Tuple[int, int]] = []
        bond_k: List[float] = []
        bond_r0: List[float] = []
        angle_ijk: List[Tuple[int, int, int]] = []
        angle_k: List[float] = []
        angle_theta0: List[float] = []
        torsion_ijkl: List[Tuple[int, int, int, int]] = []
        torsion_k: List[float] = []
        torsion_n: List[int] = []
        torsion_phase: List[float] = []

        nb_force: Optional[mm.NonbondedForce] = None
        for force in system.getForces():
            if isinstance(force, mm.HarmonicBondForce):
                for idx in range(force.getNumBonds()):
                    p1, p2, length, k = force.getBondParameters(idx)
                    k_val = float(k.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2))
                    if k_val != 0.0:
                        bond_ij.append((int(p1), int(p2)))
                        bond_k.append(k_val)
                        bond_r0.append(float(length.value_in_unit(unit.nanometer)))
            elif isinstance(force, mm.HarmonicAngleForce):
                for idx in range(force.getNumAngles()):
                    p1, p2, p3, ang, k = force.getAngleParameters(idx)
                    k_val = float(k.value_in_unit(unit.kilojoule_per_mole / unit.radian**2))
                    if k_val != 0.0:
                        angle_ijk.append((int(p1), int(p2), int(p3)))
                        angle_k.append(k_val)
                        angle_theta0.append(float(ang.value_in_unit(unit.radian)))
            elif isinstance(force, mm.PeriodicTorsionForce):
                for idx in range(force.getNumTorsions()):
                    p1, p2, p3, p4, per, phase, k = force.getTorsionParameters(idx)
                    k_val = float(k.value_in_unit(unit.kilojoule_per_mole))
                    if k_val != 0.0:
                        torsion_ijkl.append((int(p1), int(p2), int(p3), int(p4)))
                        torsion_k.append(k_val)
                        torsion_n.append(int(per))
                        torsion_phase.append(float(phase.value_in_unit(unit.radian)))
            elif isinstance(force, mm.NonbondedForce):
                nb_force = force

        # 3. Extract NonbondedForce parameters, exclusions, 1-4 pairs, and PME settings
        charges = np.zeros(n_atoms, dtype=np.float64)
        sigma = np.zeros(n_atoms, dtype=np.float64)
        epsilon = np.zeros(n_atoms, dtype=np.float64)
        pair14_ij: List[Tuple[int, int]] = []
        pair14_sigma: List[float] = []
        pair14_eps: List[float] = []
        pair14_qq: List[float] = []
        excl_entries: List[int] = []

        is_periodic = bool(system.usesPeriodicBoundaryConditions())
        eff_rcut = 0.9 if rcut_nm is None else float(rcut_nm)
        eff_alpha = alpha
        eff_grid = grid

        box_vecs = system.getDefaultPeriodicBoxVectors()
        box_arr = np.asarray([v.value_in_unit(unit.nanometer) for v in box_vecs], dtype=np.float64)
        default_box_nm = box_arr if is_periodic else None

        if nb_force is not None:
            nb_method = nb_force.getNonbondedMethod()
            is_periodic = nb_method in (
                mm.NonbondedForce.PME,
                mm.NonbondedForce.Ewald,
                mm.NonbondedForce.CutoffPeriodic,
            )
            if not is_periodic:
                default_box_nm = None
            if rcut_nm is None:
                eff_rcut = float(nb_force.getCutoffDistance().value_in_unit(unit.nanometer))

            for i in range(n_atoms):
                q, sig, eps = nb_force.getParticleParameters(i)
                charges[i] = float(q.value_in_unit(unit.elementary_charge))
                sigma[i] = float(sig.value_in_unit(unit.nanometer))
                epsilon[i] = float(eps.value_in_unit(unit.kilojoule_per_mole))

            seen_excl: set[int] = set()
            for ex_idx in range(nb_force.getNumExceptions()):
                p1, p2, qp, sig_ex, eps_ex = nb_force.getExceptionParameters(ex_idx)
                i0, j0 = int(p1), int(p2)
                if i0 == j0:
                    continue
                lo1 = min(i0, j0) + 1
                hi1 = max(i0, j0) + 1
                key = (lo1 << 32) | hi1
                if key not in seen_excl:
                    seen_excl.add(key)
                    excl_entries.append(key)
                qq_val = float(qp.value_in_unit(unit.elementary_charge**2))
                sig_val = float(sig_ex.value_in_unit(unit.nanometer))
                eps_val = float(eps_ex.value_in_unit(unit.kilojoule_per_mole))
                if abs(qq_val) > 0.0 or eps_val > 0.0:
                    pair14_ij.append((i0, j0))
                    pair14_sigma.append(sig_val)
                    pair14_eps.append(eps_val)
                    pair14_qq.append(qq_val)

            excl_entries.sort()

            tol = float(nb_force.getEwaldErrorTolerance())
            tol = max(1e-7, min(0.1, tol))
            omm_alpha_q, omm_nx, omm_ny, omm_nz = nb_force.getPMEParameters()
            omm_alpha = (
                float(omm_alpha_q.value_in_unit(unit.nanometer ** -1))
                if hasattr(omm_alpha_q, "value_in_unit")
                else float(omm_alpha_q)
            )
            if eff_alpha is None:
                if omm_alpha > 0.0:
                    eff_alpha = omm_alpha
                else:
                    eff_alpha = math.sqrt(-math.log(2.0 * tol)) / max(eff_rcut, 1e-6)
            if eff_grid is None:
                if omm_nx > 0 and omm_ny > 0 and omm_nz > 0:
                    eff_grid = (_next_pow2_min4(omm_nx), _next_pow2_min4(omm_ny), _next_pow2_min4(omm_nz))
                elif is_periodic:
                    lengths = np.linalg.norm(box_arr, axis=1)
                    nx = _next_pow2_min4(max(16, int(math.ceil(2.0 * eff_alpha * lengths[0] / (3.0 * (tol ** 0.2))))))
                    ny = _next_pow2_min4(max(16, int(math.ceil(2.0 * eff_alpha * lengths[1] / (3.0 * (tol ** 0.2))))))
                    nz = _next_pow2_min4(max(16, int(math.ceil(2.0 * eff_alpha * lengths[2] / (3.0 * (tol ** 0.2))))))
                    eff_grid = (nx, ny, nz)
                else:
                    eff_grid = (32, 32, 32)
        else:
            if eff_alpha is None:
                eff_alpha = 2.62826088487846 / max(eff_rcut, 1e-6)
            if eff_grid is None:
                eff_grid = (32, 32, 32)

        return cls(
            n_atoms=n_atoms,
            masses_da=masses,
            charges_e=charges,
            sigma_nm=sigma,
            epsilon_kj=epsilon,
            bond_ij=np.array(bond_ij, dtype=np.int32) if bond_ij else None,
            bond_k=np.array(bond_k, dtype=np.float64) if bond_k else None,
            bond_r0=np.array(bond_r0, dtype=np.float64) if bond_r0 else None,
            angle_ijk=np.array(angle_ijk, dtype=np.int32) if angle_ijk else None,
            angle_k=np.array(angle_k, dtype=np.float64) if angle_k else None,
            angle_theta0=np.array(angle_theta0, dtype=np.float64) if angle_theta0 else None,
            torsion_ijkl=np.array(torsion_ijkl, dtype=np.int32) if torsion_ijkl else None,
            torsion_k=np.array(torsion_k, dtype=np.float64) if torsion_k else None,
            torsion_n=np.array(torsion_n, dtype=np.int32) if torsion_n else None,
            torsion_phase=np.array(torsion_phase, dtype=np.float64) if torsion_phase else None,
            pair14_ij=np.array(pair14_ij, dtype=np.int32) if pair14_ij else None,
            pair14_sigma=np.array(pair14_sigma, dtype=np.float64) if pair14_sigma else None,
            pair14_eps=np.array(pair14_eps, dtype=np.float64) if pair14_eps else None,
            pair14_qq=np.array(pair14_qq, dtype=np.float64) if pair14_qq else None,
            excl_keys=np.array(excl_entries, dtype=np.uint64) if excl_entries else None,
            settle_triples=np.array(settle_triples, dtype=np.int32) if settle_triples else None,
            settle_d_oh=settle_d_oh if settle_d_oh is not None else 0.09572,
            settle_d_hh=settle_d_hh if settle_d_hh is not None else 0.15139,
            settle_m_o=settle_m_o if settle_m_o is not None else 15.9994,
            settle_m_h=settle_m_h if settle_m_h is not None else 1.008,
            lincs_ij=np.array(lincs_ij, dtype=np.int32) if lincs_ij else None,
            lincs_d0=np.array(lincs_d0, dtype=np.float64) if lincs_d0 else None,
            rcut_nm=eff_rcut,
            alpha=eff_alpha,
            grid=eff_grid,
            is_periodic=is_periodic,
            default_box_nm=default_box_nm,
            lib_path=lib_path,
        )

    def _resolve_box_col9(self, box_nm: Optional[Any], *, required: bool = False) -> Optional[np.ndarray]:
        use_box = self.default_box_nm if box_nm is None else box_nm
        if use_box is None:
            if required:
                raise ValueError("box_nm is required for periodic PME / alchemical evaluation")
            return None
        return _to_box_col9(use_box)

    def eval_bonded(
        self,
        positions_nm: np.ndarray,
        box_nm: Optional[Any] = None,
    ) -> Tuple[float, np.ndarray, Dict[str, float]]:
        """Evaluate bonded (bonds, angles, torsions, 1-4 pairs) energy and forces on Metal GPU."""
        pos = _to_xyz_f64(positions_nm, self.n_atoms, "positions_nm")
        if not self.has_bonded or self._bonded_plan is None:
            return (
                0.0,
                np.zeros((self.n_atoms, 3), dtype=np.float64),
                {"bonds": 0.0, "angles": 0.0, "torsions": 0.0, "pairs14": 0.0, "bonded_total": 0.0},
            )
        box_col9 = _to_box_col9(box_nm) if box_nm is not None else None
        e_tot = float(
            self.lib.xbt_gpu_biomol_bonded_eval(
                ctypes.c_void_p(self._bonded_plan),
                _ptr_f64(pos),
                _ptr_f64(box_col9),
                _ptr_f64(self._out_f_bonded),
                _ptr_f64(self._out_e4),
            )
        )
        terms = {
            "bonds": float(self._out_e4[0]),
            "angles": float(self._out_e4[1]),
            "torsions": float(self._out_e4[2]),
            "pairs14": float(self._out_e4[3]),
            "bonded_total": e_tot,
        }
        return e_tot, self._out_f_bonded.copy(), terms

    def eval_pme(
        self,
        positions_nm: np.ndarray,
        box_nm: Optional[Any] = None,
    ) -> Tuple[float, np.ndarray, Dict[str, float]]:
        """Evaluate PME electrostatics + direct LJ + exclusions on Metal GPU + Accelerate FFT."""
        pos = _to_xyz_f64(positions_nm, self.n_atoms, "positions_nm")
        if not self.has_nonbonded or self._pme_plan is None:
            return (
                0.0,
                np.zeros((self.n_atoms, 3), dtype=np.float64),
                {"lj": 0.0, "direct_coul": 0.0, "recip_coul": 0.0, "self_bg_coul": 0.0, "excl_coul": 0.0, "pme_total": 0.0},
            )
        box_col9 = self._resolve_box_col9(box_nm, required=True)
        e_tot = float(
            self.lib.xbt_gpu_biomol_pme_eval(
                ctypes.c_void_p(self._pme_plan),
                _ptr_f64(pos),
                _ptr_f64(box_col9),
                _ptr_f64(self._out_f_pme),
                _ptr_f64(self._out_t5),
            )
        )
        terms = {
            "lj": float(self._out_t5[0]),
            "direct_coul": float(self._out_t5[1]),
            "recip_coul": float(self._out_t5[2]),
            "self_bg_coul": float(self._out_t5[3]),
            "excl_coul": float(self._out_t5[4]),
            "pme_total": e_tot,
        }
        return e_tot, self._out_f_pme.copy(), terms

    def _eval_nonperiodic_nocutoff(self, pos: np.ndarray) -> Tuple[float, np.ndarray, Dict[str, float]]:
        """Exact >=1-5 NoCutoff LJ + Coulomb evaluation when box_nm is None on nonperiodic systems."""
        if not self.has_nonbonded or self.n_atoms < 2:
            return 0.0, np.zeros((self.n_atoms, 3), dtype=np.float64), {"lj": 0.0, "direct_coul": 0.0, "pme_total": 0.0}

        if self._excl_pair_set is None:
            excl_set: set[Tuple[int, int]] = set()
            for key in self._excl_keys:
                k_int = int(key)
                lo = (k_int >> 32) - 1
                hi = (k_int & 0xFFFFFFFF) - 1
                excl_set.add((min(lo, hi), max(lo, hi)))
            self._excl_pair_set = excl_set

        ii, jj = np.triu_indices(self.n_atoms, k=1)
        if self._excl_pair_set:
            keep = np.array([(int(a), int(b)) not in self._excl_pair_set for a, b in zip(ii, jj)], dtype=bool)
            ii = ii[keep]
            jj = jj[keep]
        if ii.size == 0:
            return 0.0, np.zeros((self.n_atoms, 3), dtype=np.float64), {"lj": 0.0, "direct_coul": 0.0, "pme_total": 0.0}

        dr = pos[ii] - pos[jj]
        r2 = np.sum(dr * dr, axis=1)
        inv_r2 = 1.0 / np.maximum(r2, 1e-24)
        inv_r = np.sqrt(inv_r2)

        sig_ij = 0.5 * (self.sigma_nm[ii] + self.sigma_nm[jj])
        eps_ij = np.sqrt(self.epsilon_kj[ii] * self.epsilon_kj[jj])
        sr2 = (sig_ij * sig_ij) * inv_r2
        sr6 = sr2 * sr2 * sr2
        u_lj_pair = 4.0 * eps_ij * sr6 * (sr6 - 1.0)
        u_c_pair = _COULOMB_KJ_NM_MOL_E2 * self.charges_e[ii] * self.charges_e[jj] * inv_r
        cff = (24.0 * eps_ij * sr6 * (2.0 * sr6 - 1.0) + u_c_pair) * inv_r2
        fij = cff[:, None] * dr

        forces = np.zeros((self.n_atoms, 3), dtype=np.float64)
        np.add.at(forces, ii, fij)
        np.add.at(forces, jj, -fij)
        u_lj = float(np.sum(u_lj_pair))
        u_c = float(np.sum(u_c_pair))
        return u_lj + u_c, forces, {"lj": u_lj, "direct_coul": u_c, "pme_total": u_lj + u_c}

    def eval_forces(
        self,
        positions_nm: np.ndarray,
        box_nm: Optional[Any] = None,
    ) -> Tuple[float, np.ndarray, Dict[str, float]]:
        """Evaluate total potential energy (kJ/mol) and forces (kJ/(mol*nm))."""
        pos = _to_xyz_f64(positions_nm, self.n_atoms, "positions_nm")
        use_box = self.default_box_nm if box_nm is None else box_nm
        box_col9 = _to_box_col9(use_box) if use_box is not None else None

        total_e = 0.0
        total_f = np.zeros((self.n_atoms, 3), dtype=np.float64)
        terms: Dict[str, float] = {
            "bonds": 0.0,
            "angles": 0.0,
            "torsions": 0.0,
            "pairs14": 0.0,
            "bonded_total": 0.0,
            "lj": 0.0,
            "direct_coul": 0.0,
            "recip_coul": 0.0,
            "self_bg_coul": 0.0,
            "excl_coul": 0.0,
            "pme_total": 0.0,
        }

        if self.has_bonded and self._bonded_plan is not None:
            eb = float(
                self.lib.xbt_gpu_biomol_bonded_eval(
                    ctypes.c_void_p(self._bonded_plan),
                    _ptr_f64(pos),
                    _ptr_f64(box_col9),
                    _ptr_f64(self._out_f_bonded),
                    _ptr_f64(self._out_e4),
                )
            )
            total_e += eb
            total_f += self._out_f_bonded
            terms["bonds"] = float(self._out_e4[0])
            terms["angles"] = float(self._out_e4[1])
            terms["torsions"] = float(self._out_e4[2])
            terms["pairs14"] = float(self._out_e4[3])
            terms["bonded_total"] = eb

        if self.has_nonbonded:
            if box_col9 is not None and self._pme_plan is not None:
                ep = float(
                    self.lib.xbt_gpu_biomol_pme_eval(
                        ctypes.c_void_p(self._pme_plan),
                        _ptr_f64(pos),
                        _ptr_f64(box_col9),
                        _ptr_f64(self._out_f_pme),
                        _ptr_f64(self._out_t5),
                    )
                )
                total_e += ep
                total_f += self._out_f_pme
                terms["lj"] = float(self._out_t5[0])
                terms["direct_coul"] = float(self._out_t5[1])
                terms["recip_coul"] = float(self._out_t5[2])
                terms["self_bg_coul"] = float(self._out_t5[3])
                terms["excl_coul"] = float(self._out_t5[4])
                terms["pme_total"] = ep
            elif not self.is_periodic:
                en, fn, tn = self._eval_nonperiodic_nocutoff(pos)
                total_e += en
                total_f += fn
                terms.update(tn)
            else:
                raise ValueError("box_nm is required for periodic PME force evaluation")

        terms["total"] = total_e
        return total_e, total_f, terms

    def eval_alchemical(
        self,
        positions_nm: np.ndarray,
        box_nm: Optional[Any],
        lig_mask: Union[np.ndarray, Sequence[int], Sequence[bool]],
        lam_lj: float,
        lam_elec: float,
        alpha_sc: float = 0.5,
        *,
        include_bonded: bool = True,
    ) -> Tuple[float, np.ndarray, Dict[str, float]]:
        """Evaluate Beutler soft-core LJ + quadratic two-PME alchemical energy, forces, and dU/dlam."""
        if self._pme_plan is None:
            raise RuntimeError("Alchemical evaluation requires an active PME plan")
        pos = _to_xyz_f64(positions_nm, self.n_atoms, "positions_nm")
        box_col9 = self._resolve_box_col9(box_nm, required=True)
        mask_arr = np.ascontiguousarray(np.asarray(lig_mask, dtype=np.int32).reshape(self.n_atoms), dtype=np.int32)

        u_nb = float(
            self.lib.xbt_gpu_biomol_alchemical_eval(
                ctypes.c_void_p(self._pme_plan),
                _ptr_f64(pos),
                _ptr_f64(box_col9),
                _ptr_i32(mask_arr),
                ctypes.c_double(float(lam_lj)),
                ctypes.c_double(float(lam_elec)),
                ctypes.c_double(float(alpha_sc)),
                _ptr_f64(self._out_f_pme),
                _ptr_f64(self._out_t5),
            )
        )

        total_e = u_nb
        total_f = self._out_f_pme.copy()
        bonded_e = 0.0
        e4 = np.zeros(4, dtype=np.float64)
        if include_bonded and self.has_bonded and self._bonded_plan is not None:
            bonded_e = float(
                self.lib.xbt_gpu_biomol_bonded_eval(
                    ctypes.c_void_p(self._bonded_plan),
                    _ptr_f64(pos),
                    _ptr_f64(box_col9),
                    _ptr_f64(self._out_f_bonded),
                    _ptr_f64(e4),
                )
            )
            total_e += bonded_e
            total_f += self._out_f_bonded

        terms = {
            "total": total_e,
            "nonbonded": float(self._out_t5[0]),
            "lj": float(self._out_t5[1]),
            "elec": float(self._out_t5[2]),
            "du_lj": float(self._out_t5[3]),
            "du_elec": float(self._out_t5[4]),
            "bonded_total": bonded_e,
            "bonds": float(e4[0]),
            "angles": float(e4[1]),
            "torsions": float(e4[2]),
            "pairs14": float(e4[3]),
        }
        return total_e, total_f, terms

    def apply_settle_positions(
        self,
        positions_nm: np.ndarray,
        ref_positions_nm: np.ndarray,
        box_nm: Optional[Any] = None,
        *,
        inplace: bool = False,
    ) -> np.ndarray:
        """Apply analytical Miyamoto-Kollman SETTLE position constraints to water triples."""
        pos = _to_xyz_f64(positions_nm, self.n_atoms, "positions_nm")
        ref = _to_xyz_f64(ref_positions_nm, self.n_atoms, "ref_positions_nm")
        out = pos if (inplace and isinstance(positions_nm, np.ndarray) and positions_nm.dtype == np.float64 and positions_nm.flags["C_CONTIGUOUS"]) else pos.copy()
        if self.n_waters == 0:
            if inplace and isinstance(positions_nm, np.ndarray):
                positions_nm[...] = out
            return out

        box_col9 = self._resolve_box_col9(box_nm, required=False)
        ok = int(
            self.lib.xbt_gpu_biomol_settle_positions(
                ctypes.c_size_t(self.n_waters),
                _ptr_i32(self._settle_triples),
                ctypes.c_double(self.settle_d_oh),
                ctypes.c_double(self.settle_d_hh),
                ctypes.c_double(self.settle_m_o),
                ctypes.c_double(self.settle_m_h),
                _ptr_f64(out),
                _ptr_f64(ref),
                _ptr_f64(box_col9),
            )
        )
        if ok == 0:
            raise RuntimeError("xbt_gpu_biomol_settle_positions failed")
        if inplace and isinstance(positions_nm, np.ndarray) and out is not positions_nm:
            positions_nm[...] = out
        return out

    def apply_settle_velocities(
        self,
        positions_nm: np.ndarray,
        velocities_nm_ps: np.ndarray,
        box_nm: Optional[Any] = None,
        *,
        inplace: bool = False,
    ) -> np.ndarray:
        """Project water velocities orthogonal to SETTLE rigid O-H and H-H bond vectors."""
        pos = _to_xyz_f64(positions_nm, self.n_atoms, "positions_nm")
        vel = _to_xyz_f64(velocities_nm_ps, self.n_atoms, "velocities_nm_ps")
        out = vel if (inplace and isinstance(velocities_nm_ps, np.ndarray) and velocities_nm_ps.dtype == np.float64 and velocities_nm_ps.flags["C_CONTIGUOUS"]) else vel.copy()
        if self.n_waters == 0:
            if inplace and isinstance(velocities_nm_ps, np.ndarray):
                velocities_nm_ps[...] = out
            return out

        box_col9 = self._resolve_box_col9(box_nm, required=False)
        ok = int(
            self.lib.xbt_gpu_biomol_settle_velocities(
                ctypes.c_size_t(self.n_waters),
                _ptr_i32(self._settle_triples),
                ctypes.c_double(self.settle_m_o),
                ctypes.c_double(self.settle_m_h),
                _ptr_f64(pos),
                _ptr_f64(out),
                _ptr_f64(box_col9),
            )
        )
        if ok == 0:
            raise RuntimeError("xbt_gpu_biomol_settle_velocities failed")
        if inplace and isinstance(velocities_nm_ps, np.ndarray) and out is not velocities_nm_ps:
            velocities_nm_ps[...] = out
        return out

    def apply_lincs_positions(
        self,
        positions_nm: np.ndarray,
        ref_positions_nm: np.ndarray,
        box_nm: Optional[Any] = None,
        *,
        n_iter: int = 2,
        lincs_order: int = 4,
        inplace: bool = False,
    ) -> np.ndarray:
        """Apply Hess 1997 matrix-free LINCS position constraints on Metal GPU."""
        pos = _to_xyz_f64(positions_nm, self.n_atoms, "positions_nm")
        ref = _to_xyz_f64(ref_positions_nm, self.n_atoms, "ref_positions_nm")
        out = pos if (inplace and isinstance(positions_nm, np.ndarray) and positions_nm.dtype == np.float64 and positions_nm.flags["C_CONTIGUOUS"]) else pos.copy()
        if self.n_lincs == 0:
            if inplace and isinstance(positions_nm, np.ndarray):
                positions_nm[...] = out
            return out

        box_col9 = self._resolve_box_col9(box_nm, required=False)
        ok = int(
            self.lib.xbt_gpu_biomol_lincs_positions(
                ctypes.c_size_t(self.n_atoms),
                ctypes.c_size_t(self.n_lincs),
                _ptr_i32(self._lincs_ij),
                _ptr_f64(self._lincs_d0),
                _ptr_f64(self.inv_mass),
                _ptr_f64(out),
                _ptr_f64(ref),
                _ptr_f64(box_col9),
                ctypes.c_int32(int(n_iter)),
                ctypes.c_int32(int(lincs_order)),
            )
        )
        if ok == 0:
            raise RuntimeError("xbt_gpu_biomol_lincs_positions failed")
        if inplace and isinstance(positions_nm, np.ndarray) and out is not positions_nm:
            positions_nm[...] = out
        return out

    def apply_lincs_velocities(
        self,
        positions_nm: np.ndarray,
        velocities_nm_ps: np.ndarray,
        box_nm: Optional[Any] = None,
        *,
        lincs_order: int = 4,
        inplace: bool = False,
    ) -> np.ndarray:
        """Project velocities onto the LINCS constraint manifold on Metal GPU."""
        pos = _to_xyz_f64(positions_nm, self.n_atoms, "positions_nm")
        vel = _to_xyz_f64(velocities_nm_ps, self.n_atoms, "velocities_nm_ps")
        out = vel if (inplace and isinstance(velocities_nm_ps, np.ndarray) and velocities_nm_ps.dtype == np.float64 and velocities_nm_ps.flags["C_CONTIGUOUS"]) else vel.copy()
        if self.n_lincs == 0:
            if inplace and isinstance(velocities_nm_ps, np.ndarray):
                velocities_nm_ps[...] = out
            return out

        box_col9 = self._resolve_box_col9(box_nm, required=False)
        ok = int(
            self.lib.xbt_gpu_biomol_lincs_velocities(
                ctypes.c_size_t(self.n_atoms),
                ctypes.c_size_t(self.n_lincs),
                _ptr_i32(self._lincs_ij),
                _ptr_f64(self.inv_mass),
                _ptr_f64(pos),
                _ptr_f64(out),
                _ptr_f64(box_col9),
                ctypes.c_int32(int(lincs_order)),
            )
        )
        if ok == 0:
            raise RuntimeError("xbt_gpu_biomol_lincs_velocities failed")
        if inplace and isinstance(velocities_nm_ps, np.ndarray) and out is not velocities_nm_ps:
            velocities_nm_ps[...] = out
        return out

    def _verlet_kick_drift(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        forces: Optional[np.ndarray],
        kick_dt: float,
        drift_dt: float,
    ) -> None:
        ok = int(
            self.lib.xbt_gpu_biomol_verlet_kick_drift(
                ctypes.c_size_t(self.n_atoms),
                _ptr_f64(pos),
                _ptr_f64(vel),
                _ptr_f64(forces),
                _ptr_f64(self.inv_mass),
                ctypes.c_double(float(kick_dt)),
                ctypes.c_double(float(drift_dt)),
            )
        )
        if ok == 0:
            raise RuntimeError("xbt_gpu_biomol_verlet_kick_drift failed")

    def step_verlet(
        self,
        positions_nm: np.ndarray,
        velocities_nm_ps: np.ndarray,
        box_nm: Optional[Any],
        dt_ps: float,
        n_steps: int = 1,
        *,
        forces_nm: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """Advance constrained Velocity Verlet for ``n_steps`` steps on Metal GPU.

        Updates ``positions_nm`` and ``velocities_nm_ps`` in place (if contiguous float64)
        and returns ``(positions_nm, velocities_nm_ps, last_energy_kj_mol, last_forces_kj_mol_nm)``.
        """
        dt = float(dt_ps)
        if dt <= 0.0:
            raise ValueError(f"dt_ps must be positive, got {dt_ps}")
        steps = int(n_steps)
        if steps <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}")

        pos = _to_xyz_f64(positions_nm, self.n_atoms, "positions_nm")
        vel = _to_xyz_f64(velocities_nm_ps, self.n_atoms, "velocities_nm_ps")
        if pos is positions_nm:
            pos_work = pos
        else:
            pos_work = pos.copy()
        if vel is velocities_nm_ps:
            vel_work = vel
        else:
            vel_work = vel.copy()

        if (
            self.is_periodic
            and self.has_nonbonded
            and self._pme_plan is not None
        ):
            box_col9 = self._resolve_box_col9(box_nm, required=True)
            e_last = ctypes.c_double(0.0)
            f_out = np.empty((self.n_atoms, 3), dtype=np.float64)
            ok = int(
                self.lib.xbt_gpu_biomol_md_batch_run(
                    ctypes.c_void_p(self._pme_plan),
                    ctypes.c_void_p(self._bonded_plan if self.has_bonded and self._bonded_plan is not None else 0),
                    ctypes.c_size_t(self.n_atoms),
                    _ptr_f64(pos_work),
                    _ptr_f64(vel_work),
                    _ptr_f64(self.inv_mass),
                    _ptr_f64(box_col9),
                    ctypes.c_double(dt),
                    ctypes.c_size_t(steps),
                    ctypes.c_size_t(self.n_waters),
                    _ptr_i32(self._settle_triples) if self.n_waters > 0 else None,
                    ctypes.c_double(self.settle_d_oh),
                    ctypes.c_double(self.settle_d_hh),
                    ctypes.c_double(self.settle_m_o),
                    ctypes.c_double(self.settle_m_h),
                    ctypes.c_size_t(self.n_lincs),
                    _ptr_i32(self._lincs_ij) if self.n_lincs > 0 else None,
                    _ptr_f64(self._lincs_d0) if self.n_lincs > 0 else None,
                    ctypes.c_int32(4),
                    ctypes.c_int32(4),
                    ctypes.byref(e_last),
                    _ptr_f64(f_out),
                )
            )
            if ok == 0:
                raise RuntimeError("xbt_gpu_biomol_md_batch_run failed")
            if isinstance(positions_nm, np.ndarray) and pos_work is not positions_nm:
                positions_nm[...] = pos_work
            if isinstance(velocities_nm_ps, np.ndarray) and vel_work is not velocities_nm_ps:
                velocities_nm_ps[...] = vel_work
            return pos_work, vel_work, float(e_last.value), f_out

        has_constraints = (self.n_waters > 0) or (self.n_lincs > 0)
        if forces_nm is None:
            last_energy, last_forces, _ = self.eval_forces(pos_work, box_nm)
        else:
            last_forces = _to_xyz_f64(forces_nm, self.n_atoms, "forces_nm")
            last_energy = 0.0

        inv_dt = 1.0 / dt
        half_dt = 0.5 * dt
        pos_ref = np.empty_like(pos_work) if has_constraints else None
        pos_uncons = np.empty_like(pos_work) if has_constraints else None

        for _ in range(steps):
            if has_constraints:
                assert pos_ref is not None and pos_uncons is not None
                np.copyto(pos_ref, pos_work)

            # Half-kick + full drift
            self._verlet_kick_drift(pos_work, vel_work, last_forces, half_dt, dt)

            if has_constraints:
                assert pos_ref is not None and pos_uncons is not None
                np.copyto(pos_uncons, pos_work)
                if self.n_waters > 0:
                    self.apply_settle_positions(pos_work, pos_ref, box_nm, inplace=True)
                if self.n_lincs > 0:
                    self.apply_lincs_positions(pos_work, pos_ref, box_nm, inplace=True)
                # RATTLE position-constraint velocity correction
                vel_work += (pos_work - pos_uncons) * inv_dt

            # Force evaluation at constrained r(t + dt)
            last_energy, last_forces, _ = self.eval_forces(pos_work, box_nm)

            # Second half-kick
            self._verlet_kick_drift(pos_work, vel_work, last_forces, half_dt, 0.0)

            if has_constraints:
                if self.n_waters > 0:
                    self.apply_settle_velocities(pos_work, vel_work, box_nm, inplace=True)
                if self.n_lincs > 0:
                    self.apply_lincs_velocities(pos_work, vel_work, box_nm, inplace=True)

        if isinstance(positions_nm, np.ndarray) and pos_work is not positions_nm:
            positions_nm[...] = pos_work
        if isinstance(velocities_nm_ps, np.ndarray) and vel_work is not velocities_nm_ps:
            velocities_nm_ps[...] = vel_work

        return pos_work, vel_work, last_energy, last_forces

    def close(self) -> None:
        """Release native Metal plans."""
        if getattr(self, "lib", None) is None:
            return
        if getattr(self, "_bonded_plan", None) is not None:
            self.lib.xbt_gpu_biomol_bonded_destroy(ctypes.c_void_p(self._bonded_plan))
            self._bonded_plan = None
        if getattr(self, "_pme_plan", None) is not None:
            self.lib.xbt_gpu_biomol_pme_destroy(ctypes.c_void_p(self._pme_plan))
            self._pme_plan = None

    def __enter__(self) -> "MetalBiomolEngine":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
