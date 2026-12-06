"""Opt-in bindings for experimental toy models in the separate quantum workspace.

Importing these bindings does not load the native library. ``QuantumPlugin.load``
opens it explicitly. The scalar-charge prototype has no orbital or bond potential.
"""

from __future__ import annotations

import ctypes
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

QMODE_RPMD = 0
QMODE_SCALAR_CHARGE = 1
QMODE_XTB = QMODE_SCALAR_CHARGE  # Legacy name for ABI mode 1
QMODE_NONADIABATIC = 2
QMODE_SPIN = 3

__all__ = [
    "QMODE_NONADIABATIC", "QMODE_RPMD", "QMODE_SCALAR_CHARGE", "QMODE_SPIN", "QMODE_XTB",
    "QuantumObservables", "QuantumPlugin", "default_quantum_library_path",
]


class _TriumQuantumObservablesC(ctypes.Structure):
    _fields_ = [
        ("quantum_energy_kj_mol", ctypes.c_double),
        ("zpe_or_kinetic_kj_mol", ctypes.c_double),
        ("primary_observable", ctypes.c_double),
        ("secondary_observable", ctypes.c_double),
        ("step_count", ctypes.c_uint64),
    ]


@dataclass
class QuantumObservables:
    quantum_energy_kj_mol: float
    zpe_or_kinetic_kj_mol: float
    primary_observable: float
    secondary_observable: float
    step_count: int


def default_quantum_library_path() -> Path:
    ext = "dylib" if platform.system() == "Darwin" else ("dll" if platform.system() == "Windows" else "so")
    prefix = "" if platform.system() == "Windows" else "lib"
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "modules" / "quantum" / "target" / "release" / f"{prefix}trium_quantum.{ext}"


class QuantumPlugin:
    """Explicit loader for the experimental Rust ``libtrium_quantum`` C ABI."""

    def __init__(self, lib: ctypes.CDLL, mode: int, n_dof: int = 16, temperature_k: float = 300.0, dt_ps: float = 0.0005):
        self._lib = lib
        self._handle = self._lib.trium_quantum_init(int(mode), int(n_dof), float(temperature_k), float(dt_ps))
        if not self._handle:
            raise RuntimeError("trium_quantum_init returned NULL")

    @classmethod
    def load(
        cls,
        mode: int,
        n_dof: int = 16,
        temperature_k: float = 300.0,
        dt_ps: float = 0.0005,
        library_path: Optional[str | Path] = None,
    ) -> "QuantumPlugin":
        path = Path(library_path) if library_path is not None else default_quantum_library_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"Experimental quantum plugin not found at '{path}'. "
                "Build it with: (cd modules/quantum && cargo build --release)"
            )
        lib = ctypes.CDLL(str(path))
        lib.trium_quantum_init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double]
        lib.trium_quantum_init.restype = ctypes.c_void_p

        lib.trium_quantum_eval_embedded.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.trium_quantum_eval_embedded.restype = ctypes.c_int32

        lib.trium_quantum_step_quantum_dof.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_double, ctypes.c_double]
        lib.trium_quantum_step_quantum_dof.restype = ctypes.c_int32

        lib.trium_quantum_get_observables.argtypes = [ctypes.c_void_p, ctypes.POINTER(_TriumQuantumObservablesC)]
        lib.trium_quantum_get_observables.restype = ctypes.c_int32

        lib.trium_quantum_destroy.argtypes = [ctypes.c_void_p]
        lib.trium_quantum_destroy.restype = None

        return cls(lib=lib, mode=mode, n_dof=n_dof, temperature_k=temperature_k, dt_ps=dt_ps)

    def eval_embedded(
        self,
        qm_pos_nm: np.ndarray,
        qm_atomic_numbers: np.ndarray,
        mm_pos_nm: Optional[np.ndarray] = None,
        mm_charges: Optional[np.ndarray] = None,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        qpos = np.ascontiguousarray(qm_pos_nm, dtype=np.float64)
        qz = np.ascontiguousarray(qm_atomic_numbers, dtype=np.int32).reshape(-1)
        nq = int(qpos.shape[0])
        mpos = np.ascontiguousarray(mm_pos_nm, dtype=np.float64) if mm_pos_nm is not None else np.zeros((0, 3), dtype=np.float64)
        mq = np.ascontiguousarray(mm_charges, dtype=np.float64).reshape(-1) if mm_charges is not None else np.zeros(0, dtype=np.float64)
        nm = int(mpos.shape[0])

        out_qf = np.zeros((nq, 3), dtype=np.float64)
        out_mf = np.zeros((nm, 3), dtype=np.float64)
        out_e = ctypes.c_double(0.0)
        rc = self._lib.trium_quantum_eval_embedded(
            self._handle,
            nq,
            qpos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            qz.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            nm,
            mpos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nm > 0 else None,
            mq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nm > 0 else None,
            out_qf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_mf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if nm > 0 else None,
            ctypes.byref(out_e),
        )
        if rc != 0:
            raise RuntimeError(f"trium_quantum_eval_embedded failed with rc={rc}")
        return float(out_e.value), out_qf, out_mf

    def step_dof(self, n_steps: int, param_a: float = 0.0, param_b: float = 0.0) -> None:
        rc = self._lib.trium_quantum_step_quantum_dof(self._handle, int(n_steps), float(param_a), float(param_b))
        if rc != 0:
            raise RuntimeError(f"trium_quantum_step_quantum_dof failed with rc={rc}")

    def get_observables(self) -> QuantumObservables:
        c_obs = _TriumQuantumObservablesC()
        rc = self._lib.trium_quantum_get_observables(self._handle, ctypes.byref(c_obs))
        if rc != 0:
            raise RuntimeError(f"trium_quantum_get_observables failed with rc={rc}")
        return QuantumObservables(
            quantum_energy_kj_mol=float(c_obs.quantum_energy_kj_mol),
            zpe_or_kinetic_kj_mol=float(c_obs.zpe_or_kinetic_kj_mol),
            primary_observable=float(c_obs.primary_observable),
            secondary_observable=float(c_obs.secondary_observable),
            step_count=int(c_obs.step_count),
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.trium_quantum_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "QuantumPlugin":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
