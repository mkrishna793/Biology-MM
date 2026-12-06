"""Compatibility import for the experimental quantum bindings."""

import warnings

from .experimental.quantum import (
    QMODE_NONADIABATIC,
    QMODE_RPMD,
    QMODE_SCALAR_CHARGE,
    QMODE_SPIN,
    QMODE_XTB,
    QuantumObservables,
    QuantumPlugin,
    default_quantum_library_path,
)
from .experimental.quantum import __all__ as __all__

warnings.warn(
    "Import experimental quantum bindings from biology_mm.experimental.quantum.",
    DeprecationWarning,
    stacklevel=2,
)
