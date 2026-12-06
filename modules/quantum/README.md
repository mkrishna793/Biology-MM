# Experimental quantum prototypes

Build this separate Rust workspace only for explicit experiments. Classical
Trium-XBT, Metal, Studio, and the SDK's classical workflows run independently.

From the repository root, using the SDK's Python environment with `pytest` installed:

```sh
cargo build --release --manifest-path modules/quantum/Cargo.toml
PYTHONPATH=python python -m pytest -q modules/quantum/test_quantum_abi.py
```

Use the experimental namespace explicitly:

```python
from biology_mm.experimental.quantum import QMODE_SCALAR_CHARGE, QuantumPlugin

with QuantumPlugin.load(QMODE_SCALAR_CHARGE) as prototype:
    print(prototype.get_observables())
```

Importing the bindings does not load the library. The source checkout supplies
the default build path. From an installed SDK or a custom Cargo target, pass
the library path to `QuantumPlugin.load(..., library_path=...)`. For the ABI
smoke test, a custom path can be supplied with `TRIUM_QUANTUM_LIB`.

The old `biology_mm.quantum_plugin` import forwards with a deprecation warning.
`QMODE_XTB` remains an alias for `QMODE_SCALAR_CHARGE`, ABI mode 1. The historical
name refers to a scalar charge equilibration prototype with damped dispersion
and point-charge embedding. It lacks electronic orbitals, a molecular bonding
potential and short-range repulsion, so it cannot establish even an equilibrium
bond length for neutral H₂. The other modes are small ring-polymer,
nonadiabatic, and spin prototypes. Their smoke tests check ABI behavior and
selected numerical invariants. Electronic-structure accuracy, reaction
predictions, and compatibility with production classical models remain unverified.
