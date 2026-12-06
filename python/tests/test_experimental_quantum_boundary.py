import subprocess
import sys


def test_classical_import_does_not_expose_or_import_experimental_quantum():
    script = """
import sys
import biology_mm

assert biology_mm.GPUVerletPlan
assert not hasattr(biology_mm, 'QuantumPlugin')
assert not any(name.startswith('biology_mm.experimental') for name in sys.modules)
assert 'biology_mm.quantum_plugin' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_explicit_experimental_import_is_lazy_and_legacy_import_migrates(tmp_path, monkeypatch):
    import ctypes

    import pytest

    def unexpected_load(*_args, **_kwargs):
        pytest.fail("import or path discovery loaded the experimental shared library")

    monkeypatch.setattr(ctypes, "CDLL", unexpected_load)
    from biology_mm.experimental.quantum import (
        QMODE_SCALAR_CHARGE,
        QMODE_XTB,
        QuantumPlugin,
        default_quantum_library_path,
    )

    assert QMODE_SCALAR_CHARGE == QMODE_XTB == 1
    assert default_quantum_library_path().parent.name == "release"
    assert default_quantum_library_path().parent.parent.parent.name == "quantum"
    with pytest.raises(FileNotFoundError, match="Experimental quantum plugin"):
        QuantumPlugin.load(QMODE_SCALAR_CHARGE, library_path=tmp_path / "missing")

    with pytest.warns(DeprecationWarning, match=r"biology_mm\.experimental\.quantum"):
        from biology_mm.quantum_plugin import QuantumPlugin as LegacyQuantumPlugin

    assert LegacyQuantumPlugin is QuantumPlugin
