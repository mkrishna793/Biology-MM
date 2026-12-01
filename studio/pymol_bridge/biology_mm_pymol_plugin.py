"""Biology-MM Optional PyMOL Live-Stream & Trajectory Bridge (v3.1.0).

Lightweight standalone plugin (~140 lines, zero dependencies beyond Python stdlib)
that lets PyMOL users connect directly to a running Biology-MM Studio server
(`http://127.0.0.1:8765`), pull live simulation frames, steer temperature/solvent/HMR,
or load exported `.pdb` + `.dcd`/`.xtc` trajectories into PyMOL.

Install inside PyMOL:
    PyMOL> run /path/to/Biology-MM/studio/pymol_bridge/biology_mm_pymol_plugin.py
    PyMOL> bmm_connect http://127.0.0.1:8765
    PyMOL> bmm_sync
    PyMOL> bmm_step 50
    PyMOL> bmm_load_traj
"""

from __future__ import annotations

import json
import os
import tempfile
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

try:
    from pymol import cmd  # type: ignore[import-not-found]
except ImportError:  # Allows importing/testing outside PyMOL
    cmd = None  # type: ignore[assignment]


class BiologyMMPyMOLBridge:
    """Stateless HTTP client bridging a running Biology-MM Studio server to PyMOL."""

    def __init__(self, base_url: str = "http://127.0.0.1:8765") -> None:
        self.base_url = base_url.rstrip("/")
        self.session_id: Optional[str] = None
        self._tmp_dir = tempfile.mkdtemp(prefix="bmm_pymol_")

    def _req(self, path: str, method: str = "GET", payload: Optional[Dict[str, Any]] = None) -> bytes:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            return resp.read()

    def connect(self, session_id: Optional[str] = None) -> str:
        """Connect to the specified session_id or auto-select the latest active Biology-MM session."""
        if session_id:
            self.session_id = session_id.strip()
            return self.session_id
        caps = json.loads(self._req("/api/capabilities").decode("utf-8"))
        sessions = caps.get("active_sessions") or []
        if sessions:
            self.session_id = str(sessions[-1])
        else:
            # Fallback: query sessions list if available
            try:
                lst = json.loads(self._req("/api/sessions").decode("utf-8"))
                if isinstance(lst, list) and lst:
                    last = lst[-1]
                    self.session_id = str(last["session_id"] if isinstance(last, dict) else last)
            except Exception:
                pass
        if not self.session_id:
            raise RuntimeError(
                f"No active Biology-MM session found at {self.base_url}. "
                "Start a structure in Biology-MM Studio or pass a session_id to bmm_connect."
            )
        return self.session_id

    def fetch_cif_file(self, channel: str = "force-magnitude") -> str:
        """Download the current live mmCIF snapshot to a local temp file and return its path."""
        sid = self.session_id or self.connect()
        cif_bytes = self._req(f"/api/sessions/{sid}/structure.cif?channel={channel}")
        out_path = os.path.join(self._tmp_dir, f"bmm_{sid}.cif")
        with open(out_path, "wb") as f:
            f.write(cif_bytes)
        return out_path

    def fetch_trajectory_files(self, fmt: str = "dcd") -> Dict[str, str]:
        """Download companion `.pdb` topology and binary `.dcd`/`.xtc` trajectory from Biology-MM."""
        sid = self.session_id or self.connect()
        fmt_clean = fmt.lower().strip().lstrip(".")
        if fmt_clean not in ("dcd", "xtc"):
            raise ValueError("Trajectory format must be 'dcd' or 'xtc'")
        pdb_path = os.path.join(self._tmp_dir, f"bmm_{sid}.pdb")
        traj_path = os.path.join(self._tmp_dir, f"bmm_{sid}.{fmt_clean}")
        with open(pdb_path, "wb") as f:
            f.write(self._req(f"/api/sessions/{sid}/export/pdb"))
        with open(traj_path, "wb") as f:
            f.write(self._req(f"/api/sessions/{sid}/export/{fmt_clean}"))
        return {"pdb": pdb_path, "trajectory": traj_path}

    def step(self, n_steps: int = 20) -> Dict[str, Any]:
        """Advance the live Biology-MM simulation by `n_steps` and return telemetry metrics."""
        sid = self.session_id or self.connect()
        raw = self._req(f"/api/sessions/{sid}/step", method="POST", payload={"n_steps": int(n_steps)})
        return json.loads(raw.decode("utf-8"))

    def fetch_alphafold(self, uniprot_id: str, implicit_solvent: str = "obc2") -> Dict[str, Any]:
        """Start an AlphaFold DB confidence-guided simulation on the Biology-MM server."""
        uid = uniprot_id.strip().upper()
        raw = self._req(
            f"/api/sessions/alphafold/{uid}?storage_mode=tryte-all-atom&implicit_solvent={implicit_solvent}",
            method="POST",
        )
        res = json.loads(raw.decode("utf-8"))
        self.session_id = str(res["session_id"])
        return res


_BRIDGE = BiologyMMPyMOLBridge()


def bmm_connect(base_url: str = "http://127.0.0.1:8765", session_id: str = "") -> None:
    """PyMOL command: connect to a running Biology-MM Studio server."""
    global _BRIDGE
    _BRIDGE = BiologyMMPyMOLBridge(base_url=base_url)
    sid = _BRIDGE.connect(session_id or None)
    print(f"[Biology-MM] Connected to {base_url} (session_id={sid})")


def bmm_sync(obj_name: str = "biology_mm", channel: str = "force-magnitude") -> None:
    """PyMOL command: pull the latest live mmCIF frame from Biology-MM into PyMOL."""
    cif_path = _BRIDGE.fetch_cif_file(channel=channel)
    if cmd is not None:
        cmd.load(cif_path, obj_name, state=1)
        cmd.spectrum("b", "blue_white_red", obj_name)
        print(f"[Biology-MM] Synced live frame -> PyMOL object '{obj_name}' (colored by {channel})")


def bmm_step(n_steps: int = 25, obj_name: str = "biology_mm") -> None:
    """PyMOL command: advance Biology-MM by N steps and append the new frame to PyMOL."""
    m = _BRIDGE.step(int(n_steps))
    cif_path = _BRIDGE.fetch_cif_file()
    if cmd is not None:
        cmd.load(cif_path, obj_name, state=0)  # Append as next trajectory state
    print(
        f"[Biology-MM] step={m.get('step')}  T={m.get('temperature_K', 0.0):.1f} K  "
        f"E={m.get('potential_energy', 0.0):.1f}  health={m.get('health_status')}"
    )


def bmm_load_traj(fmt: str = "dcd", obj_name: str = "biology_mm_traj") -> None:
    """PyMOL command: download full .pdb + .dcd/.xtc trajectory from Biology-MM into PyMOL."""
    files = _BRIDGE.fetch_trajectory_files(fmt=fmt)
    if cmd is not None:
        cmd.load(files["pdb"], obj_name)
        cmd.load_traj(files["trajectory"], obj_name)
        print(f"[Biology-MM] Loaded trajectory '{files['trajectory']}' into PyMOL object '{obj_name}'")


if cmd is not None:
    cmd.extend("bmm_connect", bmm_connect)
    cmd.extend("bmm_sync", bmm_sync)
    cmd.extend("bmm_step", bmm_step)
    cmd.extend("bmm_load_traj", bmm_load_traj)
    print("[Biology-MM PyMOL Bridge v3.1.0 loaded] Commands: bmm_connect, bmm_sync, bmm_step, bmm_load_traj")
