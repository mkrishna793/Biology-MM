"""FastAPI application and REST/WebSocket routes for Biology-MM-Studio."""

from __future__ import annotations

import asyncio
import io
import re
import socket
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zipfile import ZipFile

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from biology_mm import (
    AtomicSystem,
    PLUMEDParser,
    discover_open_prep_tools,
    probe_hardware,
    write_dcd,
    write_pdb_topology,
    write_xtc,
    compute_confidence_guided_setup,
    fetch_alphafold_entry,
    parse_alphafold_plddt_any,
)
from biology_mm.command_bus import TriumCommand, TriumCommandBus

from .cif_builder import build_mmcif_from_session
from .authored_amber import AuthoredAmberModel
from .engine_core import (
    ELEMENT_Z,
    PHYSICS_CHANNEL_NAMES,
    CubicSplineRadialTable,
    SimulationSession,
    compile_safe_radial_expr,
)
try:
    from .mvs_exporter import export_mvsj, export_mvsx_bytes
    _HAS_MVS_EXPORTER = True
except ImportError:
    export_mvsj = None  # type: ignore[assignment]
    export_mvsx_bytes = None  # type: ignore[assignment]
    _HAS_MVS_EXPORTER = False

from .multiscale import _decode_element_byte, expand_symmetry_assembly, unpack_tsym_binary
from . import native_viewers
from .ternary_compact import CompactSymmetryMultiscaleSession, encode_elements_uint8
from .tryte_tiles import TryteTileFullAtomSession
from .presets import PRESET_DEFINITIONS, create_preset_session, get_preset, list_presets
from .sandbox import execute_user_code
from .structure_loader import _infer_bonds_pbc, load_structure_from_bytes, load_structure_pair_from_bytes
from .ws_manager import PALETTE_NAMES, ManagedSession, SessionManager

STUDIO_VERSION = "3.1.0"
_DIST_CANDIDATES = [
    Path(__file__).resolve().parents[2] / "molstar" / "apps" / "biology-mm-studio" / "dist",
    Path(__file__).resolve().parents[2] / "frontend" / "biology-mm-studio" / "dist",
]
DEFAULT_DIST_DIR = next((p for p in _DIST_CANDIDATES if (p / "index.html").is_file()), _DIST_CANDIDATES[0])


class NativeViewerLaunch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: native_viewers.ViewerMode


class CreateSessionRequest(BaseModel):
    preset_id: str = "cnt-tersoff-tensile"


class SteerPayload(BaseModel):
    temperature: Optional[float] = None
    efield_z: Optional[float] = None
    gcmc_mu: Optional[float] = None
    strain_rate: Optional[float] = None
    active_channel: Optional[str] = None
    palette: Optional[str] = None


class ScrubPayload(BaseModel):
    target_step: int = Field(..., ge=0)


class StepPayload(BaseModel):
    n_steps: int = Field(1, ge=1, le=5000)


class InsertMoleculePayload(BaseModel):
    """Neutral sites and local harmonic bonds in the session's units."""

    model_config = ConfigDict(extra="forbid")

    positions: List[Tuple[float, float, float]]
    masses: List[float]
    atomic_numbers: List[int]
    sigma: List[float]
    epsilon: List[float]
    bonds: List[Tuple[int, int, float]] = Field(default_factory=list)
    velocities: Optional[List[Tuple[float, float, float]]] = None


class CustomPhysicsPayload(BaseModel):
    potential_expr: str
    r_min: float = Field(0.08, gt=0.0)
    r_max: float = Field(0.50, gt=0.0)
    n_points: int = Field(256, ge=16, le=2048)
    temperature: float = Field(300.0, ge=0.1)
    efield_z: float = 0.0
    gcmc_mu: float = -2.0
    strain_rate: float = 0.0
    dt: Optional[float] = Field(None, gt=0.0, le=0.05)
    seed_preset_id: Optional[str] = None
    params: Optional[Dict[str, float]] = None


class ActiveStructurePayload(BaseModel):
    title: str = "Imported Mol* Structure"
    coords_ang: List[List[float]]
    elements: List[str]
    charges: Optional[List[float]] = None
    bonds: Optional[List[List[int]]] = None
    box_ang: Optional[List[float]] = None
    structure_metadata: Optional[Dict[str, Any]] = None


class CreateFromStructurePayload(BaseModel):
    structure: ActiveStructurePayload
    mode: str = "metal_verlet"
    temperature: float = Field(300.0, ge=0.1)
    dt: float = Field(0.001, gt=0.0, le=0.05)


class CodeRunPayload(BaseModel):
    code: str
    timeout_s: float = Field(10.0, gt=0.1, le=30.0)
    active_structure: Optional[ActiveStructurePayload] = None
    session_id: Optional[str] = None


class RelaxPayload(BaseModel):
    max_steps: int = Field(40, ge=1, le=500)
    max_force_cap: float = Field(5000.0, gt=0.0)
    alpha_sc: float = Field(0.5, gt=0.0)
    lam: float = Field(0.5, gt=0.0, le=1.0)


class AuthoredMinimizePayload(BaseModel):
    tolerance_kj_mol_nm: float = Field(10.0, gt=0.0, allow_inf_nan=False)
    max_iterations: int = Field(100, ge=1, le=10000)



class ScaleSystemPayload(BaseModel):
    nx: int = Field(2, ge=1, le=16)
    ny: int = Field(2, ge=1, le=16)
    nz: int = Field(2, ge=1, le=16)
    storage_mode: Optional[str] = None

class MultiscalePayload(BaseModel):
    center_ang: List[float]
    aa_radius_ang: float = Field(15.0, ge=0.0)
    cg_radius_ang: float = Field(35.0, ge=0.0)


class EnhancedSamplingPayload(BaseModel):
    plumed_text: str = Field(..., min_length=3)
    one_based: bool = True
    temperature_K: float = Field(300.0, gt=0.0)
    use_topology_bonds: bool = False


class PhysicsParamsPayload(BaseModel):
    temperature: Optional[float] = Field(None, ge=0.0)
    dt: Optional[float] = Field(None, gt=0.0, le=0.05)
    rcut: Optional[float] = Field(None, gt=0.1, le=5.0)
    efield_z: Optional[float] = None
    gcmc_mu: Optional[float] = None
    strain_rate: Optional[float] = None
    sigma_scale: Optional[float] = Field(None, gt=0.1, le=5.0)
    epsilon_scale: Optional[float] = Field(None, ge=0.0, le=10.0)
    charge_scale: Optional[float] = Field(None, ge=0.0, le=10.0)


class SteerAtomPayload(BaseModel):
    atom_index: Optional[int] = None
    target_ang: Optional[List[float]] = None
    k_spring: float = Field(500.0, ge=0.0)


_ELEMENT_MASSES: Dict[str, float] = {
    "H": 1.008,
    "HE": 4.0026,
    "LI": 6.94,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "NE": 20.180,
    "NA": 22.990,
    "MG": 24.305,
    "AL": 26.982,
    "SI": 28.085,
    "P": 30.974,
    "S": 32.06,
    "CL": 35.45,
    "K": 39.098,
    "AR": 39.948,
    "CA": 40.078,
    "FE": 55.845,
    "ZN": 65.38,
    "SC": 44.956, "TI": 47.867, "V": 50.942, "CR": 51.996, "MN": 54.938,
    "CO": 58.933, "NI": 58.693, "CU": 63.546, "GA": 69.723, "GE": 72.630,
    "AS": 74.922, "SE": 78.971, "BR": 79.904, "RB": 85.468, "SR": 87.62,
    "Y": 88.906, "ZR": 91.224, "NB": 92.906, "MO": 95.95, "RU": 101.07,
    "RH": 102.91, "PD": 106.42, "AG": 107.87, "CD": 112.41, "IN": 114.82,
    "SN": 118.71, "SB": 121.76, "TE": 127.60, "I": 126.90, "CS": 132.91,
    "BA": 137.33, "LA": 138.91, "CE": 140.12, "GD": 157.25, "HF": 178.49,
    "TA": 180.95, "W": 183.84, "IR": 192.22, "PT": 195.08, "AU": 196.97,
    "PB": 207.2, "BI": 208.98, "U": 238.03,
}


def _build_system_from_structure_payload(
    payload: ActiveStructurePayload,
) -> Tuple[AtomicSystem, Optional[Dict[str, Any]]]:
    n = len(payload.coords_ang)
    if n == 0 or len(payload.elements) != n:
        raise HTTPException(
            status_code=400,
            detail="coords_ang and elements must be non-empty and match in length",
        )
    coords_ang = np.asarray(payload.coords_ang, dtype=np.float64)
    if coords_ang.shape != (n, 3) or not np.all(np.isfinite(coords_ang)):
        raise HTTPException(status_code=400, detail="coords_ang must have finite shape (N, 3)")
    pos_nm = coords_ang * 0.1

    names: List[str] = []
    masses = np.empty(n, dtype=np.float64)
    for i, raw_el in enumerate(payload.elements):
        cleaned = "".join(ch for ch in str(raw_el).strip() if ch.isalpha())
        sym = (cleaned[0].upper() + cleaned[1:].lower()) if cleaned else "C"
        names.append(sym)
        masses[i] = _ELEMENT_MASSES.get(sym.upper(), 12.011)

    if payload.charges is not None and len(payload.charges) == n:
        charges = np.asarray(payload.charges, dtype=np.float64)
    else:
        charges = np.zeros(n, dtype=np.float64)

    margin = 0.9  # 9 Angstroms uniform margin inside simulation box
    min_xyz = np.min(pos_nm, axis=0) if n > 0 else np.zeros(3, dtype=np.float64)
    pos_shifted = pos_nm - min_xyz
    span = np.ptp(pos_shifted, axis=0) if n > 1 else np.zeros(3, dtype=np.float64)
    bx, by, bz = 0.0, 0.0, 0.0
    if payload.box_ang and len(payload.box_ang) == 3:
        bx, by, bz = (max(0.0, float(v) * 0.1) for v in payload.box_ang)
    if (
        bx > 0.3
        and by > 0.3
        and bz > 0.3
        and bx >= float(span[0]) - 0.25
        and by >= float(span[1]) - 0.25
        and bz >= float(span[2]) - 0.25
    ):
        box_nm = (bx, by, bz)
        pos_nm = np.mod(pos_nm, np.array(box_nm, dtype=np.float64)[None, :])
    else:
        box_nm = (
            max(bx, float(span[0]) + 2 * margin, 2.8),
            max(by, float(span[1]) + 2 * margin, 2.8),
            max(bz, float(span[2]) + 2 * margin, 2.8),
        )
        offset = 0.5 * (np.array(box_nm) - span)
        pos_nm = pos_shifted + offset

    bonds: List[Tuple[int, int]] = []
    seen_bonds = set()
    if payload.bonds:
        for pair in payload.bonds:
            if len(pair) != 2:
                continue
            i0, j0 = int(pair[0]), int(pair[1])
            if 0 <= i0 < n and 0 <= j0 < n and i0 != j0:
                key = (min(i0, j0), max(i0, j0))
                if key not in seen_bonds:
                    seen_bonds.add(key)
                    bonds.append(key)
    if not bonds and 1 < n <= 8000:
        bonds = _infer_bonds_pbc(pos_nm, names, box_nm=np.diag(box_nm))

    sys = AtomicSystem(
        positions=pos_nm,
        masses=masses,
        charges=charges,
        box_lengths=box_nm,
        names=names,
        bonds=bonds,
        units="md",
    )
    return sys, payload.structure_metadata


def _require_session(manager: SessionManager, sid: str) -> ManagedSession:
    record = manager.get_session(sid)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Session '{sid}' not found")
    return record


def _require_generic_model(session: Any, operation: str) -> None:
    if getattr(session, "authored_model", None) is not None:
        raise HTTPException(status_code=409, detail=f"{operation} is unavailable for fixed-topology authored AMBER sessions")


def create_app(dist_dir: Optional[Path] = None) -> FastAPI:
    manager = SessionManager()
    resolved_dist = Path(dist_dir) if dist_dir is not None else DEFAULT_DIST_DIR

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            manager.close_all()

    application = FastAPI(
        title="Biology-MM-Studio API",
        version=STUDIO_VERSION,
        lifespan=lifespan,
    )
    application.state.session_manager = manager

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def add_no_cache_headers(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.endswith(".html") or request.url.path.endswith(".js"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    @application.get("/api/health")
    async def health() -> Dict[str, str]:
        return {"status": "ok", "version": STUDIO_VERSION}

    @application.get("/api/capabilities")
    async def capabilities() -> Dict[str, Any]:
        hw = probe_hardware()
        total_ram_mb = 0.0
        with manager._lock:
            for rec in manager._sessions.values():
                try:
                    total_ram_mb += float(rec.session.get_metrics().get("ram_mb", 0.0))
                except Exception:
                    pass
        return {
            "studio_version": STUDIO_VERSION,
            "hardware": asdict(hw),
            "channels": list(PHYSICS_CHANNEL_NAMES),
            "palettes": list(PALETTE_NAMES),
            "presets_count": len(PRESET_DEFINITIONS),
            "max_interactive_atoms": 262_144,
            "supports_mvsx": _HAS_MVS_EXPORTER,
            "supports_symmetry_compact": True,
            "supports_base243_ternary": True,
            "supports_tryte_27_plus_5": True,
            "supports_dcd_export": True,
            "supports_xtc_export": True,
            "supports_pdb_export": True,
            "supports_enhanced_sampling": True,
            "supports_openff_bridge": True,
            "open_prep_tools": discover_open_prep_tools(),
            "storage_mode": "symmetry-compact",
            "ram_mb": round(total_ram_mb, 4),
        }

    @application.get("/api/presets")
    async def presets() -> list[Dict[str, Any]]:
        return list_presets()

    @application.get("/api/structures/fetch/{pdb_id}")
    async def fetch_rcsb_structure(
        pdb_id: str,
        fmt: str = Query("cif"),
    ) -> Response:
        cleaned_id = str(pdb_id or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9]{4,12}", cleaned_id):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid PDB ID '{pdb_id}'; expected 4-12 alphanumeric characters",
            )
        fmt_clean = str(fmt or "cif").strip().lower()
        if fmt_clean not in ("cif", "bcif"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid format '{fmt}'; expected 'cif' or 'bcif'",
            )
        pdb_upper = cleaned_id.upper()
        if fmt_clean == "bcif":
            upstream_url = f"https://models.rcsb.org/v1/{pdb_upper}/full?encoding=bcif"
            media_type = "application/octet-stream"
            out_filename = f"{pdb_upper}.bcif"
        else:
            upstream_url = f"https://files.rcsb.org/download/{pdb_upper}.cif"
            media_type = "chemical/x-cif"
            out_filename = f"{pdb_upper}.cif"

        def _download_bytes() -> bytes:
            req = urllib.request.Request(
                upstream_url,
                headers={"User-Agent": f"Biology-MM-Studio/{STUDIO_VERSION}"},
            )
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                return resp.read()

        try:
            data = await asyncio.to_thread(_download_bytes)
        except (TimeoutError, socket.timeout) as exc:
            raise HTTPException(
                status_code=504,
                detail=f"Timed out fetching RCSB structure '{pdb_upper}' ({fmt_clean}): {exc}",
            ) from exc
        except urllib.error.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"RCSB upstream returned HTTP {exc.code} for '{pdb_upper}' ({fmt_clean})",
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise HTTPException(
                    status_code=504,
                    detail=f"Timed out fetching RCSB structure '{pdb_upper}' ({fmt_clean}): {exc.reason}",
                ) from exc
            raise HTTPException(
                status_code=502,
                detail=f"Failed to fetch RCSB structure '{pdb_upper}' ({fmt_clean}): {exc.reason}",
            ) from exc

        return Response(
            content=data,
            media_type=media_type,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Content-Disposition": f'inline; filename="{out_filename}"',
                "Cache-Control": "public, max-age=86400",
            },
        )

    @application.post("/api/sessions")
    async def create_session(payload: Optional[CreateSessionRequest] = None) -> Dict[str, Any]:
        preset_id = payload.preset_id if payload is not None else "cnt-tersoff-tensile"
        try:
            preset_info = get_preset(preset_id)
            sim = create_preset_session(preset_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        record = manager.register_session(
            sim,
            default_channel=preset_info["default_channel"],
            default_palette=preset_info["default_palette"],
        )
        metrics = sim.get_metrics()
        metrics["session_id"] = record.session_id
        return {
            "session_id": record.session_id,
            "preset": preset_info,
            "metrics": metrics,
        }


    @application.post("/api/sessions/create-from-binary")
    async def create_session_from_binary(
        request: Request,
        storage_mode: str = Query("auto"),
    ) -> Dict[str, Any]:
        """
        Stream multi-million atom structures directly from Mol* as flat binary Float32Array,
        completely bypassing V8 JSON string length limits and RAM heap explosions.
        """
        body = await request.body()
        if len(body) < 48:
            raise HTTPException(status_code=400, detail="Binary payload too short (< 48 bytes)")

        # Header: magic (4s), n_atoms (I), title_len (I), temperature (f), dt (f), mode_len (I), flags (I), box (3f), reserved (2I) = 48 bytes
        import struct
        magic, n_atoms, title_len, temperature, dt, mode_len, flags, bx, by, bz, _r1, _r2 = struct.unpack(
            "<4sIIffIIfffII", body[:48]
        )
        if magic != b"TBIN":
            raise HTTPException(status_code=400, detail="Invalid binary format magic (expected TBIN)")

        offset = 48
        coords_bytes = n_atoms * 3 * 4
        if len(body) < offset + coords_bytes:
            raise HTTPException(status_code=400, detail=f"Incomplete coordinates: expected {coords_bytes} bytes, got {len(body) - offset}")

        mode_sel = str(storage_mode or "auto").strip().lower()
        if mode_sel not in ("auto", "symmetry-compact", "tryte-all-atom", "full", "float64-full"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid storage_mode '{storage_mode}'; expected 'auto', 'symmetry-compact', 'tryte-all-atom', or 'float64-full'",
            )
        if mode_sel == "symmetry-compact":
            mode_sel = "auto"

        coords_ang = np.frombuffer(body[offset : offset + coords_bytes], dtype=np.float32).reshape(n_atoms, 3)
        offset += coords_bytes

        has_elements = bool(flags & 0x01)
        if has_elements and len(body) >= offset + n_atoms:
            elem_bytes = body[offset : offset + n_atoms]
            names = [_decode_element_byte(b) for b in elem_bytes]
            offset += n_atoms
        else:
            names = ["C"] * n_atoms

        title = body[offset : offset + title_len].decode("utf-8", errors="ignore") if title_len > 0 else "Imported Mol* Structure"
        offset += title_len
        mode = body[offset : offset + mode_len].decode("utf-8", errors="ignore") if mode_len > 0 else "metal_verlet"
        offset += mode_len

        if mode_sel in ("tryte-all-atom", "full") or (mode_sel == "auto" and n_atoms > 50_000):
            pos_nm_f32 = (coords_ang * np.float32(0.1)).astype(np.float32, copy=True)
            z_u8 = encode_elements_uint8(names)
            box_nm_opt = (float(bx) * 0.1, float(by) * 0.1, float(bz) * 0.1) if (bx > 0 and by > 0 and bz > 0) else None
            sim_tryte = TryteTileFullAtomSession(
                positions_nm=pos_nm_f32,
                atomic_numbers=z_u8,
                charges=None,
                box_nm=box_nm_opt,
                mode=mode,
                dt=dt if dt > 0 else 0.002,
                temperature=temperature if temperature > 0 else 300.0,
                structure_metadata={"source": "molstar-binary-tryte", "title": title, "atom_count": n_atoms},
            )
            minimization = sim_tryte.minimize()
            record = manager.register_session(
                sim_tryte,
                default_channel="force-magnitude",
                default_palette="plasma",
            )
            metrics = sim_tryte.get_metrics()
            metrics["session_id"] = record.session_id
            return {
                "session_id": record.session_id,
                "title": title,
                "storage_mode": metrics["storage_mode"],
                "minimization": minimization,
                "metrics": metrics,
            }

        pos_nm = coords_ang.astype(np.float64) * 0.1
        masses = np.array([_ELEMENT_MASSES.get(s.upper(), 12.011) for s in names], dtype=np.float64)
        charges = np.zeros(n_atoms, dtype=np.float64)

        margin = 0.9  # 9 Angstroms margin
        min_xyz = np.min(pos_nm, axis=0) if n_atoms > 0 else np.zeros(3, dtype=np.float64)
        pos_shifted = pos_nm - min_xyz
        span = np.ptp(pos_shifted, axis=0) if n_atoms > 1 else np.zeros(3, dtype=np.float64)
        if bx > 0 and by > 0 and bz > 0:
            box_nm = (float(bx) * 0.1, float(by) * 0.1, float(bz) * 0.1)
            pos_nm = np.mod(pos_nm, np.array(box_nm, dtype=np.float64)[None, :])
        else:
            box_nm = (
                max(float(span[0]) + 2 * margin, 2.8),
                max(float(span[1]) + 2 * margin, 2.8),
                max(float(span[2]) + 2 * margin, 2.8),
            )
            offset_pos = 0.5 * (np.array(box_nm) - span)
            pos_nm = pos_shifted + offset_pos

        inferred_bonds = _infer_bonds_pbc(pos_nm, names, box_nm=np.diag(box_nm)) if 1 < n_atoms <= 8000 else []
        sys = AtomicSystem(
            positions=pos_nm,
            masses=masses,
            charges=charges,
            box_lengths=box_nm,
            names=names,
            bonds=inferred_bonds,
            units="md",
        )

        sim = SimulationSession(
            sys,
            mode=mode,
            dt=dt if dt > 0 else 0.001,
            temperature=temperature if temperature > 0 else 300.0,
            rcut=1.0,
            alpha_dsf=0.0,
            structure_metadata={"source": "molstar-binary", "atom_count": n_atoms},
        )
        minimization = sim.minimize()
        record = manager.register_session(
            sim,
            default_channel="force-magnitude",
            default_palette="plasma",
        )
        metrics = sim.get_metrics()
        metrics["session_id"] = record.session_id
        return {
            "session_id": record.session_id,
            "title": title,
            "minimization": minimization,
            "metrics": metrics,
        }

    @application.post("/api/sessions/create-from-symmetry")
    async def create_session_from_symmetry(
        request: Request,
        storage_mode: str = Query("auto"),
    ) -> Dict[str, Any]:
        """
        Ingest a compact 4-byte-aligned `TSYM` biological symmetry assembly packet.
        For large assemblies (> 50,000 atoms in `auto` mode, or explicit `symmetry-compact`),
        instantiates `CompactSymmetryMultiscaleSession` directly WITHOUT expanding 40M+
        float64 arrays in RAM.
        """
        mode_sel = str(storage_mode or "auto").strip().lower()
        if mode_sel not in ("auto", "symmetry-compact", "tryte-all-atom", "full"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid storage_mode '{storage_mode}'; expected 'auto', 'symmetry-compact', 'tryte-all-atom', or 'full'",
            )

        body = await request.body()
        try:
            sym = unpack_tsym_binary(body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        n_total = int(sym.n_asu_atoms) * int(sym.n_transforms)
        if n_total == 0:
            raise HTTPException(status_code=400, detail="Symmetry assembly contains 0 atoms")

        if mode_sel == "symmetry-compact" or (mode_sel == "auto" and n_total > 50_000):
            sim_compact = CompactSymmetryMultiscaleSession.from_tsym_payload(sym)
            relaxation = sim_compact.relax_clashes()
            record = manager.register_session(
                sim_compact,
                default_channel="force-magnitude",
                default_palette="plasma",
            )
            metrics = sim_compact.get_metrics()
            metrics["session_id"] = record.session_id
            return {
                "session_id": record.session_id,
                "title": sym.title,
                "n_asu_atoms": sym.n_asu_atoms,
                "n_transforms": sym.n_transforms,
                "n_atoms": n_total,
                "storage_mode": metrics["storage_mode"],
                "relaxation": relaxation,
                "metrics": metrics,
            }

        if mode_sel in ("tryte-all-atom", "full"):
            sim_tryte = TryteTileFullAtomSession.from_tsym_payload(sym)
            relaxation = sim_tryte.relax_clashes()
            record = manager.register_session(
                sim_tryte,
                default_channel="force-magnitude",
                default_palette="plasma",
            )
            metrics = sim_tryte.get_metrics()
            metrics["session_id"] = record.session_id
            return {
                "session_id": record.session_id,
                "title": sym.title,
                "n_asu_atoms": sym.n_asu_atoms,
                "n_transforms": sym.n_transforms,
                "n_atoms": n_total,
                "storage_mode": metrics["storage_mode"],
                "relaxation": relaxation,
                "metrics": metrics,
            }

        expanded_coords_ang, expanded_elements = expand_symmetry_assembly(
            sym.asu_coords_ang,
            sym.asu_elements,
            sym.transforms_4x4,
        )
        n_atoms = int(expanded_coords_ang.shape[0])
        if n_atoms == 0:
            raise HTTPException(status_code=400, detail="Symmetry expansion produced 0 atoms")

        pos_nm = expanded_coords_ang.astype(np.float64) * 0.1
        masses = np.array([_ELEMENT_MASSES.get(s.upper(), 12.011) for s in expanded_elements], dtype=np.float64)
        charges = np.zeros(n_atoms, dtype=np.float64)

        margin = 0.9
        min_xyz = np.min(pos_nm, axis=0)
        pos_shifted = pos_nm - min_xyz
        span = np.ptp(pos_shifted, axis=0) if n_atoms > 1 else np.zeros(3, dtype=np.float64)
        bx, by, bz = sym.box_ang
        if bx > 0 and by > 0 and bz > 0:
            box_nm = (float(bx) * 0.1, float(by) * 0.1, float(bz) * 0.1)
        else:
            box_nm = (
                max(float(span[0]) + 2 * margin, 2.8),
                max(float(span[1]) + 2 * margin, 2.8),
                max(float(span[2]) + 2 * margin, 2.8),
            )
        offset_pos = 0.5 * (np.array(box_nm) - span)
        pos_nm = pos_shifted + offset_pos

        sys = AtomicSystem(
            positions=pos_nm,
            masses=masses,
            charges=charges,
            box_lengths=box_nm,
            names=expanded_elements,
            bonds=[],
            units="md",
        )
        sim = SimulationSession(
            sys,
            mode=sym.mode or "metal_verlet",
            dt=sym.dt if sym.dt > 0 else 0.002,
            temperature=sym.temperature if sym.temperature > 0 else 300.0,
            rcut=1.0,
            alpha_dsf=0.0,
            structure_metadata={
                "source": "molstar-symmetry",
                "n_asu_atoms": sym.n_asu_atoms,
                "n_transforms": sym.n_transforms,
                "atom_count": n_atoms,
            },
        )
        relaxation = sim.relax_clashes()
        record = manager.register_session(
            sim,
            default_channel="force-magnitude",
            default_palette="plasma",
        )
        metrics = sim.get_metrics()
        metrics["session_id"] = record.session_id
        return {
            "session_id": record.session_id,
            "title": sym.title,
            "n_asu_atoms": sym.n_asu_atoms,
            "n_transforms": sym.n_transforms,
            "n_atoms": n_atoms,
            "relaxation": relaxation,
            "metrics": metrics,
        }

    @application.post("/api/sessions/from-structure")
    async def create_session_from_structure(payload: CreateFromStructurePayload) -> Dict[str, Any]:
        sys, meta = _build_system_from_structure_payload(payload.structure)
        sim = SimulationSession(
            sys,
            mode=payload.mode,
            dt=payload.dt,
            temperature=payload.temperature,
            rcut=1.0,
            alpha_dsf=0.25 if np.any(sys.charges != 0.0) else 0.0,
            structure_metadata=meta,
        )
        minimization = sim.minimize()
        record = manager.register_session(
            sim,
            default_channel="force-magnitude",
            default_palette="plasma",
        )
        metrics = sim.get_metrics()
        metrics["session_id"] = record.session_id
        return {
            "session_id": record.session_id,
            "title": payload.structure.title,
            "minimization": minimization,
            "metrics": metrics,
        }

    @application.post("/api/sessions/upload")
    async def upload_structure_file(
        request: Request,
        filename: str = Query("uploaded_structure.pdb"),
        mode: str = Query("metal_verlet"),
        dt: Optional[float] = Query(None, gt=0, allow_inf_nan=False),
        temperature: float = Query(300.0),
        seed: Optional[int] = Query(None, ge=0),
        storage_mode: str = Query("auto"),
        lj_switch_nm: Optional[float] = Query(None, gt=0, allow_inf_nan=False),
        ewald_error_tolerance: Optional[float] = Query(None, gt=0, lt=0.5, allow_inf_nan=False),
        platform: str = Query("Reference"),
        constraints: str = Query("none"),
        hydrogen_mass_amu: Optional[float] = Query(None, gt=0, allow_inf_nan=False),
        pressure_bar: Optional[float] = Query(None, gt=0, allow_inf_nan=False),
    ) -> Dict[str, Any]:
        """Ingest raw structure bytes (.pdb, .cif/.mmcif, .gro, .xyz, .data) without JSON size bottlenecks."""
        mode_sel = str(storage_mode or "auto").strip().lower()
        if mode_sel not in ("auto", "symmetry-compact", "tryte-all-atom", "full", "float64-full"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid storage_mode '{storage_mode}'; expected 'auto', 'symmetry-compact', 'tryte-all-atom', or 'float64-full'",
            )
        if mode_sel == "symmetry-compact":
            mode_sel = "auto"
        content_type = (request.headers.get("content-type") or "").lower()
        amber_pair = None
        if "multipart/form-data" in content_type:
            form = await request.form()
            uploaded_files = []
            for _key, val in form.multi_items():
                if hasattr(val, "read"):
                    try:
                        data_bytes = await val.read()
                        if data_bytes:
                            uploaded_files.append((data_bytes, getattr(val, "filename", None) or filename))
                    finally:
                        if hasattr(val, "close"):
                            await val.close()
            if not uploaded_files:
                raise HTTPException(status_code=400, detail="Empty multipart upload. Attach at least one structure file.")
            if len(uploaded_files) > 2:
                raise HTTPException(status_code=400, detail="Upload one structure or one topology and coordinate pair.")
            try:
                if len(uploaded_files) == 1:
                    sys, meta = load_structure_from_bytes(uploaded_files[0][0], uploaded_files[0][1])
                else:
                    amber_topology = [data for data, name in uploaded_files if name.lower().endswith((".prmtop", ".parm7"))]
                    if amber_topology:
                        amber_restart = [data for data, name in uploaded_files if name.lower().endswith((".inpcrd", ".rst7"))]
                        if len(amber_topology) != 1 or len(amber_restart) != 1:
                            raise ValueError("Authored AMBER upload requires one .prmtop/.parm7 and one .inpcrd/.rst7 file")
                        amber_pair = (amber_topology[0], amber_restart[0])
                    sys, meta = load_structure_pair_from_bytes(
                        uploaded_files[0][0],
                        uploaded_files[0][1],
                        uploaded_files[1][0],
                        uploaded_files[1][1],
                    )
            except Exception as e:
                names_str = ", ".join(fn for _, fn in uploaded_files[:2])
                raise HTTPException(status_code=400, detail=f"Failed to parse uploaded files ({names_str}): {e}")
        else:
            body = await request.body()
            if not body:
                raise HTTPException(status_code=400, detail="Empty request body. Upload raw file bytes.")
            try:
                sys, meta = load_structure_from_bytes(body, filename)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Failed to parse structure file '{filename}': {e}")

        if amber_pair is None and lj_switch_nm is not None:
            raise HTTPException(status_code=400, detail="LJ switching requires a paired periodic authored AMBER upload")
        if amber_pair is None and ewald_error_tolerance is not None:
            raise HTTPException(status_code=400, detail="PME accuracy requires a paired periodic authored AMBER upload")
        if dt is None:
            dt = 0.0005 if amber_pair is not None else 0.002
        if amber_pair is None and mode == "authored_amber":
            raise HTTPException(status_code=400, detail="Authored AMBER requires an uploaded topology and restart pair")
        if amber_pair is not None:
            if mode_sel not in ("auto", "float64-full") or mode not in ("metal_verlet", "authored_amber"):
                raise HTTPException(status_code=400, detail="Authored AMBER requires fixed-cell float64 dynamics")
            if not np.isfinite(dt) or dt <= 0 or not np.isfinite(temperature) or temperature < 0:
                raise HTTPException(status_code=400, detail="Authored AMBER requires a positive timestep and nonnegative temperature")
            model = None
            try:
                model = AuthoredAmberModel.from_bytes(
                    *amber_pair,
                    lj_switch_nm=lj_switch_nm,
                    ewald_error_tolerance=ewald_error_tolerance,
                    platform=platform,
                    constraints=constraints,
                    hydrogen_mass_amu=hydrogen_mass_amu,
                    pressure_bar=pressure_bar,
                    temperature_k=temperature,
                )
                sim: Any = SimulationSession(
                    sys,
                    mode="authored_amber",
                    dt=dt,
                    temperature=temperature,
                    structure_metadata=meta,
                    authored_model=model,
                    seed=202611 if seed is None else seed,
                )
            except ValueError as exc:
                if model is not None:
                    model.close()
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            # Preserve the uploaded coordinates. Users can inspect the initial forces before running.
            minimization = {
                "iterations": 0,
                "energy_before": sim.potential_energy,
                "energy_after": sim.potential_energy,
                "max_force_after": float(np.max(np.linalg.norm(sim.forces, axis=1))),
                "skipped": True,
            }
        elif mode_sel in ("tryte-all-atom", "full") or (mode_sel == "auto" and sys.n_atoms > 50_000):
            if seed is not None:
                raise HTTPException(status_code=400, detail="Explicit seeds require float64-full storage for this upload")
            charges_f32 = sys.charges.astype(np.float32) if np.any(sys.charges != 0.0) else None
            sim = TryteTileFullAtomSession(
                positions_nm=sys.positions.astype(np.float32),
                atomic_numbers=sys.names,
                charges=charges_f32,
                bonds=sys.bonds,
                box_nm=sys.box_lengths,
                mode=mode,
                dt=dt,
                temperature=temperature,
                structure_metadata=meta,
            )
        else:
            sim = SimulationSession(
                sys,
                mode=mode,
                dt=dt,
                temperature=temperature,
                rcut=1.0,
                alpha_dsf=0.25 if np.any(sys.charges != 0.0) else 0.0,
                structure_metadata=meta,
                seed=202611 if seed is None else seed,
            )
        if amber_pair is None:
            minimization = sim.minimize()
        record = manager.register_session(
            sim,
            default_channel="force-magnitude",
            default_palette="plasma",
        )
        metrics = sim.get_metrics()
        metrics["session_id"] = record.session_id
        return {
            "session_id": record.session_id,
            "title": meta.get("title", filename),
            "format": meta.get("format", "unknown"),
            "coords_synthesized": bool(meta.get("coords_synthesized", False)),
            "num_atoms": sys.n_atoms,
            "num_bonds": len(sys.bonds),
            "storage_mode": metrics["storage_mode"],
            "minimization": minimization,
            "metrics": metrics,
        }

    @application.post("/api/sessions/prepare-amber")
    async def prepare_amber_session(
        request: Request,
        filename: str = Query("input.pdb"),
        ph: float = Query(7.0, ge=0.0, le=14.0),
        forcefield: str = Query("amber14-all.xml"),
        water_model: str = Query("amber14/tip3p.xml"),
        ionic_strength_molar: float = Query(0.15, ge=0.0),
        padding_nm: float = Query(1.0, gt=0.1),
        platform: str = Query("auto"),
        constraints: str = Query("hbonds"),
        hydrogen_mass_amu: Optional[float] = Query(None, gt=0, allow_inf_nan=False),
        pressure_bar: Optional[float] = Query(1.0, gt=0, allow_inf_nan=False),
        dt: float = Query(0.002, gt=0, allow_inf_nan=False),
        temperature: float = Query(300.0, ge=0.0),
        seed: int = Query(202611, ge=0),
    ) -> Dict[str, Any]:
        """Repair, protonate, solvate, neutralize, and launch a certified AMBER session from PDB/mmCIF."""
        from biology_mm.prep import prepare_biomolecular_system

        body = await request.body()
        if not body:
            raise HTTPException(status_code=400, detail="Empty request body. Upload PDB or mmCIF bytes.")
        model = None
        try:
            prepared = prepare_biomolecular_system(
                body,
                filename=filename,
                ph=ph,
                forcefield=forcefield,
                water_model=water_model,
                ionic_strength_molar=ionic_strength_molar,
                padding_nm=padding_nm,
                minimize=True,
            )
            sys, meta = load_structure_pair_from_bytes(
                prepared.prmtop_bytes, "prepared.prmtop", prepared.inpcrd_bytes, "prepared.rst7"
            )
            amber_pair = (prepared.prmtop_bytes, prepared.inpcrd_bytes)
            meta["title"] = f"{Path(filename).stem} ({forcefield})"
            meta["prep_report"] = prepared.metadata
            model = AuthoredAmberModel.from_bytes(
                *amber_pair,
                platform=platform,
                constraints=constraints,
                hydrogen_mass_amu=hydrogen_mass_amu,
                pressure_bar=pressure_bar,
                temperature_k=temperature,
            )
            sim = SimulationSession(
                sys,
                mode="authored_amber",
                dt=dt,
                temperature=temperature,
                structure_metadata=meta,
                authored_model=model,
                seed=seed,
            )
        except Exception as exc:
            if model is not None:
                model.close()
            raise HTTPException(status_code=400, detail=f"Failed to prepare AMBER system: {exc}") from exc

        record = manager.register_session(
            sim,
            default_channel="force-magnitude",
            default_palette="plasma",
        )
        metrics = sim.get_metrics()
        metrics["session_id"] = record.session_id
        return {
            "session_id": record.session_id,
            "title": meta["title"],
            "num_atoms": sys.n_atoms,
            "num_bonds": len(sys.bonds),
            "storage_mode": metrics["storage_mode"],
            "certification_tier": metrics.get("certification_tier"),
            "prep_report": prepared.metadata,
            "metrics": metrics,
        }

    @application.get("/api/sessions/{sid}/metrics")
    async def session_metrics(sid: str) -> Dict[str, Any]:
        record = _require_session(manager, sid)
        metrics = record.session.get_metrics()
        metrics["session_id"] = sid
        return metrics

    @application.post("/api/sessions/{sid}/steer")
    async def steer_session(sid: str, payload: SteerPayload) -> Dict[str, Any]:
        record = _require_session(manager, sid)
        if payload.active_channel is not None:
            if payload.active_channel not in PHYSICS_CHANNEL_NAMES:
                raise HTTPException(status_code=400, detail=f"Unknown channel '{payload.active_channel}'")
            if payload.active_channel == "atomic-stress":
                _require_generic_model(record.session, "Atomic stress")
        if payload.palette is not None:
            if payload.palette not in PALETTE_NAMES:
                raise HTTPException(status_code=400, detail=f"Unknown palette '{payload.palette}'")

        try:
            metrics = record.session.steer(
                temperature=payload.temperature,
                efield_z=payload.efield_z,
                gcmc_mu=payload.gcmc_mu,
                strain_rate=payload.strain_rate,
                active_channel=payload.active_channel,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if payload.active_channel is not None:
            record.active_channel = payload.active_channel
        if payload.palette is not None:
            record.palette = payload.palette
        metrics["session_id"] = sid
        manager.push_current_frame(record, metrics=metrics, reversed_step=False)
        return metrics

    @application.post("/api/sessions/{sid}/scrub")
    async def scrub_session(sid: str, payload: ScrubPayload) -> Dict[str, Any]:
        record = _require_session(manager, sid)
        try:
            metrics, was_reverse = manager.scrub_session(record, payload.target_step)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        metrics["session_id"] = sid
        return {"metrics": metrics, "reversed": was_reverse}

    @application.post("/api/sessions/{sid}/step")
    async def step_session(sid: str, payload: Optional[StepPayload] = None) -> Dict[str, Any]:
        record = _require_session(manager, sid)
        n_steps = payload.n_steps if payload is not None else 1
        try:
            metrics = await asyncio.to_thread(manager.step_session, record, n_steps)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        metrics["session_id"] = sid
        return metrics

    @application.post("/api/sessions/{sid}/molecules")
    async def insert_session_molecule(sid: str, payload: InsertMoleculePayload) -> Dict[str, Any]:
        """Insert a neutral molecule at the next available integration boundary.

        Positions, masses, Lennard-Jones parameters and velocities use the
        session's units. Each bond has two local zero-based indices and a rest
        length. Omitted velocities are zero. The response reports the change in
        total energy from this edit. Drift and scrub history restart at the
        current simulation step.
        """
        record = _require_session(manager, sid)
        try:
            return await asyncio.to_thread(
                manager.insert_molecule,
                record,
                positions=payload.positions,
                masses=payload.masses,
                atomic_numbers=payload.atomic_numbers,
                sigma=payload.sigma,
                epsilon=payload.epsilon,
                bonds=payload.bonds,
                velocities=payload.velocities,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.post("/api/sessions/{sid}/relax")
    async def relax_session(sid: str, payload: Optional[RelaxPayload] = None) -> Dict[str, Any]:
        record = _require_session(manager, sid)
        _require_generic_model(record.session, "Soft-core relaxation")
        p = payload or RelaxPayload()
        report = record.session.relax_clashes(
            max_steps=p.max_steps,
            max_force_cap=p.max_force_cap,
            alpha_sc=p.alpha_sc,
            lam=p.lam,
        )
        metrics = record.session.get_metrics()
        metrics["session_id"] = sid
        manager.push_current_frame(record, metrics=metrics, reversed_step=False)
        return {"session_id": sid, "relaxation": report, "metrics": metrics}

    @application.post("/api/sessions/{sid}/minimize")
    async def minimize_authored_session(sid: str, payload: Optional[AuthoredMinimizePayload] = None) -> Dict[str, Any]:
        """Minimize the exact authored force field at a serialized integration boundary."""
        record = _require_session(manager, sid)
        options = payload or AuthoredMinimizePayload()

        def run():
            with record.lock:
                if record.stop_event.is_set():
                    raise HTTPException(status_code=409, detail="Simulation session is closing")
                if getattr(record.session, "authored_model", None) is None:
                    raise HTTPException(status_code=409, detail="Exact minimization requires an authored AMBER session")
                try:
                    result = record.session.minimize_authored(options.tolerance_kj_mol_nm, options.max_iterations)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                result["metrics"]["session_id"] = sid
                try:
                    manager.push_current_frame(record, metrics=result["metrics"])
                except Exception as exc:
                    record.last_error = str(exc) or repr(exc)
                return result

        return await asyncio.to_thread(run)

    @application.post("/api/sessions/{sid}/multiscale")
    async def set_session_multiscale(sid: str, payload: MultiscalePayload) -> Dict[str, Any]:
        record = _require_session(manager, sid)
        _require_generic_model(record.session, "Multiscale dynamics")
        if len(payload.center_ang) != 3:
            raise HTTPException(status_code=400, detail="center_ang must be a 3-element list [x, y, z]")
        summary = manager.set_focus_zone(
            record,
            center_ang=payload.center_ang,
            aa_radius_ang=payload.aa_radius_ang,
            cg_radius_ang=payload.cg_radius_ang,
        )
        metrics = record.session.get_metrics()
        metrics["session_id"] = sid
        return {"session_id": sid, "multiscale": summary, "metrics": metrics}

    @application.post("/api/sessions/{sid}/scale-system")
    async def scale_session_system(sid: str, payload: ScaleSystemPayload) -> Dict[str, Any]:
        """Replicate/scale the active molecule, protein, MOF, or crystal into an (nx x ny x nz) supercell."""
        record = _require_session(manager, sid)
        base_sim = record.session
        _require_generic_model(base_sim, "Supercell replication")
        nx, ny, nz = int(payload.nx), int(payload.ny), int(payload.nz)
        n_copies = nx * ny * nz

        with base_sim._lock:
            if hasattr(base_sim, "positions_nm") and isinstance(base_sim, TryteTileFullAtomSession):
                base_pos = base_sim.positions_nm.astype(np.float64).copy()
                base_names = list(base_sim.names)
                base_q = base_sim.charges.astype(np.float64).copy()
                base_bonds = list(base_sim.bonds)
            else:
                act = np.asarray(base_sim.active_mask, dtype=bool)
                base_pos = np.asarray(base_sim.positions[act], dtype=np.float64).copy()
                act_idx = np.flatnonzero(act)
                base_names = [base_sim.names[int(i)] for i in act_idx]
                base_q = np.asarray(base_sim.charges[act], dtype=np.float64).copy() if hasattr(base_sim, "charges") else np.zeros(base_pos.shape[0], dtype=np.float64)
                inv_act = {int(old): new for new, old in enumerate(act_idx)}
                base_bonds = [
                    (inv_act[int(i)], inv_act[int(j)])
                    for i, j in getattr(base_sim, "bonds", [])
                    if int(i) in inv_act and int(j) in inv_act
                ]
            base_box = np.asarray(base_sim.box_H, dtype=np.float64).copy()
            base_meta = dict(getattr(base_sim, "structure_metadata", None) or {})
            base_mode = str(getattr(base_sim, "mode", "metal_verlet"))
            base_dt = float(getattr(base_sim, "dt", 0.002))
            base_temp = float(getattr(base_sim, "temperature", 300.0))

        n_base = int(base_pos.shape[0])
        if n_base == 0:
            raise HTTPException(status_code=400, detail="Cannot scale an empty session")
        total_atoms = n_base * n_copies
        if total_atoms > 5_000_000:
            raise HTTPException(
                status_code=400,
                detail=f"Scaled system ({total_atoms:,} atoms) exceeds 5,000,000 interactive supercell cap",
            )

        is_crystal = bool(base_meta.get("crystallographic"))
        if is_crystal:
            vec_a = base_box[:, 0]
            vec_b = base_box[:, 1]
            vec_c = base_box[:, 2]
        else:
            span = np.ptp(base_pos, axis=0)
            pad = 0.6  # 6 A buffer between replicated non-periodic molecules
            vec_a = np.array([max(float(span[0]) + pad, 1.5), 0.0, 0.0], dtype=np.float64)
            vec_b = np.array([0.0, max(float(span[1]) + pad, 1.5), 0.0], dtype=np.float64)
            vec_c = np.array([0.0, 0.0, max(float(span[2]) + pad, 1.5)], dtype=np.float64)

        # Vectorized 3D lattice replication
        grid_shifts = np.array(
            [
                ix * vec_a + iy * vec_b + iz * vec_c
                for ix in range(nx)
                for iy in range(ny)
                for iz in range(nz)
            ],
            dtype=np.float64,
        )  # (n_copies, 3)
        scaled_pos = (base_pos[None, :, :] + grid_shifts[:, None, :]).reshape((total_atoms, 3))
        scaled_names = base_names * n_copies
        scaled_q = np.tile(base_q, n_copies)

        scaled_box_lengths = (
            float(np.linalg.norm(vec_a) * nx),
            float(np.linalg.norm(vec_b) * ny),
            float(np.linalg.norm(vec_c) * nz),
        )
        scaled_bonds: List[Tuple[int, int]] = []
        if is_crystal and total_atoms <= 16_000:
            scaled_bonds = _infer_bonds_pbc(
                scaled_pos,
                scaled_names,
                box_nm=np.array(scaled_box_lengths, dtype=np.float64),
                max_atoms=16_000,
            )
        if not scaled_bonds and base_bonds and total_atoms <= 150_000:
            for c_idx in range(n_copies):
                off = c_idx * n_base
                scaled_bonds.extend((i + off, j + off) for i, j in base_bonds)
        base_title = str(base_meta.get("title") or "Scaled System")
        scaled_title = f"{base_title} ({nx}x{ny}x{nz})"
        scaled_meta = {
            "title": scaled_title,
            "format": base_meta.get("format", "supercell"),
            "num_atoms": total_atoms,
            "num_bonds": len(scaled_bonds),
            "crystallographic": is_crystal,
            "supercell": [nx, ny, nz],
            "box_ang": [round(v * 10.0, 4) for v in scaled_box_lengths],
        }

        mode_sel = str(payload.storage_mode or ("tryte-all-atom" if total_atoms > 8_000 else "auto")).strip().lower()
        if mode_sel in ("tryte-all-atom", "full") or (mode_sel == "auto" and total_atoms > 8_000):
            charges_f32 = scaled_q.astype(np.float32) if np.any(scaled_q != 0.0) else None
            new_sim: Any = TryteTileFullAtomSession(
                positions_nm=scaled_pos.astype(np.float32),
                atomic_numbers=scaled_names,
                charges=charges_f32,
                bonds=scaled_bonds,
                box_nm=scaled_box_lengths,
                mode=base_mode,
                dt=base_dt,
                temperature=base_temp,
                structure_metadata=scaled_meta,
            )
        else:
            from biology_mm import AtomicSystem
            masses_arr = np.array([_ELEMENT_MASSES.get(nm.strip().capitalize(), 12.011) for nm in scaled_names], dtype=np.float64)
            sys_scaled = AtomicSystem(
                positions=scaled_pos,
                masses=masses_arr,
                charges=scaled_q,
                names=scaled_names,
                box_lengths=scaled_box_lengths,
                bonds=scaled_bonds,
                units="md",
            )
            new_sim = SimulationSession(
                sys_scaled,
                mode=base_mode,
                dt=base_dt,
                temperature=base_temp,
                rcut=min(1.0, 0.45 * min(scaled_box_lengths)),
                alpha_dsf=0.25 if np.any(scaled_q != 0.0) else 0.0,
                structure_metadata=scaled_meta,
            )

        minimization = new_sim.minimize()
        new_rec = manager.register_session(
            new_sim,
            default_channel="force-magnitude",
            default_palette="plasma",
        )
        metrics = new_sim.get_metrics()
        metrics["session_id"] = new_rec.session_id
        return {
            "session_id": new_rec.session_id,
            "title": scaled_title,
            "num_atoms": total_atoms,
            "num_bonds": len(scaled_bonds),
            "scale_factor": [nx, ny, nz],
            "storage_mode": metrics.get("storage_mode", "tryte-all-atom"),
            "minimization": minimization,
            "metrics": metrics,
        }


    @application.post("/api/sessions/{sid}/steer-atom")
    async def steer_session_atom(sid: str, payload: SteerAtomPayload) -> Dict[str, Any]:
        record = _require_session(manager, sid)
        _require_generic_model(record.session, "Atom steering")
        if payload.target_ang is not None and len(payload.target_ang) != 3:
            raise HTTPException(status_code=400, detail="target_ang must be a 3-element list [x, y, z]")
        try:
            smd = record.session.steer_atom(
                atom_index=payload.atom_index,
                target_ang=payload.target_ang,
                k_spring=payload.k_spring,
            )
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        metrics = record.session.get_metrics()
        metrics["session_id"] = sid
        manager.push_current_frame(record, metrics=metrics, reversed_step=False)
        return {"session_id": sid, "smd": smd, "metrics": metrics}

    @application.post("/api/sessions/{sid}/custom-physics")
    async def apply_custom_physics(sid: str, payload: CustomPhysicsPayload) -> Dict[str, Any]:
        record = _require_session(manager, sid)
        _require_generic_model(record.session, "Custom force-model replacement")
        if not isinstance(record.session, SimulationSession):
            raise HTTPException(status_code=409, detail="Custom radial potentials require a float64-full Studio session")
        if payload.r_max <= payload.r_min:
            raise HTTPException(status_code=400, detail="r_max must be greater than r_min")
        try:
            evaluator = compile_safe_radial_expr(payload.potential_expr)
            r_grid = np.linspace(payload.r_min, payload.r_max, payload.n_points, dtype=np.float64)
            default_params = {
                "De": 480.0, "a": 21.0, "r0": 0.142, "eps": 0.997, "sig": 0.34,
                "A": 100.0, "kappa": 2.0, "q1": 1.0, "q2": -1.0, "lambda_": 1.0,
                "k": 1000.0, "C6": 0.002, "C12": 1e-6, "alpha": 12.0, "beta": 6.0,
            }
            params = {**default_params, **(payload.params or {})}
            u_grid = evaluator(r_grid, params)
            if not np.all(np.isfinite(u_grid)):
                raise ValueError("Potential expression produced non-finite values over [r_min, r_max]")
            spline = CubicSplineRadialTable(r_grid, u_grid, mode="lfs")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid custom potential: {exc}") from exc

        sim = record.session
        with sim._lock:
            if sim.mode == "nanopore_gcmc_nemd" or sim.capacity != sim.n_real or not sim.active_mask.all():
                raise HTTPException(status_code=409, detail="Custom radial potentials require a fixed active atom set")
            sim.custom_expr = payload.potential_expr
            sim.custom_params = params
            sim._custom_spline = spline
            sim.mode = "custom_spline"
            sim.rcut = float(payload.r_max)
            sim.temperature = float(payload.temperature)
            sim.efield_z = float(payload.efield_z)
            sim.gcmc_mu = float(payload.gcmc_mu)
            sim.strain_rate = float(payload.strain_rate)
            if payload.dt is not None:
                sim.dt = float(payload.dt)
            sim._evaluate_state()

        metrics = sim.get_metrics()
        metrics["session_id"] = sid
        manager.push_current_frame(record, metrics=metrics, reversed_step=False)
        potential_vals, du_vals = spline.eval_array(r_grid)
        return {
            "ok": True,
            "metrics": metrics,
            "r_grid": r_grid.tolist(),
            "u_grid": potential_vals.tolist(),
            "force_grid": (-du_vals).tolist(),
        }

    @application.get("/api/sessions/{sid}/atom/{idx}")
    async def inspect_atom(sid: str, idx: int) -> Dict[str, Any]:
        record = _require_session(manager, sid)
        try:
            return record.session.inspect_atom(idx)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.get("/api/sessions/{sid}/structure.cif")
    async def get_structure_cif(
        sid: str,
        channel: Optional[str] = Query(None),
    ) -> Response:
        record = _require_session(manager, sid)
        if channel == "atomic-stress":
            _require_generic_model(record.session, "Atomic stress")
        cif_text = build_mmcif_from_session(record.session, channel=channel or record.active_channel)
        return Response(
            content=cif_text,
            media_type="chemical/x-cif",
            headers={"Content-Disposition": f'attachment; filename="{sid}.cif"'},
        )

    def _extract_trajectory_frames(sim: Any) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, float, List[str]]:
        """Extract recorded trajectory frames across Standard, CompactSymmetry, and TryteTile sessions."""
        with sim._lock:
            n_real = int(getattr(sim, "n_real", 0))
            dt_ps = float(getattr(sim, "dt", 0.002))
            to_nm = float(getattr(sim, "coord_to_ang", 10.0)) * 0.1
            default_box = getattr(sim, "box_H", None)
            authored = getattr(sim, "authored_model", None)
            export_periodic_box = authored is None or authored.periodic
            raw_names = getattr(sim, "atom_names", None)
            history = getattr(sim, "_history", None)

            if history and len(history) > 0:
                snaps = list(history.values())
                frame_list: List[np.ndarray] = []
                box_list: List[np.ndarray] = []
                step_list: List[int] = []
                time_list: List[float] = []
                for s in snaps:
                    if hasattr(s, "positions") and s.positions is not None:
                        arr = np.asarray(s.positions[:n_real] if n_real > 0 else s.positions, dtype=np.float64)
                    elif hasattr(s, "positions_f32") and s.positions_f32 is not None:
                        arr = np.asarray(s.positions_f32, dtype=np.float64)
                    else:
                        continue
                    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
                        continue
                    frame_list.append(arr * to_nm)
                    if export_periodic_box:
                        b = getattr(s, "box_H", None)
                        if b is None:
                            b = default_box
                        box_list.append(np.asarray(b, dtype=np.float64) * to_nm if b is not None else np.zeros((3, 3), dtype=np.float64))
                    step_list.append(int(getattr(s, "step", 0)))
                    time_list.append(float(getattr(s, "time_ps", 0.0)))

                if frame_list:
                    # Keep frames matching the latest active atom count (handles dynamic Focus Zone resizing)
                    target_n = frame_list[-1].shape[0]
                    keep_idx = [i for i, f in enumerate(frame_list) if f.shape[0] == target_n]
                    frames = np.stack([frame_list[i] for i in keep_idx], axis=0)
                    boxes_raw = [box_list[i] for i in keep_idx] if export_periodic_box else []
                    boxes = np.stack(boxes_raw, axis=0) if any(np.linalg.norm(b) > 0 for b in boxes_raw) else None
                    steps = np.asarray([step_list[i] for i in keep_idx], dtype=np.int64)
                    times = np.asarray([time_list[i] for i in keep_idx], dtype=np.float64)
                    if raw_names is not None and len(raw_names) >= target_n:
                        elems = [str(x) for x in raw_names[:target_n]]
                    else:
                        elems = ["C"] * target_n
                    return frames, boxes, steps, times, dt_ps, elems

            # Fallback for sessions without recorded history snapshots
            if hasattr(sim, "get_positions_ang"):
                pos_nm = np.asarray(sim.get_positions_ang(), dtype=np.float64) * 0.1
            elif hasattr(sim, "positions"):
                pos_nm = np.asarray(sim.positions[:n_real] if n_real > 0 else sim.positions, dtype=np.float64) * to_nm
            elif hasattr(sim, "_positions_f32"):
                pos_nm = np.asarray(sim._positions_f32, dtype=np.float64) * to_nm
            else:
                raise HTTPException(status_code=400, detail="Session does not expose atomic coordinates for trajectory export")
            box_arr = None
            if export_periodic_box and default_box is not None:
                box_arr = np.asarray(default_box, dtype=np.float64)[np.newaxis, :, :] * to_nm
            step_i = int(getattr(sim, "step_count", 0))
            time_i = float(getattr(sim, "time_ps", step_i * dt_ps))
            target_n = pos_nm.shape[0]
            elems = [str(x) for x in raw_names[:target_n]] if (raw_names is not None and len(raw_names) >= target_n) else ["C"] * target_n
            return (
                pos_nm[np.newaxis, :, :],
                box_arr,
                np.asarray([step_i], dtype=np.int64),
                np.asarray([time_i], dtype=np.float64),
                dt_ps,
                elems,
            )

    @application.get("/api/sessions/{sid}/export/dcd")
    async def get_export_dcd(sid: str) -> Response:
        record = _require_session(manager, sid)
        frames, boxes, _steps, _times, dt_ps, _elems = _extract_trajectory_frames(record.session)
        buf = io.BytesIO()
        write_dcd(buf, frames, boxes=boxes, dt_ps=dt_ps, units="nm")
        return Response(
            content=buf.getvalue(),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="biology-mm-{sid}.dcd"'},
        )

    @application.get("/api/sessions/{sid}/export/xtc")
    async def get_export_xtc(sid: str, precision: float = Query(1000.0, gt=1.0, le=100000.0)) -> Response:
        record = _require_session(manager, sid)
        frames, boxes, steps, times, dt_ps, _elems = _extract_trajectory_frames(record.session)
        buf = io.BytesIO()
        write_xtc(buf, frames, boxes=boxes, steps=steps, times_ps=times, dt_ps=dt_ps, precision=precision, units="nm")
        return Response(
            content=buf.getvalue(),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="biology-mm-{sid}.xtc"'},
        )

    @application.get("/api/sessions/{sid}/export/pdb")
    async def get_export_pdb(sid: str) -> Response:
        record = _require_session(manager, sid)
        sim = record.session
        with sim._lock:
            if int(getattr(sim, "n_real", 0)) > 99999:
                raise HTTPException(status_code=422, detail="PDB export supports up to 99999 atoms")
            frames, boxes, _steps, _times, _dt_ps, elems = _extract_trajectory_frames(sim)
            n = len(frames[0])
            atomic_numbers = getattr(sim, "atomic_numbers", ())
            if len(atomic_numbers) >= n:
                symbols = {number: symbol for symbol, number in ELEMENT_Z.items() if symbol != "X"}
                elems = [symbols.get(int(number), "") for number in atomic_numbers[:n]]
            metadata = getattr(sim, "structure_metadata", None) or {}
            box0 = None if boxes is None else boxes[0]
            try:
                pdb_text = write_pdb_topology(
                    frames[0],
                    elements=elems,
                    atom_names=metadata.get("atom_names"),
                    residue_names=metadata.get("res_names"),
                    residue_ids=metadata.get("seq_id"),
                    chain_ids=metadata.get("chain_ids"),
                    record_types=metadata.get("group_pdb"),
                    bonds=[(i, j) for i, j in getattr(sim, "bonds", ()) if i < n and j < n],
                    box=box0,
                    units="nm",
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        return Response(
            content=pdb_text,
            media_type="chemical/x-pdb",
            headers={"Content-Disposition": f'attachment; filename="biology-mm-{sid}.pdb"'},
        )

    @application.get("/api/native-viewers")
    async def native_viewer_status(request: Request) -> Dict[str, Any]:
        native_viewers.local_origin(request)
        result = {}
        for viewer, name in native_viewers.VIEWER_NAMES.items():
            available = native_viewers.find_viewer(viewer) is not None
            message = f"{name} is available locally." if available else f"{name} was not found on the Studio machine. You can download a replay script."
            result[viewer] = {"available": available, "message": message}
        return result

    @application.post("/api/sessions/{sid}/native-viewers/{viewer}")
    async def launch_native_viewer(
        request: Request, sid: str, viewer: native_viewers.Viewer, payload: NativeViewerLaunch,
    ) -> Dict[str, str]:
        origin = native_viewers.local_origin(request)
        _require_session(manager, sid)
        executable = native_viewers.find_viewer(viewer)
        name = native_viewers.VIEWER_NAMES[viewer]
        if executable is None:
            raise HTTPException(status_code=424, detail=f"{name} was not found on the Studio machine. Download a replay script instead.")
        try:
            native_viewers.launch_viewer(executable, viewer, native_viewers.viewer_script(origin, sid, viewer, payload.mode))
        except OSError as exc:
            raise HTTPException(status_code=503, detail=f"Studio could not start {name}.") from exc
        return {"message": f"Started {name}. The viewer will request a {payload.mode} snapshot from Studio."}

    @application.get("/api/sessions/{sid}/native-viewers/{viewer}/script")
    async def download_native_viewer_script(
        request: Request, sid: str, viewer: native_viewers.Viewer, mode: native_viewers.ViewerMode = Query("structure"),
    ) -> Response:
        origin = native_viewers.local_origin(request)
        _require_session(manager, sid)
        return PlainTextResponse(
            native_viewers.viewer_script(origin, sid, viewer, mode),
            headers={"Content-Disposition": f'attachment; filename="biology-mm-{viewer}.py"', "Cache-Control": "no-store"},
        )

    @application.get("/api/sessions/{sid}/native-viewers/snapshot")
    async def download_native_viewer_snapshot(
        request: Request, sid: str, mode: native_viewers.ViewerMode = Query("structure"),
    ) -> Response:
        native_viewers.local_origin(request)
        session = _require_session(manager, sid).session
        with session._lock:
            if mode == "structure":
                exports = {"structure.cif": (await get_structure_cif(sid, channel=None)).body}
            else:
                exports = {
                    "topology.pdb": (await get_export_pdb(sid)).body,
                    "trajectory.dcd": (await get_export_dcd(sid)).body,
                }
        bundle = io.BytesIO()
        with ZipFile(bundle, mode="w") as archive:
            for filename, data in exports.items():
                archive.writestr(filename, data)
        return Response(
            bundle.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="biology-mm-{mode}.zip"', "Cache-Control": "no-store"},
        )

    @application.post("/api/sessions/{sid}/enhanced-sampling")
    async def configure_enhanced_sampling(sid: str, payload: EnhancedSamplingPayload) -> Dict[str, Any]:
        record = _require_session(manager, sid)
        sim = record.session
        _require_generic_model(sim, "Enhanced sampling")
        with record.lock, sim._lock:
            options = {}
            if payload.use_topology_bonds:
                if (
                    not isinstance(sim, SimulationSession) or sim.system.units != "md"
                    or sim.mode == "nanopore_gcmc_nemd" or sim.capacity != sim.n_real or not sim.active_mask.all()
                ):
                    raise HTTPException(status_code=409, detail="Connected restraints require a fixed-topology float64 MD session")
                options = {"bonds": sim.bonds, "masses": sim.masses[: sim.n_real]}
            try:
                suite = PLUMEDParser.from_text(
                    payload.plumed_text,
                    one_based=payload.one_based,
                    temperature_K=payload.temperature_K,
                    **options,
                )
                if isinstance(sim, SimulationSession) and sim.system.units == "md":
                    positions = sim.positions[: sim.n_real]
                    box = sim.box_H.T
                    step, time = sim.step_count, sim.sim_time_ps
                else:
                    frames, boxes, steps, times, _dt_ps, _elems = _extract_trajectory_frames(sim)
                    positions = frames[-1]
                    box = None if boxes is None else boxes[-1].T
                    step, time = steps[-1], times[-1]
                bias_e, bias_f, obs = suite.evaluate(
                    positions, box_nm=box, step=int(step), time_ps=float(time), record=True,
                    validate_geometry=payload.use_topology_bonds,
                )
            except (ValueError, IndexError) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid PLUMED-style enhanced sampling config: {exc}") from exc
            was_connected = getattr(sim, "_enhanced_sampling_topology", False)
            sim._enhanced_sampling = suite
            sim._enhanced_sampling_topology = payload.use_topology_bonds
            if payload.use_topology_bonds or was_connected:
                sim._evaluate_state(connected_bias=(bias_e, bias_f))
                sim._initial_total_energy = sim.potential_energy + sim.kinetic_energy
                sim._history.clear()
                sim._history_ram_bytes = 0
                sim._record_history()
                record.force_keyframe = True
                try:
                    manager.push_current_frame(record)
                except Exception as exc:
                    record.last_error = str(exc) or repr(exc)
        max_bias_f = float(np.max(np.linalg.norm(bias_f, axis=1))) if bias_f.size > 0 else 0.0
        return {
            "ok": True,
            "session_id": sid,
            "n_cvs": len(suite.cvs),
            "n_biases": len(suite.biases),
            "bias_energy_kj_mol": bias_e,
            "max_bias_force_kj_mol_nm": max_bias_f,
            "observables": obs,
        }

    @application.post("/api/sessions/{sid}/physics-params")
    async def update_physics_params(sid: str, payload: PhysicsParamsPayload) -> Dict[str, Any]:
        record = _require_session(manager, sid)
        sim = record.session
        force_changes = (
            payload.rcut, payload.efield_z, payload.gcmc_mu, payload.strain_rate,
            payload.sigma_scale, payload.epsilon_scale, payload.charge_scale,
        )
        if any(value is not None for value in force_changes):
            _require_generic_model(sim, "Force parameter editing")
        authored = getattr(sim, "authored_model", None) is not None
        updated: Dict[str, Any] = {}
        needs_rebuild = False
        with sim._lock:
            if payload.temperature is not None:
                if authored:
                    sim.steer(temperature=payload.temperature)
                else:
                    sim.temperature = float(payload.temperature)
                updated["temperature"] = sim.temperature
            if payload.dt is not None:
                sim.dt = float(payload.dt)
                updated["dt"] = sim.dt
            if payload.rcut is not None and hasattr(sim, "rcut"):
                sim.rcut = float(payload.rcut)
                updated["rcut"] = sim.rcut
                needs_rebuild = True
            if payload.efield_z is not None and hasattr(sim, "efield_z"):
                sim.efield_z = float(payload.efield_z)
                updated["efield_z"] = sim.efield_z
            if payload.gcmc_mu is not None and hasattr(sim, "gcmc_mu"):
                sim.gcmc_mu = float(payload.gcmc_mu)
                updated["gcmc_mu"] = sim.gcmc_mu
            if payload.strain_rate is not None and hasattr(sim, "strain_rate"):
                sim.strain_rate = float(payload.strain_rate)
                updated["strain_rate"] = sim.strain_rate
            if payload.sigma_scale is not None and hasattr(sim, "sigma"):
                sim.sigma = np.asarray(sim.sigma, dtype=np.float64) * float(payload.sigma_scale)
                updated["sigma_scale"] = float(payload.sigma_scale)
                needs_rebuild = True
            if payload.epsilon_scale is not None and hasattr(sim, "epsilon"):
                sim.epsilon = np.asarray(sim.epsilon, dtype=np.float64) * float(payload.epsilon_scale)
                updated["epsilon_scale"] = float(payload.epsilon_scale)
                needs_rebuild = True
            if payload.charge_scale is not None and hasattr(sim, "charges"):
                sim.charges = np.asarray(sim.charges, dtype=np.float64) * float(payload.charge_scale)
                updated["charge_scale"] = float(payload.charge_scale)
                needs_rebuild = True
            if needs_rebuild and hasattr(sim, "_init_backend_resources"):
                sim._init_backend_resources()
            if hasattr(sim, "_evaluate_state"):
                sim._evaluate_state()
        if not authored and payload.temperature is not None and hasattr(sim, "steer"):
            sim.steer(temperature=payload.temperature)
        metrics = sim.get_metrics()
        metrics["session_id"] = sid
        manager.push_current_frame(record, metrics=metrics, reversed_step=False)
        return {"ok": True, "updated": updated, "metrics": metrics}

    @application.get("/api/sessions/{sid}/export/mvsj")
    async def get_export_mvsj(
        sid: str,
        channel: Optional[str] = Query(None),
        palette: Optional[str] = Query(None),
    ) -> JSONResponse:
        if not _HAS_MVS_EXPORTER or export_mvsj is None:
            raise HTTPException(status_code=501, detail="MolViewSpec export unavailable: 'molviewspec' is not installed")
        record = _require_session(manager, sid)
        ch = channel or record.active_channel
        pal = palette or record.palette
        try:
            mvsj_dict = export_mvsj(
                record.session,
                channel=ch,
                palette=pal,
                title=f"Biology-MM-Studio ({sid})",
                cif_url=f"/api/sessions/{sid}/structure.cif",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return JSONResponse(content=mvsj_dict)

    @application.get("/api/sessions/{sid}/export/mvsx")
    async def get_export_mvsx(
        sid: str,
        channel: Optional[str] = Query(None),
        palette: Optional[str] = Query(None),
    ) -> Response:
        if not _HAS_MVS_EXPORTER or export_mvsx_bytes is None:
            raise HTTPException(status_code=501, detail="MolViewSpec export unavailable: 'molviewspec' is not installed")
        record = _require_session(manager, sid)
        ch = channel or record.active_channel
        pal = palette or record.palette
        try:
            data = export_mvsx_bytes(
                record.session,
                channel=ch,
                palette=pal,
                title=f"Biology-MM-Studio ({sid})",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="biology-mm-{sid}.mvsx"'},
        )

    @application.post("/api/code/run")
    async def run_code(payload: CodeRunPayload) -> Dict[str, Any]:
        active_sys = None
        active_meta = None
        current_session = None
        if payload.session_id:
            rec_curr = manager.get_session(payload.session_id)
            if rec_curr is not None:
                current_session = rec_curr.session
                active_sys = getattr(current_session, "system", None)
                active_meta = getattr(current_session, "structure_metadata", None)
        if payload.active_structure is not None:
            parsed_sys, parsed_meta = _build_system_from_structure_payload(payload.active_structure)
            if active_sys is None:
                active_sys = parsed_sys
            if active_meta is None:
                active_meta = parsed_meta

        result, sim = execute_user_code(
            payload.code,
            timeout_s=payload.timeout_s,
            active_structure=active_sys,
            active_structure_metadata=active_meta,
            current_session=current_session,
        )
        if sim is not None:
            if sim.structure_metadata is None and active_meta is not None and active_sys is not None and sim.n_real == active_sys.n_atoms:
                sim.structure_metadata = dict(active_meta)
            record = manager.register_session(sim)
            result["session_id"] = record.session_id
            if result.get("metrics") is not None:
                result["metrics"]["session_id"] = record.session_id
        return result

    @application.websocket("/ws/stream/{sid}")
    async def ws_stream(websocket: WebSocket, sid: str) -> None:
        await manager.handle_websocket(websocket, sid)

    @application.post("/api/sessions/alphafold/{uniprot_id}")
    async def create_session_from_alphafold(
        uniprot_id: str,
        mode: str = "metal_verlet",
        temperature: float = 300.0,
        dt: float = 0.002,
        storage_mode: str = "auto",
        apply_plddt_restraints: bool = True,
        k_high: float = 250.0,
        implicit_solvent: str = "obc2",
    ) -> Dict[str, Any]:
        """Fetch an AlphaFold DB structure + PAE JSON by UniProt ID and start a confidence-guided simulation."""
        mode_sel = str(storage_mode or "auto").strip().lower()
        if mode_sel not in ("auto", "tryte-all-atom", "float64-full", "full"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid storage_mode '{storage_mode}'; expected 'auto', 'tryte-all-atom', or 'float64-full'",
            )
        try:
            entry = fetch_alphafold_entry(uniprot_id)
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=502, detail=str(e))

        raw_bytes = entry.structure_text.encode("utf-8")
        try:
            sys, meta = load_structure_from_bytes(raw_bytes, entry.filename)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse AlphaFold structure '{entry.filename}': {e}")

        conf = parse_alphafold_plddt_any(entry.structure_text, fmt=entry.structure_format)
        guided = compute_confidence_guided_setup(
            sys.positions,
            conf,
            pae_matrix=entry.pae_matrix,
            k_high=float(k_high),
        )
        meta["title"] = f"{entry.entry_id} ({entry.gene})" if entry.gene else entry.entry_id
        meta["alphafold"] = {
            "uniprot_id": entry.uniprot_id,
            "entry_id": entry.entry_id,
            "gene": entry.gene,
            "organism": entry.organism,
            "source_url": entry.source_url,
            "pae_url": entry.pae_url,
            "guided_setup": guided.to_dict(),
        }

        if mode_sel in ("tryte-all-atom", "full") or (mode_sel == "auto" and sys.n_atoms > 50_000):
            charges_f32 = sys.charges.astype(np.float32) if np.any(sys.charges != 0.0) else None
            sim: Any = TryteTileFullAtomSession(
                positions_nm=sys.positions.astype(np.float32),
                atomic_numbers=sys.names,
                charges=charges_f32,
                bonds=sys.bonds,
                box_nm=sys.box_lengths,
                mode=mode,
                dt=dt,
                temperature=temperature,
                focus_center_ang=guided.focus_center_ang,
                aa_radius_ang=guided.aa_radius_ang,
                cg_radius_ang=guided.cg_radius_ang,
                structure_metadata=meta,
                implicit_solvent=implicit_solvent,
            )
        else:
            sim = SimulationSession(
                sys,
                mode=mode,
                dt=dt,
                temperature=temperature,
                rcut=1.0,
                alpha_dsf=0.25 if np.any(sys.charges != 0.0) else 0.0,
                structure_metadata=meta,
            )

        minimization = sim.minimize()
        restraint_report = None
        if apply_plddt_restraints and hasattr(sim, "set_plddt_restraints"):
            try:
                restraint_report = sim.set_plddt_restraints(guided.restraint_k_per_atom)
            except Exception:
                restraint_report = None

        record = manager.register_session(
            sim,
            default_channel="force-magnitude",
            default_palette="plasma",
        )
        metrics = sim.get_metrics()
        metrics["session_id"] = record.session_id
        return {
            "session_id": record.session_id,
            "title": meta["title"],
            "uniprot_id": entry.uniprot_id,
            "entry_id": entry.entry_id,
            "num_atoms": int(sys.n_atoms),
            "num_bonds": int(len(sys.bonds)),
            "storage_mode": metrics.get("storage_mode", "float64-full"),
            "minimization": minimization,
            "alphafold_setup": guided.to_dict(),
            "restraints": restraint_report,
            "metrics": metrics,
        }

    @application.get("/api/sessions/{sid}/alphafold-analysis")
    async def get_session_alphafold_analysis(sid: str) -> Dict[str, Any]:
        """Return AlphaFold pLDDT / PAE domain & Focus Zone analysis if present on the session."""
        record = _require_session(manager, sid)
        meta = getattr(record.session, "structure_metadata", None) or {}
        af_info = meta.get("alphafold")
        return {
            "session_id": sid,
            "has_alphafold": bool(af_info),
            "alphafold": af_info,
        }

    @application.post("/api/sessions/{sid}/solvent")
    async def configure_session_solvent(sid: str, model: str = "obc2", salt_molar: float = 0.15) -> Dict[str, Any]:
        """Toggle OBC2 GBSA implicit solvent on an active simulation session."""
        record = _require_session(manager, sid)
        _require_generic_model(record.session, "Implicit solvent")
        if hasattr(record.session, "enable_implicit_solvent"):
            return record.session.enable_implicit_solvent(model=model, salt_molar=salt_molar)
        return {"implicit_solvent": "none", "active": False, "salt_molar": float(salt_molar)}

    @application.post("/api/sessions/{sid}/hmr")
    async def configure_session_hmr(sid: str, enabled: bool = True, h_mass_amu: float = 3.0) -> Dict[str, Any]:
        """Enable or disable mass-conserving HMR (4 fs timestep) on an active session."""
        record = _require_session(manager, sid)
        _require_generic_model(record.session, "Hydrogen mass repartitioning")
        if hasattr(record.session, "enable_hmr"):
            return record.session.enable_hmr(enabled=enabled, h_mass_amu=h_mass_amu)
        return {"hmr_enabled": False, "dt_ps": float(getattr(record.session, "dt", 0.002))}

    @application.post("/api/sessions/{sid}/alchemical-eval")
    async def evaluate_session_alchemical(sid: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate Phase 5 Beutler soft-core alchemical energy & dU/dλ for a subset of atom indices."""
        from biology_mm.phase5_alchemical import AlchemicalNonbondedFactor, AlchemicalSchedule
        record = _require_session(manager, sid)
        sim = record.session
        _require_generic_model(sim, "Alchemical evaluation")
        atom_indices = [int(i) for i in payload.get("atom_indices", [])]
        lam = float(payload.get("lambda", 0.5))
        schedule_kind = str(payload.get("schedule", "staged_decouple"))
        pos = np.asarray(sim.positions, dtype=np.float64)
        n = int(pos.shape[0])
        mask = np.zeros(n, dtype=bool)
        for idx in atom_indices:
            if 0 <= idx < n:
                mask[idx] = True
        sig = np.full(n, 0.34, dtype=np.float64)
        eps = np.full(n, 0.50, dtype=np.float64)
        charges = np.asarray(getattr(sim, "charges", np.zeros(n)), dtype=np.float64)[:n]
        box_d = np.diag(np.asarray(sim.box_H, dtype=np.float64)) if hasattr(sim, "box_H") else None
        fac = AlchemicalNonbondedFactor(
            mask, sig, eps, charges=charges, box_diag_nm=box_d,
            schedule=AlchemicalSchedule(schedule_kind),
        )
        res = fac.evaluate(pos, lam=lam)
        return {
            "session_id": sid,
            "lambda": lam,
            "schedule": schedule_kind,
            "n_alchemical_atoms": int(np.sum(mask)),
            "energy_kj_mol": float(res["energy_kj_mol"]),
            "energy_lj_kj_mol": float(res["energy_lj_kj_mol"]),
            "energy_elec_kj_mol": float(res["energy_elec_kj_mol"]),
            "dU_dlam_lj": float(res["dU_dlam_lj"]),
            "dU_dlam_elec": float(res["dU_dlam_elec"]),
            "dU_dlam": float(res["dU_dlam"]),
        }

    command_bus = TriumCommandBus()

    def _handle_run(cmd: TriumCommand, sim: Any) -> Dict[str, Any]:
        n_steps = int(cmd.args[0]) if cmd.args else int(cmd.kwargs.get("steps", 10))
        return sim.step(max(1, min(n_steps, 5000)))

    def _handle_steer(cmd: TriumCommand, sim: Any) -> Dict[str, Any]:
        return sim.steer(
            temperature=cmd.kwargs.get("temp", cmd.kwargs.get("temperature")),
            efield_z=cmd.kwargs.get("efield_z"),
            gcmc_mu=cmd.kwargs.get("gcmc_mu"),
            strain_rate=cmd.kwargs.get("strain_rate"),
            active_channel=cmd.kwargs.get("channel"),
        )

    def _handle_refine(cmd: TriumCommand, sim: Any) -> Dict[str, Any]:
        if hasattr(sim, "relax_clashes"):
            return sim.relax_clashes(max_steps=int(cmd.kwargs.get("steps", 40)))
        return sim.minimize()

    def _handle_factor(cmd: TriumCommand, sim: Any) -> Dict[str, Any]:
        solvent = cmd.kwargs.get("implicit_solvent")
        if solvent is not None:
            _require_generic_model(sim, "Implicit solvent")
            if hasattr(sim, "enable_implicit_solvent"):
                return sim.enable_implicit_solvent(str(solvent), salt_molar=float(cmd.kwargs.get("salt", 0.15)))
        return {"metrics": sim.get_metrics()}

    def _handle_export(cmd: TriumCommand, sim: Any) -> Dict[str, Any]:
        fmt = (cmd.args[0] if cmd.args else str(cmd.kwargs.get("format", "pdb"))).lower()
        return {"format": fmt, "ready": True}

    command_bus.register("run", _handle_run)
    command_bus.register("steer", _handle_steer)
    command_bus.register("refine", _handle_refine)
    command_bus.register("factor", _handle_factor)
    command_bus.register("export", _handle_export)

    @application.post("/api/command")
    async def execute_unified_command(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Phase 6.3 Unified Typed Command Bus endpoint (logs reproducible .trium script)."""
        sid = str(payload.get("session_id") or "")
        cmd_text = str(payload.get("command") or "").strip()
        if not cmd_text:
            raise HTTPException(status_code=400, detail="Missing 'command' string")
        rec = _require_session(manager, sid)
        try:
            return command_bus.dispatch(cmd_text, context=rec.session, session_id=sid)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except NotImplementedError as e:
            raise HTTPException(status_code=501, detail=str(e))

    @application.get("/api/sessions/{sid}/script.trium")
    async def get_session_trium_script(sid: str):
        """Download reproducible .trium command log for the session."""
        _require_session(manager, sid)
        return PlainTextResponse(
            content=command_bus.export_script(sid),
            media_type="text/plain",
            headers={"Content-Disposition": f'attachment; filename="biology-mm-{sid}.trium"'},
        )

    index_html = resolved_dist / "index.html"
    if index_html.is_file():
        application.mount("/", StaticFiles(directory=str(resolved_dist), html=True), name="studio-spa")

    return application


app = create_app()
