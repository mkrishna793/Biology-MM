"""Local desktop viewers for Studio snapshots."""

from __future__ import annotations

import ipaddress
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from typing import Literal
from urllib.parse import quote, urlsplit

from fastapi import HTTPException, Request

Viewer = Literal["pymol", "chimerax"]
ViewerMode = Literal["structure", "trajectory"]
VIEWER_NAMES: dict[Viewer, str] = {"pymol": "PyMOL", "chimerax": "UCSF ChimeraX"}
_APP_BUNDLES = {
    "pymol": (("PyMOL*.app", "PyMOL"), ("MacPyMOL.app", "MacPyMOL")),
    "chimerax": (("ChimeraX*.app", "ChimeraX"), ("UCSF ChimeraX*.app", "ChimeraX")),
}


def _is_loopback(host: str | None) -> bool:
    if host is None:
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _loopback_http_url(value: str):
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        return None
    if (
        url.scheme not in ("http", "https")
        or (url.hostname != "localhost" and not _is_loopback(url.hostname))
        or url.username is not None
        or url.path
        or url.query
        or url.fragment
        or port == 0
    ):
        return None
    return url


def local_origin(request: Request) -> str:
    """Accept loopback peers and loopback Host, with browser origin checks."""
    hosts = request.headers.getlist("host")
    host = _loopback_http_url(f"{request.url.scheme}://{hosts[0]}") if len(hosts) == 1 else None
    origins = request.headers.getlist("origin")
    origin = _loopback_http_url(origins[0]) if len(origins) == 1 else None
    fetch_site = request.headers.get("sec-fetch-site")
    forwarded = [
        address.strip()
        for header in request.headers.getlist("x-forwarded-for")
        for address in header.split(",")
    ]
    if (
        request.client is None
        or not _is_loopback(request.client.host)
        or host is None
        or fetch_site not in (None, "none", "same-origin")
        or "forwarded" in request.headers
        or any(not _is_loopback(peer) for peer in forwarded)
        # A same-origin browser request can arrive via the local Vite proxy with a rewritten Host.
        or (origins and (origin is None or (origin != host and fetch_site != "same-origin")))
    ):
        raise HTTPException(status_code=403, detail="Desktop viewers require a same-origin, loopback Studio request.")
    return f"{host.scheme}://{host.netloc}"


def find_viewer(viewer: Viewer) -> Path | None:
    """Find an allowlisted app on the server machine."""
    from_path = shutil.which(viewer)
    if from_path is not None:
        path = Path(from_path).resolve()
        if os.name != "nt" or path.suffix.lower() == ".exe":
            return path
    for root in (Path("/Applications"), Path.home() / "Applications"):
        for pattern, binary in _APP_BUNDLES[viewer]:
            for bundle in sorted(root.glob(pattern)):
                path = bundle / "Contents" / "MacOS" / binary
                if path.is_file() and os.access(path, os.X_OK):
                    return path.resolve()
    return None


def viewer_script(origin: str, sid: str, viewer: Viewer, mode: ViewerMode) -> str:
    snapshot = f"{origin}/api/sessions/{quote(sid, safe='')}/native-viewers/snapshot?mode={mode}"
    common = f'''# Run in {VIEWER_NAMES[viewer]} while the local Biology-MM Studio session is open.
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener
from zipfile import ZipFile

class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

with TemporaryDirectory(prefix="biology-mm-snapshot-") as directory:
    root = Path(directory)
    bundle = root / "snapshot.zip"
    opener = build_opener(ProxyHandler({{}}), NoRedirects())
    with opener.open({snapshot!r}, timeout=120) as response, bundle.open("wb") as output:
        copyfileobj(response, output)
    with ZipFile(bundle) as archive:
        for filename in {(("structure.cif",) if mode == "structure" else ("topology.pdb", "trajectory.dcd"))!r}:
            with archive.open(filename) as source, (root / filename).open("wb") as output:
                copyfileobj(source, output)
'''
    if viewer == "pymol" and mode == "structure":
        return common + '''    from pymol import cmd
    name = cmd.get_unused_name("biology_mm")
    cmd.load(str(root / "structure.cif"), name)
    cmd.orient(name)
'''
    if viewer == "pymol":
        return common + '''    from pymol import cmd
    name = cmd.get_unused_name("biology_mm")
    cmd.load(str(root / "topology.pdb"), name)
    cmd.load_traj(str(root / "trajectory.dcd"), name, state=1, image=0)
    cmd.orient(name)
    cmd.frame(1)
'''
    if mode == "structure":
        return common + '''    from chimerax.core.commands import StringArg, run
    run(session, "open " + StringArg.unparse(str(root / "structure.cif")))
'''
    return common + '''    from chimerax.core.commands import StringArg, run
    models = run(session, "open " + StringArg.unparse(str(root / "topology.pdb")))
    if len(models) != 1:
        raise ValueError("Expected one Biology-MM topology model")
    model_spec = "#" + models[0].id_string
    run(session, "open " + StringArg.unparse(str(root / "trajectory.dcd")) + " structureModel " + model_spec)
    run(session, "view " + model_spec)
'''


def launch_viewer(executable: Path, viewer: Viewer, script_source: str) -> None:
    folder = TemporaryDirectory(prefix="biology-mm-viewer-")
    script = Path(folder.name) / "open_snapshot.py"
    try:
        script.write_text(script_source, encoding="utf-8")
        flags = ["-r"] if viewer == "pymol" else []
        process = subprocess.Popen(
            [str(executable), *flags, str(script)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        folder.cleanup()
        raise

    def release_when_exited():
        try:
            process.wait()
        finally:
            folder.cleanup()

    Thread(target=release_when_exited, daemon=True).start()
