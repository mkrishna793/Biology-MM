# Biology-MM Optional PyMOL Live-Stream Bridge (`v3.1.0`)

Biology-MM keeps its web 3D Studio 100% browser-native on **Mol\*** with zero PyMOL dependencies bundled in the repository. For researchers who already work inside **PyMOL**, this standalone ~140-line plugin streams live frames and standard `.dcd`/`.xtc`/`.pdb` trajectories directly from a running Biology-MM Studio server (`http://127.0.0.1:8765`).

## Usage Inside PyMOL

1. Start Biology-MM Studio (`cd studio && ./start_studio.sh`).
2. Inside PyMOL's command bar, run:

```pymol
run /path/to/Biology-MM/studio/pymol_bridge/biology_mm_pymol_plugin.py
bmm_connect http://127.0.0.1:8765
bmm_sync
bmm_step 50
bmm_load_traj dcd
```

## Available Commands
- `bmm_connect [base_url] [session_id]` — connects to the active Biology-MM session.
- `bmm_sync [obj_name] [channel]` — fetches the latest live mmCIF frame colored by B-factor physics scalar (`force-magnitude`, `kinetic-temp`, `charge-potential`).
- `bmm_step [n_steps] [obj_name]` — advances the simulation on Biology-MM's Metal/Tryte engine and appends the resulting frame as a new PyMOL state.
- `bmm_load_traj [dcd|xtc] [obj_name]` — downloads the companion `.pdb` topology and binary `.dcd`/`.xtc` trajectory directly into PyMOL.
