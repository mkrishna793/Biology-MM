# Studio workbench

The workbench builds against the Biology-MM Mol* v6 workspace. Its app and extension
packages use the Mol* pnpm workspace catalog and package exports.

From the repository root, with Node.js 22.13 or newer and the dependencies already
installed in the Biology-MM Mol* workspace:

```bash
MOLSTAR_WORKSPACE=/path/to/Biology-MM-Studio/molstar ./studio/frontend/build-workbench.sh
./studio/start_studio.sh
```

Open http://127.0.0.1:8765. The build script defaults to the sibling
`Biology-MM-Studio/molstar` directory and stages a copy so it can build the sources
from this checkout without changing that workspace. The production launcher serves
the generated files from `studio/frontend/biology-mm-studio/dist`. Use
`./studio/start_studio.sh --dev` for Vite on http://127.0.0.1:5173 with the same
staged sources. Restart development mode after editing files in this checkout.
Run `./studio/frontend/build-workbench.sh --verify` for type checks and Studio tests.

## Using the workbench

- **Structure** opens a structure file or a paired AMBER topology and restart.
  To preserve the authored AMBER force field, select both files together. The
  Engine and Nonbonded fields show the runtime model and method.
- **Model editor** runs trusted Python through the local Studio backend. Load a
  preset template or write a model, then run it to see Python output and errors.
  When a model creates a session, the browser displays that session.
- **Trajectory** distinguishes a live simulation from replay of retained
  frames. Use the slider or first and last frame controls to inspect snapshots.
- **PyMOL and UCSF ChimeraX** open snapshots in their native apps when installed
  on the loopback Studio machine. Download a structure or trajectory script to
  import a snapshot from the active Studio session. The offline trajectory ZIP
  contains the PDB topology and retained DCD frames. PDB topology export supports
  up to 99,999 atoms. Use the structure CIF import for larger desktop snapshots.

PyMOL and ChimeraX have separate distribution and licensing terms. See the
[PyMOL command reference](https://pymol.org/pymol-command-reference/) and
[UCSF ChimeraX license](https://github.com/RBVI/ChimeraX/blob/develop/License.md).
