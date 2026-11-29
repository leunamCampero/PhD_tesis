"""Regenerate the notebooks (tools/make_notebooks.py) and execute them in place.

    python tools/execute_notebooks.py            # all
    python tools/execute_notebooks.py 03 04      # only some (the others keep their outputs)
"""
import runpy
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT / "tools" / "make_notebooks.py"))
only = [a for a in sys.argv[1:] if a[:2].isdigit()]
for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    if only and not any(nb_path.name.startswith(o) for o in only):
        continue
    nb = nbformat.read(nb_path, 4)
    NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(nb_path.parent)}}).execute()
    nbformat.write(nb, nb_path)
    print("executed", nb_path.name, flush=True)
