#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    python3.12 -m venv .venv
fi
export PATH="$PWD/.venv/bin:$PATH"
python -m pip install -r requirements-notebook.txt
python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

path = Path("ablations.ipynb")
book = nbformat.read(path, as_version=4)
NotebookClient(book, kernel_name="python3", timeout=1800, record_timing=False).execute()
nbformat.validate(book)
tmp = path.with_suffix(".tmp")
nbformat.write(book, tmp)
tmp.replace(path)
print("Готово · ablations.ipynb · results/ablations/")
PY
