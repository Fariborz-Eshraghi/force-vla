"""Git filter: commit notebooks without their outputs (OpenVLA49 is 143 MB with them, and GitHub's limit is 100 MB).
Your local notebooks keep their outputs; only what git stores is stripped. Turn it on once per clone:

    python3 openvla_helpers/tools/sync_github.py --setup
"""
import json
import sys

raw = sys.stdin.buffer.read().decode("utf-8")
try:
    notebook = json.loads(raw)
except ValueError:
    if raw.strip():  # half-saved or damaged: stop, so its outputs are not committed by mistake
        sys.exit("this notebook is not valid JSON; save it again")
    sys.exit(0)
for cell in notebook.get("cells", []):
    if cell.get("cell_type") == "code":
        cell["outputs"], cell["execution_count"] = [], None
notebook.get("metadata", {}).pop("widgets", None)
sys.stdout.buffer.write((json.dumps(notebook, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
