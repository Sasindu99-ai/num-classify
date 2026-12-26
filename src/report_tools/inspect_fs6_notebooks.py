"""Extract exact clustering metrics from executed FS6 notebook outputs.

Parses src/FS6/clustering/*.ipynb without re-running notebooks, writes
results/FS6/tables/clustering_summary.csv (aligned with FS7-FS10 schema) and
results/FS6/tables/clustering_details.json.
"""

from pathlib import Path
import json
import re
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "src" / "FS6" / "clustering"
OUT_DIR = ROOT / "results" / "FS6" / "tables"


def _nb_text(path: Path) -> str:
    nb = json.loads(path.read_text(encoding="utf-8"))
    chunks = []
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            if "text" in out:
                chunks.append("".join(out["text"]))
            elif "data" in out and "text/plain" in out["data"]:
                chunks.append("".join(out["data"]["text/plain"]))
    return "\n".join(chunks)


def inspect_notebooks() -> None:
    for p in sorted(NB_DIR.glob("*.ipynb")):
        print(f"================ {p.name} ================")
        txt = _nb_text(p)
        for line in txt.splitlines():
            if any(
                k in line
                for k in (
                    "k=",
                    "K=",
                    "ARI",
                    "NMI",
                    "Sil",
                    "DB",
                    "Purity",
                    "CH",
                    "Calinski",
                    "Inertia",
                    "WCSS",
                    "Time",
                    "completed in",
                    "BEST_K",
                    "Selected",
                    "Noise",
                    "Cand",
                    "eps=",
                )
            ):
                print(" ", line[:160])


if __name__ == "__main__":
    inspect_notebooks()
