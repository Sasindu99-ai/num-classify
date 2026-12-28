"""Automated QA verification for all EE5130 report deliverables.

Checks:
  1. `docs/EE5130_Final_Report.docx`: size, headings (1-8, 4.1-4.10), tables,
     image relationships, and forbidden strings (TODO, TBD, placeholder, NaN,
     informal nicknames).
  2. `summary/FS1..FS10 - Analysis Summary.xlsx`: opens cleanly, populated metrics,
     proper full names, preserved formulas in Col L / Col N.
  3. `results/master_tables/master_classification_leaderboard.csv` and
     `master_clustering_leaderboard.csv`: cover all 10 feature spaces (FS1-FS10).
"""

from pathlib import Path
import re
import sys
import warnings
import openpyxl
import pandas as pd
from docx import Document

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

ROOT = Path(__file__).resolve().parents[2]
DOCX_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "EE5130_Final_Report.docx"
SUMMARY_DIR = ROOT / "summary"
MASTER_DIR = ROOT / "results" / "master_tables"

FORBIDDEN_REGEX = [
    (r"\bTODO\b", "TODO"),
    (r"\bTBD\b", "TBD"),
    (r"\bplaceholder\b", "placeholder"),
    (r"\bNaN\b", "NaN"),
    (r"\bthilac\b", "lowercase nickname 'thilac'"),
    (r"\bRachani\b", "informal nickname 'Rachani'"),
    (r"\bAnjali\b", "informal nickname 'Anjali'"),
    (r"\bDineth\b", "informal nickname 'Dineth'"),
    (r"\bDulya\b", "informal nickname 'Dulya'"),
]


def check_docx() -> list[str]:
    issues = []
    if not DOCX_PATH.exists():
        return [f"Missing DOCX: {DOCX_PATH}"]
    size_kb = DOCX_PATH.stat().st_size / 1024.0
    print(f"[DOCX] File: {DOCX_PATH.name} ({size_kb:.1f} KB)")

    doc = Document(DOCX_PATH)
    headings = [p.text.strip() for p in doc.paragraphs if p.style.name.startswith("Heading")]
    all_text_parts = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                all_text_parts.append(cell.text)
    full_text = "\n".join(all_text_parts)

    # Check major sections 1..8 and 4.1..4.10
    for sec_num in range(1, 9):
        if not any(h.startswith(f"{sec_num}.") for h in headings):
            issues.append(f"DOCX missing Heading {sec_num}.")
    for i in range(1, 11):
        if not any(h.startswith(f"4.{i} ") or h.startswith(f"4.{i}  ") for h in headings):
            issues.append(f"DOCX missing Heading 4.{i}")

    # Check forbidden strings
    for pat, label in FORBIDDEN_REGEX:
        hits = re.findall(pat, full_text)
        if hits:
            issues.append(f"DOCX contains forbidden string ({label}): {len(hits)} hit(s)")

    # Check embedded image relationships
    img_rels = [r for r in doc.part.rels.values() if "image" in r.reltype]
    print(f"[DOCX] Headings: {len(headings)} | Tables: {len(doc.tables)} | Embedded images: {len(img_rels)} | Words: {len(full_text.split()):,}")
    if len(img_rels) < 20:
        issues.append(f"DOCX embedded image count lower than expected: {len(img_rels)}")
    return issues


def check_excel() -> list[str]:
    issues = []
    for i in range(1, 11):
        p = SUMMARY_DIR / f"FS{i} - Analysis Summary.xlsx"
        if not p.exists():
            issues.append(f"Missing Excel summary: {p.name}")
            continue
        wb = openpyxl.load_workbook(p, data_only=False)
        ws = wb.active
        owner = str(ws["B3"].value or "")
        fs_lbl = str(ws["B4"].value or "")
        cls_filled = sum(1 for r in range(10, 22) if ws[f"E{r}"].value is not None)
        clu_filled = sum(1 for r in range(27, 34) if ws[f"H{r}"].value is not None or ws[f"I{r}"].value is not None)
        f_l10 = str(ws["L10"].value or "")
        f_n10 = str(ws["N10"].value or "")
        f_n27 = str(ws["N27"].value or "")
        ok_formulas = f_l10.startswith("=") and f_n10.startswith("=") and f_n27.startswith("=")
        print(f"[XLSX] {p.name:30s} | Owner: {owner:32s} | Cls:{cls_filled:2d} Clu:{clu_filled} | Formulas:{'OK' if ok_formulas else 'CHECK'}")
        if cls_filled < 3:
            issues.append(f"{p.name}: too few classification rows filled ({cls_filled})")
        if clu_filled < 2:
            issues.append(f"{p.name}: too few clustering rows filled ({clu_filled})")
        if not ok_formulas:
            issues.append(f"{p.name}: missing formula(s) in L10/N10/N27")
        for nick in ("Rachani", "Anjali", "Dineth", "Dulya"):
            if nick in owner:
                issues.append(f"{p.name}: owner uses informal nickname '{nick}'")
        if f"FS{i}" not in fs_lbl and not (i == 5 and "B2" in fs_lbl):
            issues.append(f"{p.name}: unexpected FS label '{fs_lbl}'")
    return issues


def check_master_tables() -> list[str]:
    issues = []
    expected = {f"FS{i}" for i in range(1, 11)}
    for fn in ("master_classification_leaderboard.csv", "master_clustering_leaderboard.csv"):
        p = MASTER_DIR / fn
        if not p.exists():
            issues.append(f"Missing master table: {fn}")
            continue
        df = pd.read_csv(p)
        present = set(df["Submodule"].astype(str).str.upper())
        missing = sorted(expected - present)
        print(f"[CSV ] {fn:40s} | Rows: {len(df):3d} | FSs: {len(present)}/10 | Missing: {missing}")
        if missing:
            issues.append(f"{fn} missing feature spaces: {missing}")
    return issues


def main() -> None:
    issues = []
    issues.extend(check_docx())
    issues.extend(check_excel())
    issues.extend(check_master_tables())
    print("\n" + "=" * 70)
    if issues:
        print(f"QA FOUND {len(issues)} ISSUE(S):")
        for it in issues:
            print("  [FAIL]", it)
        raise SystemExit(1)
    else:
        print("QA PASSED: ALL DELIVERABLES VERIFIED WITH ZERO ISSUES!")
    print("=" * 70)


if __name__ == "__main__":
    main()
