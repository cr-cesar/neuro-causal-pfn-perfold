"""The pooled external set of Paper A's external read (27 Dec 2026): one
table of every external map with the decisions taken before any external
score, and the named sets the read reports.

    python -m ncpfold.external_pool \\
        --source soop=<manifest.tsv>,<visual_check_verdicts.tsv> \\
        --source isles22=<manifest.tsv>,<visual_check_verdicts.tsv> \\
        --source isles24=<manifest.tsv>,<visual_check_verdicts.tsv> \\
        --duplicates <external_duplicate_final.tsv> --reference <a training map> \\
        --out external_pool.tsv

Per map (one manifest row): its disconnectome (``disco_trace``), whether it
is scored (empty lesion masks never are), the visual verdict after César's
rule of 24 Dec (``visual_check``; "exclude" leaves), the duplicate decision
of 26 Dec (``--dup-column``; anything but "stays..." leaves), whether it is
one of the seven scans put to César (verdict file rows where Gladys's final
verdict and Fable's proposal differ: 7 expected, 3 kept and 4 excluded), the
SOOP 948 flag, age (SOOP "89+" -> 89, ISLES 2022 "088Y" -> 88) and NIHSS.

Sets (``in_<set>`` columns, the first is the main result):
- ``main``: scored, not excluded at the visual check, duplicate decision "stays";
- ``dups_in``: as main with the duplicates back in;
- ``seven_in`` / ``seven_out``: main with the seven scans all in / all out;
- ``soop948``: main with SOOP limited to the 948 confirmed acute ischaemic.

Every scored map's grid is checked against ``--reference`` (shape and
affine). Each map gets a neutral name, ``x<source><case>_NA_NA.nii.gz``,
the name the read stages it under. Only counts are printed.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

SETS = ("main", "dups_in", "seven_in", "seven_out", "soop948")


def _read_tsv(path: str) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def case_number(case: str) -> int:
    digits = re.sub(r"\D", "", str(case))
    if not digits:
        raise ValueError("a case code without digits")
    return int(digits)


def parse_age(raw) -> float:
    """SOOP's top-coded "89+" is 89; ISLES 2022's "088Y" is 88 years;
    anything else that is not a number is missing."""
    s = str(raw if raw is not None else "").strip()
    if not s:
        return float("nan")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(\+|Y)?", s, flags=re.IGNORECASE)
    return float(m.group(1)) if m else float("nan")


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "yes")


def _float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def seven_of(verdicts: List[Dict[str, str]]) -> Dict[int, str]:
    """The scans put to César: Gladys's final verdict differs from Fable's
    proposal (case number -> final verdict)."""
    out = {}
    for r in verdicts:
        v, p = r["verdict"].strip().lower(), r["claude_proposal"].strip().lower()
        if v != p:
            out[case_number(r["case"])] = v
    return out


def build_pool(sources: Dict[str, Tuple[str, Optional[str]]], duplicates: str,
               dup_column: str = "final_26dec", expect_seven: Optional[int] = 7,
               reference: Optional[str] = None, check_grid: bool = True):
    import pandas as pd

    dup = {}
    for r in _read_tsv(duplicates):
        dup[(r["set"].strip().lower(), case_number(r["case"]))] = r[dup_column].strip()
    rows, seven_final = [], {}
    for src, (manifest, verdict_file) in sources.items():
        seven = seven_of(_read_tsv(verdict_file)) if verdict_file else {}
        for r in _read_tsv(manifest):
            c = case_number(r["case"])
            if (src, c) not in dup:
                sys.exit(f"{src}: a manifest case has no duplicate decision")
            empty = _truthy(r.get("excluded", "")) and "empty" in r.get("exclusion_reason", "").lower()
            visual = r.get("visual_check", "pending").strip().lower()
            if c in seven:
                if seven[c] != visual:
                    sys.exit(f"{src}: a scan put to César has verdict {seven[c]!r} in the verdict file "
                             f"and {visual!r} in the manifest")
                seven_final[(src, c)] = visual
            rows.append({"name": f"x{src}{c:04d}_NA_NA.nii.gz", "source": src, "case": c,
                         "disco": r["disco_trace"], "scored": int(not empty), "empty": int(empty),
                         "visual": visual, "duplicate": dup[(src, c)], "seven": int(c in seven),
                         "the948": int(_truthy(r["the948"])) if "the948" in r else -1,
                         "age": parse_age(r.get("age", "")), "nihss": _float(r.get("nihss", ""))})
    pool = pd.DataFrame(rows)
    if len(dup) != len(pool):
        sys.exit(f"the duplicate table has {len(dup)} rows for {len(pool)} manifest rows")
    if expect_seven is not None:
        kept = sum(1 for v in seven_final.values() if v == "ok")
        if len(seven_final) != expect_seven:
            sys.exit(f"{len(seven_final)} scans where verdict and proposal differ; {expect_seven} expected")
        if (kept, len(seven_final) - kept) != (3, 4):
            sys.exit(f"of the scans put to César {kept} stay and {len(seven_final) - kept} leave; 3 and 4 expected")
    stays = pool["duplicate"].str.lower().str.startswith("stays")
    ok_visual = pool["visual"] != "exclude"
    scored = pool["scored"] == 1
    main = scored & ok_visual & stays
    pool["in_main"] = main.astype(int)
    pool["in_dups_in"] = (scored & ok_visual).astype(int)
    pool["in_seven_in"] = (main | (scored & stays & (pool["seven"] == 1))).astype(int)
    pool["in_seven_out"] = (main & (pool["seven"] == 0)).astype(int)
    pool["in_soop948"] = (main & ((pool["source"] != "soop") | (pool["the948"] == 1))).astype(int)
    if check_grid:
        bad = grid_mismatches(pool.loc[scored, "disco"].tolist(), reference)
        if bad:
            sys.exit(f"{bad} scored maps are not on the reference grid")
    return pool


def grid_mismatches(paths: List[str], reference: Optional[str]) -> int:
    """Maps that are missing or whose shape or affine differ from the
    reference map's (header only)."""
    import nibabel as nib

    if not reference:
        sys.exit("--reference is needed for the grid check (or pass --no-grid-check)")
    ref = nib.load(reference)
    bad = 0
    for p in paths:
        if not os.path.isfile(p):
            bad += 1
            continue
        img = nib.load(p)
        if img.shape[:3] != ref.shape[:3] or not np.allclose(img.affine, ref.affine, atol=1e-4):
            bad += 1
    return bad


def counts(pool) -> str:
    lines = ["source      maps  scored  " + "  ".join(f"{s:>9s}" for s in SETS)]
    for src in sorted(pool["source"].unique()) + ["pooled"]:
        p = pool if src == "pooled" else pool[pool["source"] == src]
        lines.append(f"{src:10s} {len(p):5d} {int(p['scored'].sum()):7d}  "
                     + "  ".join(f"{int(p[f'in_{s}'].sum()):9d}" for s in SETS))
    lines.append(f"scans put to César: {int(pool['seven'].sum())} "
                 f"({int(((pool['seven'] == 1) & (pool['visual'] == 'ok')).sum())} stay)")
    lines.append(f"scored maps with an age: {int((pool['scored'].eq(1) & np.isfinite(pool['age'])).sum())}, "
                 f"without: {int((pool['scored'].eq(1) & ~np.isfinite(pool['age'])).sum())}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", required=True,
                    help="name=manifest.tsv[,visual_check_verdicts.tsv]; name as in the duplicate table")
    ap.add_argument("--duplicates", required=True)
    ap.add_argument("--dup-column", default="final_26dec")
    ap.add_argument("--expect-seven", type=int, default=7, help="0 to skip the check")
    ap.add_argument("--reference", default=None, help="a training disconnectome (grid check)")
    ap.add_argument("--no-grid-check", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sources = {}
    for s in a.source:
        name, _, files = s.partition("=")
        parts = files.split(",")
        sources[name.strip().lower()] = (parts[0], parts[1] if len(parts) > 1 else None)
    pool = build_pool(sources, a.duplicates, a.dup_column, a.expect_seven or None, a.reference,
                      not a.no_grid_check)
    tmp = a.out + ".tmp"
    pool.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, a.out)
    try:
        os.chmod(a.out, 0o600)
    except OSError:
        pass
    print(counts(pool))


if __name__ == "__main__":
    main()
