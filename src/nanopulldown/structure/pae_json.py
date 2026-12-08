#!/usr/bin/env python3
"""
nanopulldown.structure.pae_json
===============================
`nanopulldown pae-json --results-root R --pair BAIT__PREY`: unpack one pair's
PAE matrices from raw/fold.parquet into the standard ColabFold scores JSON
(`{"max_pae", "pae", "plddt", "ptm", "iptm"}`, pLDDT 0-100, values rounded to
2 decimals as ColabFold writes them), next to each sample's structure
(decompressed: ChimeraX will not read a .cif.gz) and a ChimeraX script, so that someone without the pipeline can
look at the predicted aligned error in ChimeraX:

    open <out>/<pair>_sample_0.cxc        (or double-click it)

which runs `open <structure>` + `alphafold pae #1 file <json> plot true`.
ChimeraX checks that the matrix size equals the structure's residue count:
both come from the same tokens ('X' residues without atoms are dropped from
the structure, pLDDT and PAE alike, by fold.colabfold.convert).

The values are the fold table's float16 (~0.01-0.03 A resolution), so they
match ColabFold's original JSON to its printed precision, not bit for bit.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from nanopulldown.core.fold_table import FOLD_FILE, read_fold

MAX_PAE = 31.75     # AlphaFold2's PAE ceiling (last bin centre), what ColabFold reports as max_pae


def _r2(a) -> list:
    return np.round(np.asarray(a, dtype=np.float64), 2).tolist()


def scores_json(row: dict) -> dict:
    """One fold-table row (from read_fold) -> ColabFold's scores JSON layout."""
    if row["pae"] is None:
        raise ValueError(f"{row['pair']} sample {row['sample_index']}: no PAE in the fold table")
    out = {"max_pae": MAX_PAE, "pae": _r2(row["pae"]), "plddt": _r2(row["plddt"] * 100.0)}
    for k in ("ptm", "iptm"):
        if row.get(k) is not None:
            out[k] = round(float(row[k]), 3)
    return out


def export_pair(results_root: Path, pair: str, out_dir: Path, samples: list[int] | None = None,
                structure: str = "raw") -> list[Path]:
    """Write <pair>_sample_<i>_pae.json (+ the structure and a .cxc) for the
    requested samples (default: all) into out_dir. Returns the JSON paths."""
    results_root, out_dir = Path(results_root), Path(out_dir)
    fold = results_root / pair / "raw" / FOLD_FILE
    if not fold.exists():
        raise FileNotFoundError(f"{fold} not found (is {pair!r} a folded pair of this results root?)")
    meta = pq.read_schema(fold).metadata or {}
    engine = "colabfold" if b"colabfold" in meta else "esmfold2"
    n_models = json.loads(meta[b"colabfold"]).get("num_models", 5) if engine == "colabfold" else None

    rows = {r["sample_index"]: r for r in read_fold(fold)}
    wanted = sorted(rows) if not samples else samples
    missing = [i for i in wanted if i not in rows]
    if missing:
        raise ValueError(f"{pair}: no sample(s) {missing}; the fold table has {sorted(rows)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    written, lines = [], []
    for i in wanted:
        row = rows[i]
        src = (results_root / pair / "raw" / f"sample_{i}.cif.gz" if structure == "raw"
               else results_root / pair / "minimized" / f"sample_{i}.pdb.gz")
        if not src.exists():
            raise FileNotFoundError(f"{src} not found")
        # uncompressed: ChimeraX's mmCIF reader refuses .cif.gz ("requires uncompressed file")
        struct = out_dir / f"{pair}_sample_{i}{src.suffixes[0]}"
        with gzip.open(src, "rb") as fin, open(struct, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        js = out_dir / f"{pair}_sample_{i}_pae.json"
        js.write_text(json.dumps(scores_json(row), separators=(",", ":")))
        # ChimeraX runs a .cxc from the script's own folder, so bare names resolve
        (out_dir / f"{pair}_sample_{i}.cxc").write_text(
            f"open {struct.name}\nalphafold pae #1 file {js.name} plot true\n")
        written.append(js)
        model = f", ColabFold model {i % n_models + 1} seed {row['seed']}" if n_models else f", seed {row['seed']}"
        ptm = "-" if row["ptm"] is None else f"{row['ptm']:.3f}"
        iptm = "-" if row["iptm"] is None else f"{row['iptm']:.3f}"
        lines.append(f"  sample_{i}{model}: ipTM {iptm}, pTM {ptm}, {row['n_tokens']} residues")
        print(f"[pae-json] {js}", flush=True)

    (out_dir / "README.txt").write_text(
        f"Predicted aligned error of {pair} ({engine}), {structure} structures.\n\n"
        + "\n".join(lines) + "\n\n"
        "In ChimeraX (1.4 or later): File > Open... the sample's .cxc file. It opens the\n"
        "structure and its PAE plot; drag a box on the plot to colour the structure by\n"
        "the PAE of that region.\n"
        f"By hand: open <pair>_sample_<i>{'.cif' if structure == 'raw' else '.pdb'}, then\n"
        "  alphafold pae #1 file <pair>_sample_<i>_pae.json plot true\n\n"
        "The *_pae.json files use ColabFold's scores layout (max_pae, pae, plddt 0-100,\n"
        "ptm, iptm); pae[i][j] is the expected position error (A) of residue j when the\n"
        "complex is aligned on residue i, residues in chain order (bait, then prey).\n")
    return written


def main() -> int:
    ap = argparse.ArgumentParser(
        description="One pair's PAE -> ColabFold-style scores JSON + structure + ChimeraX script")
    ap.add_argument("--results-root", required=True, help="e.g. results_dne1_dcp_ip_full_colabfold")
    ap.add_argument("--pair", required=True, help="BAIT__PREY, as the results/<pair> folder is named")
    ap.add_argument("--sample", type=int, action="append",
                    help="sample index (repeatable; default: every sample of the pair)")
    ap.add_argument("--structure", choices=["raw", "minimized"], default="raw",
                    help="structure to ship with the JSON: the prediction (default) or the OpenMM-minimized one")
    ap.add_argument("--out-dir", help="default: pae_json/<pair>")
    a = ap.parse_args()
    out = Path(a.out_dir) if a.out_dir else Path("pae_json") / a.pair
    export_pair(Path(a.results_root), a.pair, out, a.sample, a.structure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
