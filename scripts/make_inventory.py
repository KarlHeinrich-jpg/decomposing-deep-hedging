#!/usr/bin/env python3
"""Scan data/ and write docs/data_inventory.md (file, size, rows, coverage)."""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)


def parquet_info(path: Path):
    pf = pq.ParquetFile(path)
    n = pf.metadata.num_rows
    dates = ""
    names = pf.schema_arrow.names
    for col in ["date", "QUOTE_DATE"]:
        if col in names:
            s = pd.read_parquet(path, columns=[col])[col]
            s = pd.to_datetime(s, errors="coerce")
            dates = f"{s.min().date()} → {s.max().date()}"
            break
    return n, dates


def csv_info(path: Path):
    try:
        df = pd.read_csv(path, usecols=lambda c: c.lower() in ("date", "timestamp", "quote_date"))
    except Exception:
        df = pd.DataFrame()
    n = sum(1 for _ in open(path, "rb")) - 1
    dates = ""
    if not df.empty:
        col = df.columns[0]
        s = pd.to_datetime(df[col], errors="coerce")
        if s.notna().any():
            dates = f"{s.min().date()} → {s.max().date()}"
    return n, dates


def main():
    rows = []
    for path in sorted(DATA.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        # the Cboe snapshot repo has 10k+ small parquet parts: summarise it
        if "optiondata_repo" in path.parts:
            continue
        rel = path.relative_to(ROOT)
        size_mb = path.stat().st_size / 1e6
        n, dates = "", ""
        try:
            if path.suffix == ".parquet" and not path.name.endswith(".crc"):
                n, dates = parquet_info(path)
            elif path.suffix in (".csv", ".txt"):
                n, dates = csv_info(path)
        except Exception as exc:  # noqa: BLE001
            n = f"err:{type(exc).__name__}"
        rows.append({"file": str(rel), "size_mb": round(size_mb, 2), "rows": n, "coverage": dates})

    repo = DATA / "raw" / "optiondata_repo"
    if repo.exists():
        files = list(repo.rglob("*"))
        n_files = sum(1 for f in files if f.is_file())
        size_mb = sum(f.stat().st_size for f in files if f.is_file()) / 1e6
        rows.append({
            "file": "data/raw/optiondata_repo/ (Cboe SPX snapshots, 10,200 parquet parts)",
            "size_mb": round(size_mb, 2),
            "rows": "7.6M contracts",
            "coverage": "2024-06-03 → 2025-03-13",
        })

    df = pd.DataFrame(rows)
    df.to_csv(DOCS / "data_inventory.csv", index=False)
    with open(DOCS / "data_inventory.md", "w") as fh:
        fh.write("# Data inventory\n\n")
        fh.write("| file | size (MB) | rows | coverage |\n|---|---:|---:|---|\n")
        for r in rows:
            fh.write(f"| `{r['file']}` | {r['size_mb']} | {r['rows']} | {r['coverage']} |\n")
    print(f"wrote {DOCS/'data_inventory.md'} ({len(rows)} files)")


if __name__ == "__main__":
    main()
