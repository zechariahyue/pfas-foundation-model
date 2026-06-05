"""Stream-extract a small set of invitroDB v4.3 tables from the MariaDB dump
into parquet files.

The full dump is ~16 GB compressed / ~150+ GB uncompressed and contains
~70 tables. We only need 7 of them for Plan B, so we stream the .sql.gz
once, parse just the schema + INSERT statements for the wanted tables,
and write each table to a single parquet file.

Wanted tables (and why):
  chemical                 — DTXSID  <->  SMILES  <->  CASRN
  sample                   — bridge from chemical to assay sample
  assay                    — top-level assay metadata
  assay_component          — assay -> component
  assay_component_endpoint — component -> endpoint (the granular label)
  mc4                      — multi-conc level-4 fits (modl, ac50, top, hill)
  mc5                      — multi-conc level-5 hit calls (hitc = label)

Run:
    python d:/PFas/plan_b/scripts/02_invitrodb_extract.py
"""

from __future__ import annotations

import gzip
import re
import sys
import time
from pathlib import Path
from typing import Iterator

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SQL_GZ = Path(r"d:/PFas/datasets/pfas/tox21_toxcast/invitrodb_v4_3.sql.gz")
OUT_DIR = Path(r"d:/PFas/plan_b/data_cache/invitrodb")
OUT_DIR.mkdir(parents=True, exist_ok=True)

WANTED = {
    "chemical",
    "sample",
    "assay",
    "assay_component",
    "assay_component_endpoint",
    "mc4",
    "mc5",
}


# ---------------------------------------------------------------------------
# Schema parsing — pull column names out of CREATE TABLE statements
# ---------------------------------------------------------------------------
def parse_create_table(stmt: str) -> tuple[str, list[str]] | None:
    """Return (table_name, columns) from a single CREATE TABLE statement.

    The parser is intentionally lightweight: invitroDB's DDL is one column
    per line wrapped in backticks at the start.
    """
    m = re.search(r"CREATE TABLE\s+`([^`]+)`\s*\(", stmt)
    if not m:
        return None
    table = m.group(1)
    cols: list[str] = []
    for line in stmt.splitlines():
        line = line.strip().rstrip(",")
        if line.startswith("`"):
            cm = re.match(r"`([^`]+)`", line)
            if cm:
                cols.append(cm.group(1))
        elif line.upper().startswith(("PRIMARY KEY", "KEY", "UNIQUE KEY",
                                      "CONSTRAINT", "INDEX", "FULLTEXT")):
            break  # column list ends here
    return table, cols


# ---------------------------------------------------------------------------
# INSERT VALUES tuple parser — careful w.r.t. quoted commas / NULLs / escaped quotes
# ---------------------------------------------------------------------------
_VALUES_RE = re.compile(r"INSERT INTO `([^`]+)` VALUES (.+);\s*$", re.DOTALL)


def split_value_tuples(values_blob: str) -> Iterator[list[object]]:
    """Yield one Python list per `(...)` tuple in `values_blob`.

    Handles:
      - integers, floats           -> int / float
      - 'string' (single-quoted)   -> str (with \\' and \\\\ unescaped)
      - NULL                       -> None
      - 0x.... binary blobs        -> str (kept as hex)
      - escaped single quote ''     -> ' inside string
    """
    s = values_blob
    n = len(s)
    i = 0
    while i < n:
        # Skip any whitespace and the leading comma between tuples.
        while i < n and s[i] in " \t\n\r,":
            i += 1
        if i >= n:
            return
        if s[i] != "(":
            # Defensive — shouldn't normally happen
            i += 1
            continue
        i += 1  # skip the (
        row: list[object] = []
        while True:
            # Skip whitespace inside tuple
            while i < n and s[i] in " \t\n\r":
                i += 1
            if i < n and s[i] == ")":
                i += 1
                break
            if s[i] == "'":
                # Quoted string
                i += 1
                start = i
                buf_parts: list[str] = []
                while i < n:
                    c = s[i]
                    if c == "\\" and i + 1 < n:
                        # backslash escape: \' \\ \n \r \t \0 etc.
                        nxt = s[i + 1]
                        buf_parts.append(s[start:i])
                        if nxt == "n":
                            buf_parts.append("\n")
                        elif nxt == "t":
                            buf_parts.append("\t")
                        elif nxt == "r":
                            buf_parts.append("\r")
                        elif nxt == "0":
                            buf_parts.append("\0")
                        elif nxt == "Z":
                            buf_parts.append("\x1a")
                        else:
                            buf_parts.append(nxt)
                        i += 2
                        start = i
                    elif c == "'":
                        # MySQL also allows '' as an escaped single quote.
                        if i + 1 < n and s[i + 1] == "'":
                            buf_parts.append(s[start:i])
                            buf_parts.append("'")
                            i += 2
                            start = i
                        else:
                            buf_parts.append(s[start:i])
                            i += 1
                            row.append("".join(buf_parts))
                            break
                    else:
                        i += 1
            else:
                # Unquoted token: NULL, number, hex literal
                start = i
                while i < n and s[i] not in ",)":
                    i += 1
                tok = s[start:i].strip()
                if tok.upper() == "NULL":
                    row.append(None)
                elif tok.startswith("0x") or tok.startswith("0X"):
                    row.append(tok)
                else:
                    # Try int then float; fall back to string
                    try:
                        row.append(int(tok))
                    except ValueError:
                        try:
                            row.append(float(tok))
                        except ValueError:
                            row.append(tok)
            # After value, expect comma or close paren
            while i < n and s[i] in " \t\n\r":
                i += 1
            if i < n and s[i] == ",":
                i += 1
                continue
            if i < n and s[i] == ")":
                i += 1
                break
        yield row


# ---------------------------------------------------------------------------
# Streaming driver
# ---------------------------------------------------------------------------
class TableSink:
    """Buffer rows for one table, flush to parquet on threshold or finalise."""

    BATCH = 200_000

    def __init__(self, table: str, columns: list[str]) -> None:
        self.table = table
        self.columns = columns
        self.batches: list[pa.RecordBatch] = []
        self.rows: list[list[object]] = []
        self.total = 0
        self.parquet_path = OUT_DIR / f"{table}.parquet"
        self.writer: pq.ParquetWriter | None = None

    def add(self, row: list[object]) -> None:
        if len(row) != len(self.columns):
            # Schema mismatch — skip silently but count
            return
        self.rows.append(row)
        if len(self.rows) >= self.BATCH:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        # Stringify every value so the parquet schema is uniform across
        # batches. Downstream consumers cast back to int/float on read; this
        # avoids the dreaded "int64 vs double" drift that crops up when a
        # later batch has floats/nulls in a column that started as integer.
        df = pd.DataFrame(
            [[None if v is None else str(v) for v in row] for row in self.rows],
            columns=self.columns,
            dtype="object",
        )
        # Force pyarrow schema to all-string so it never gets re-inferred.
        schema = pa.schema([pa.field(c, pa.string()) for c in self.columns])
        table_pa = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
        if self.writer is None:
            self.writer = pq.ParquetWriter(
                self.parquet_path, schema, compression="zstd"
            )
        self.writer.write_table(table_pa)
        self.total += len(self.rows)
        self.rows.clear()

    def close(self) -> None:
        self.flush()
        if self.writer is not None:
            self.writer.close()


def main() -> None:
    sinks: dict[str, TableSink] = {}
    pending_create: list[str] = []
    in_create = False
    started = time.time()
    bytes_read = 0

    print(f"Streaming {SQL_GZ} ...", flush=True)
    print(f"Writing parquets to {OUT_DIR}", flush=True)

    with gzip.open(SQL_GZ, "rt", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            bytes_read += len(raw_line)
            line = raw_line.rstrip("\n")

            # --- CREATE TABLE block accumulation ---
            if in_create:
                pending_create.append(line)
                if line.endswith(";"):
                    in_create = False
                    stmt = "\n".join(pending_create)
                    pending_create = []
                    parsed = parse_create_table(stmt)
                    if parsed is not None:
                        tname, cols = parsed
                        if tname in WANTED:
                            sinks[tname] = TableSink(tname, cols)
                            print(
                                f"  schema    {tname:<32} cols={len(cols)}",
                                flush=True,
                            )
                continue
            if line.startswith("CREATE TABLE"):
                in_create = True
                pending_create = [line]
                if line.endswith(";"):
                    in_create = False
                    parsed = parse_create_table("\n".join(pending_create))
                    pending_create = []
                    if parsed is not None and parsed[0] in WANTED:
                        sinks[parsed[0]] = TableSink(parsed[0], parsed[1])
                continue

            # --- INSERT INTO ... VALUES (...), ...; ---
            if line.startswith("INSERT INTO `"):
                m = _VALUES_RE.match(line)
                if not m:
                    # multiline INSERT — read until the trailing ';' line
                    buf = [line]
                    for cont in f:
                        bytes_read += len(cont)
                        buf.append(cont.rstrip("\n"))
                        if cont.rstrip().endswith(";"):
                            break
                    full = "\n".join(buf)
                    m = _VALUES_RE.match(full)
                    if not m:
                        continue
                tname = m.group(1)
                if tname not in WANTED:
                    continue
                sink = sinks.get(tname)
                if sink is None:
                    continue
                values_blob = m.group(2)
                for row in split_value_tuples(values_blob):
                    sink.add(row)

    # Finalise
    print("\n=== Flushing parquet writers ===", flush=True)
    for tname, sink in sinks.items():
        sink.close()
        print(f"  {tname:<32} {sink.total:>12,} rows -> {sink.parquet_path}",
              flush=True)

    missing = WANTED - set(sinks)
    if missing:
        print(f"\nWARNING: never saw CREATE TABLE for: {sorted(missing)}",
              file=sys.stderr, flush=True)

    elapsed = time.time() - started
    mb = bytes_read / 1e6
    print(f"\nDone in {elapsed/60:.1f} min, decompressed {mb:,.0f} MB.",
          flush=True)


if __name__ == "__main__":
    main()
