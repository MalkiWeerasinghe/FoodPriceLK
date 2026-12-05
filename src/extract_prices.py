"""
Extract weekly retail prices from DCS "Open Market Weekly Average Retail Prices"
PDF reports (Colombo District) into one tidy CSV.

Input : data/raw/<year>/DCSB-WRP-YYYY-MM-WN.pdf
Output: data/processed/weekly_prices.csv   (one row per report x item)
        data/processed/extraction_report.txt (files processed, problems found)

How the PDFs are laid out (checked on 2020, 2023 and 2026 reports):
  * 3 pages, each a table with no ruling lines:
      Item | Unit | Avg price: same week last year | previous week | this week
           | % change vs last year | % change vs previous week | min | max
  * Blank cells and "n.a." values are common, so numbers cannot be read
    left-to-right. Numbers are right-aligned, so each number is assigned to
    the column whose right edge (learned per page from complete rows) is
    nearest to the number's right edge.
  * Sub-items are printed under a parent with only the sub-name, e.g.
        "Fresh Fish - Paraw"  then  "Mullet"   -> "Fresh Fish - Mullet"
        "Raw Red - No 1."     then  "No 2."    -> "Raw Red - No 2."
    These child rows are indented (or, on some pages, read just "Imported").

Usage:
    python src/extract_prices.py
    python src/extract_prices.py --raw-dir data/raw --out data/processed/weekly_prices.csv
"""

from __future__ import annotations

import argparse
import hashlib
import re
import statistics
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import pandas as pd
import pdfplumber

# ----------------------------------------------------------------------------
# Patterns
# ----------------------------------------------------------------------------

FILE_RE = re.compile(r"DCSB-WRP-(\d{4})-(\d{2})-W(\d)", re.IGNORECASE)
TITLE_RE = re.compile(r"(\d)(?:st|nd|rd|th)\s+Week\s+of\s+([A-Za-z]+)\s+(\d{4})", re.IGNORECASE)
NUM_RE = re.compile(r"^-?\d[\d,]*(?:\.\d+)?%?$")
# Empty cell markers: "n.a." and a lone "-" (e.g. 2020-08-W2, where the
# previous week was not surveyed). A "-" in a label is never in a value column.
NA_RE = re.compile(r"^(?:n\.?a\.?|-)$", re.IGNORECASE)
# Unit at the end of the label text, e.g. "1 kg.", "1Kg.Pkt.", "500g", "750 ml",
# "100 leaves", "100 Nuts", "Each", "Bunch".
UNIT_RE = re.compile(
    r"\s*(?P<unit>(?:\d+\s*(?:kg|g|ml|leaves|nuts)\.?(?:\s*pkt\.?)?)|each|bunch)\s*$",
    re.IGNORECASE,
)

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1)}

# Order of the 7 numeric columns, left to right.
COLUMNS = ["price_last_year", "price_prev_week", "price",
           "pct_change_year", "pct_change_week", "price_min", "price_max"]

# Bare labels that are always sub-items of the previous parent row,
# even when the PDF does not indent them.
ALWAYS_CHILD = {"imported", "local"}

# Day of month used as the reference date for each reporting week.
WEEK_DAY = {1: 7, 2: 14, 3: 21, 4: 28, 5: 28}


# ----------------------------------------------------------------------------
# Name / unit normalisation
# ----------------------------------------------------------------------------

DASHES = str.maketrans({c: "-" for c in "‐‑‒–—−"})


def clean_space(s: str) -> str:
    s = s.translate(DASHES)                    # some reports use U+2010 etc.
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\s*-\s*", " - ", s)          # "Nadu-White" -> "Nadu - White"
    return s.strip(" -")


def normalise_unit(u: str) -> str:
    u = u.lower().replace(" ", "").rstrip(".")
    u = u.replace("kg.pkt", "kg pkt")
    if re.fullmatch(r"1kg", u):
        return "1kg"
    return u


# Item names that changed spelling/wording between years -> one canonical name.
# Built from the survey of all extracted names (extraction_report.txt). Each
# pair was checked: the two names never appear in the same report, i.e. it is
# a rename of the same series, not two different products.
ITEM_ALIASES: dict[str, str] = {
    "Cap Chillies": "Capsicum",              # renamed mid-2022
    "Capcicum": "Capsicum",                  # typo, 2021-01-07
    "Raw White - Average": "Raw White",      # 2020 - Dec 2021
    "Raw White local": "Raw White",          # from Dec 2021 (imported added)
    "Nadu - White local": "Nadu - White",    # label alternates in 2022-2026
    "Raw Red Imported": "Raw Red - Imported",
    "Dried Chillies": "Dried Chillies - No 1.",  # Mar-Apr 2020 label
}
# NOT merged on purpose: milk powder brands (Lakspray, Highland, Anchor,
# Maliban, Pelwatta, "Milk Powder - Local/Imported") are different products;
# Lactogen changed pack size 400g -> 300g in Feb 2024 (see the unit column).


def resolve_truncated(names: pd.Series, min_reports: int = 20) -> dict[str, str]:
    """Map labels that the PDF cut off (e.g. 'Mysore Dhall - (Averag') to the
    full name, when exactly one common name starts with the truncated text."""
    counts = names.value_counts()
    common = [n for n, c in counts.items() if c >= min_reports]
    fixes = {}
    for name, c in counts.items():
        if c >= min_reports:
            continue
        matches = [f for f in common if f != name and f.startswith(name)]
        if len(matches) == 1:
            fixes[name] = matches[0]
    return fixes


# ----------------------------------------------------------------------------
# PDF parsing
# ----------------------------------------------------------------------------

def to_number(tok: str) -> float | None:
    if NA_RE.match(tok):
        return None
    try:
        return float(tok.replace(",", "").rstrip("%"))
    except ValueError:
        return None


def group_rows(words: list[dict], tol: float = 2.5) -> list[list[dict]]:
    """Group words into text lines by their vertical position."""
    rows: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if rows and abs(rows[-1][0]["top"] - w["top"]) <= tol:
            rows[-1].append(w)
        else:
            rows.append([w])
    return [sorted(r, key=lambda w: w["x0"]) for r in rows]


def is_value(tok: str) -> bool:
    return bool(NUM_RE.match(tok) or NA_RE.match(tok))


# Prices always have decimals and changes end in "%"; unit numbers ("100 leaves",
# "1 kg.") and labels ("No 1.") never match, so this finds the table columns
# without relying on the header row.
DECIMAL_RE = re.compile(r"^-?\d[\d,]*\.\d+%?$|^-?\d+%$")


def learn_columns(rows: list[list[dict]]) -> list[float] | None:
    """Right edges of the numeric columns, from rows where every cell is filled.

    Most reports have 7 numeric columns. Some (e.g. Mar-Jun 2020, mid-2021)
    omit the min/max price range and have only 5.
    """
    by_count: dict[int, list[list[float]]] = defaultdict(list)
    for r in rows:
        # Cells start at the first decimal number; after that, "-" and "n.a."
        # are empty cells that still occupy a column.
        start = next((i for i, w in enumerate(r) if DECIMAL_RE.match(w["text"])), None)
        if start is None:
            continue
        vals = [w for w in r[start:] if DECIMAL_RE.match(w["text"]) or NA_RE.match(w["text"])]
        by_count[len(vals)].append([w["x1"] for w in vals])
    for n in (7, 5):
        if len(by_count[n]) >= 3:
            return [statistics.median(col) for col in zip(*by_count[n])]
    return None


def parse_page(page, state: dict):
    """Parse one page. `state` carries the column positions and the current
    parent item across pages (tables can continue onto a header-less page)."""
    words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
    if not words:
        return [], ""                      # blank trailing page
    rows = group_rows(words)

    # Header: the line containing "Item" and "Unit". Data starts below it.
    # Continuation pages have no header: then every line is a candidate row
    # (lines without a unit, e.g. footnotes, are skipped below).
    header_top = float("-inf")
    for r in rows:
        texts = [w["text"] for w in r]
        if "Item" in texts and "Unit" in texts:
            header_top = r[0]["top"]
            break

    cols = learn_columns(rows) or state.get("cols")
    if cols is None:
        return [], "could not locate numeric columns"
    state["cols"] = cols

    first_col_left = cols[0] - 40
    data_rows = [r for r in rows if r[0]["top"] > header_top + 1]

    # Left margin of item labels on this page = most common first-word x0.
    label_x0s = [round(r[0]["x0"]) for r in data_rows if r[0]["x0"] < first_col_left]
    margin = statistics.mode(label_x0s) if label_x0s else 0

    out, problems = [], []
    parent = state.get("parent")
    for r in data_rows:
        label_words = [w for w in r if w["x1"] < first_col_left]
        value_words = [w for w in r if w["x1"] >= first_col_left and is_value(w["text"])]
        if not label_words:
            continue
        text = " ".join(w["text"] for w in label_words)
        m = UNIT_RE.search(text)
        if not m:
            continue                       # sub-header / footnote line
        label = clean_space(text[: m.start()])
        unit = normalise_unit(m.group("unit"))
        if not label:
            continue

        indented = label_words[0]["x0"] > margin + 4
        if (indented or label.lower() in ALWAYS_CHILD) and parent:
            name = f"{parent} - {label}"
        else:
            name = label
            parent = label.split(" - ")[0] if " - " in label else None

        rec = {c: None for c in COLUMNS}
        for w in value_words:
            idx = min(range(len(cols)), key=lambda i: abs(cols[i] - w["x1"]))
            if abs(cols[idx] - w["x1"]) > 15:
                if not NA_RE.match(w["text"]):   # stray "n.a." = empty cell anyway
                    problems.append(f"unplaced value {w['text']!r} on row {name!r}")
                continue
            rec[COLUMNS[idx]] = to_number(w["text"])
        rec.update(item_raw=name, unit=unit)
        out.append(rec)
    state["parent"] = parent
    return out, "; ".join(problems)


def parse_pdf(path: Path):
    records, problems, title = [], [], None
    with pdfplumber.open(path) as pdf:
        state: dict = {}
        for pno, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if title is None:
                tm = TITLE_RE.search(text)
                if tm:
                    title = (int(tm.group(3)), MONTHS.get(tm.group(2).lower()), int(tm.group(1)))
            recs, prob = parse_page(page, state)
            for r in recs:
                r["page"] = pno
            records.extend(recs)
            if prob:
                problems.append(f"page {pno}: {prob}")
    return records, title, problems


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--raw-dir", type=Path, default=root / "data" / "raw")
    ap.add_argument("--out", type=Path, default=root / "data" / "processed" / "weekly_prices.csv")
    args = ap.parse_args(argv)

    report: list[str] = []
    files = sorted(p for p in args.raw_dir.rglob("*.pdf"))

    # One file per (year, month, week). Browser re-downloads like
    # "DCSB-WRP-2025-09-W3 (1).pdf" are skipped if identical to the original.
    chosen: dict[tuple[int, int, int], Path] = {}
    for p in files:
        m = FILE_RE.search(p.name)
        if not m:
            report.append(f"SKIP (unrecognised name): {p}")
            continue
        key = tuple(int(x) for x in m.groups())
        if key in chosen:
            same = sha1(p) == sha1(chosen[key])
            keep, drop = sorted([chosen[key], p], key=lambda q: (len(q.name), q.name))
            chosen[key] = keep
            report.append(f"DUPLICATE {'(identical)' if same else '(DIFFERENT CONTENT!)'}: "
                          f"kept {keep.name}, ignored {drop.name}")
        else:
            chosen[key] = p

    rows = []
    for (y, mth, wk), p in sorted(chosen.items()):
        try:
            recs, title, problems = parse_pdf(p)
        except Exception as e:  # corrupt / non-PDF file
            report.append(f"ERROR {p.name}: {e}")
            continue
        if title and title != (y, mth, wk):
            report.append(f"TITLE MISMATCH {p.name}: PDF title says {title}")
        if not recs:
            report.append(f"NO ROWS {p.name}")
        for pr in problems:
            report.append(f"WARN {p.name} {pr}")
        d = date(y, mth, WEEK_DAY[wk])
        for r in recs:
            r.update(date=d.isoformat(), year=y, month=mth, week=wk,
                     source_file=p.relative_to(args.raw_dir.parent.parent).as_posix())
            rows.append(r)
        print(f"{p.name}: {len(recs)} items", file=sys.stderr)

    df = pd.DataFrame(rows)
    df["item"] = df["item_raw"].replace(ITEM_ALIASES)
    # One row per report counts once when deciding what is "common".
    fixes = resolve_truncated(df.drop_duplicates(["date", "item"])["item"])
    for short, full in sorted(fixes.items()):
        report.append(f"TRUNCATED LABEL {short!r} -> {full!r}")
    df["item"] = df["item"].replace(fixes)
    df = df[["date", "year", "month", "week", "item", "item_raw", "unit",
             "price", "price_prev_week", "price_last_year", "price_min", "price_max",
             "pct_change_week", "pct_change_year", "source_file", "page"]]

    # The same item can appear twice in one report (rare layout glitches);
    # keep the first occurrence.
    dups = df.duplicated(["date", "item"], keep="first")
    if dups.any():
        for _, r in df[dups].iterrows():
            report.append(f"DUP ITEM {r['date']} {r['item']!r} (kept first)")
        df = df[~dups]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    # --- Summary / data-quality report -------------------------------------
    n_reports = df["date"].nunique()
    items = (df.groupby("item")
               .agg(reports=("date", "nunique"), with_price=("price", "count"),
                    first=("date", "min"), last=("date", "max"), units=("unit", lambda s: ",".join(sorted(set(s)))))
               .sort_values("reports", ascending=False))
    summary = [
        f"Reports parsed : {n_reports}",
        f"Rows written   : {len(df)}  ->  {args.out}",
        f"Distinct items : {len(items)}",
        f"Rows with this-week price missing: {df['price'].isna().sum()}",
        "",
        "Items (reports seen / reports with a price / first / last / units):",
    ] + [f"  {i:45s} {r.reports:4d} {r.with_price:4d}  {r['first']}  {r['last']}  {r.units}"
         for i, r in items.iterrows()]

    report_path = args.out.parent / "extraction_report.txt"
    report_path.write_text("\n".join(summary + ["", "Problems:"] + (report or ["  none"])) + "\n",
                           encoding="utf-8")
    print("\n".join(summary[:4]))
    print(f"Problems logged: {len(report)}  ->  {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
