# scripts/export_catboost_dataset.py
from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ------------------------------------------------------------
# CatBoost categoricals (as per your TZ)
# ------------------------------------------------------------

CAT_FEATURES = ["symbol", "scenario", "liquidity_tier", "htf_trend", "vol_regime"]


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export CatBoost dataset from GradientStore SQLite (episodes + outcomes)."
    )
    p.add_argument(
        "--db",
        default=os.environ.get("GB_DB_PATH") or os.environ.get("GRADIENT_STORE_DB_PATH") or "data/gradient_store.sqlite",
        help="Path to gradient_store SQLite DB (default: data/gradient_store.sqlite or env GB_DB_PATH).",
    )
    p.add_argument(
        "--out",
        default="data/catboost_dataset.csv",
        help="Output CSV path.",
    )
    p.add_argument(
        "--only-done",
        action="store_true",
        help="Export only labeled episodes (episodes.label_status='done').",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit rows (0 = no limit).",
    )
    p.add_argument(
        "--include-payload",
        action="store_true",
        help="Include payload_json column (large). Off by default.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Print some diagnostics.",
    )
    return p.parse_args(argv)


def _query_rows(
    conn: sqlite3.Connection,
    *,
    only_done: bool,
    limit: int,
    include_payload: bool,
) -> Iterable[sqlite3.Row]:
    """
    Join episodes + outcomes.
    We keep it schema-tolerant: if some outcomes fields are missing, it still works (NULLs).
    """
    where = []
    params: List[Any] = []

    if only_done:
        where.append("e.label_status = 'done'")

    where_sql = ("WHERE " + " AND ".join(where)) if where else ""
    limit_sql = "LIMIT ?" if limit and limit > 0 else ""

    if limit_sql:
        params.append(int(limit))

    # NOTE: outcomes may be empty; LEFT JOIN is required.
    # Include payload_json only if requested (to keep CSV smaller).
    payload_sql = ", e.payload_json AS payload_json" if include_payload else ""

    sql = f"""
    SELECT
      e.episode_id,
      e.symbol,
      e.scenario,
      e.timestamp_ms,
      e.ts_iso,
      e.score,
      e.features_version,
      e.created_at,
      e.source,

      e.liquidity_tier,
      e.htf_trend,
      e.vol_regime,
      e.market_regime,
      e.spread_risk,
      e.data_quality,
      e.spot_available,

      e.price,
      e.ret_5m,
      e.oi_change_60m,
      e.oi_zscore,
      e.vol_spike_5m,
      e.vol_spike_15m,
      e.liq_long_1m_usdt,
      e.liq_short_1m_usdt,
      e.depth_refill_rate,

      e.fund_market_cap_usd,
      e.fund_fdv_usd,
      e.fund_age_days,
      e.fund_rank,
      e.fund_volume_24h_quote_usd,

      e.ctx_btc_ret_5m,
      e.ctx_alt_btc_divergence_1h,
      e.ctx_correlation_short_window,

      e.label_status,

      o.entry_price,
      o.close_4h,
      o.realized_ret_4h,
      o.max_up_4h,
      o.max_down_4h,
      o.close_24h,
      o.realized_ret_24h,
      o.max_up_24h,
      o.max_down_24h
      {payload_sql}
    FROM episodes e
    LEFT JOIN outcomes o
      ON o.episode_id = e.episode_id
    {where_sql}
    ORDER BY e.timestamp_ms ASC
    {limit_sql}
    """

    cur = conn.execute(sql, params)
    for r in cur:
        yield r


def _rows_to_csv(
    rows: Iterable[sqlite3.Row],
    out_path: Path,
    *,
    verbose: bool,
) -> int:
    _ensure_parent(out_path)

    first_row: Optional[sqlite3.Row] = None
    buf: List[sqlite3.Row] = []

    # We need header. Peek first.
    for r in rows:
        first_row = r
        buf.append(r)
        break

    if first_row is None:
        if verbose:
            print("No rows to export.")
        # Write an empty file with minimal header for convenience
        with out_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episode_id"])
        return 0

    headers = list(first_row.keys())

    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()

        count = 0

        def _write_row(row: sqlite3.Row) -> None:
            nonlocal count
            d = dict(row)

            # Normalize None -> empty for CSV readability
            for k, v in list(d.items()):
                if v is None:
                    d[k] = ""
                elif isinstance(v, (dict, list)):
                    d[k] = json.dumps(v, ensure_ascii=False)
            w.writerow(d)
            count += 1

        for r in buf:
            _write_row(r)

        for r in rows:
            _write_row(r)

    if verbose:
        print(f"Wrote {count} rows to {out_path}")
        print("CatBoost categoricals (CAT_FEATURES):", CAT_FEATURES)

    return count


def _print_schema_hint(conn: sqlite3.Connection) -> None:
    try:
        cur = conn.execute("PRAGMA table_info(episodes)")
        cols = [row["name"] for row in cur.fetchall()]
        print("episodes columns:", cols)
    except Exception:
        pass
    try:
        cur = conn.execute("PRAGMA table_info(outcomes)")
        cols = [row["name"] for row in cur.fetchall()]
        print("outcomes columns:", cols)
    except Exception:
        pass


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)

    db_path = str(args.db)
    out_path = Path(str(args.out))

    if not Path(db_path).exists():
        print(f"DB not found: {db_path}", file=sys.stderr)
        return 2

    conn = _connect(db_path)
    try:
        if args.verbose:
            _print_schema_hint(conn)

        rows = _query_rows(
            conn,
            only_done=bool(args.only_done),
            limit=int(args.limit),
            include_payload=bool(args.include_payload),
        )

        n = _rows_to_csv(rows, out_path, verbose=bool(args.verbose))
        if args.verbose:
            print(f"Done. Exported rows: {n}")
        return 0
    finally:
        try:
            conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
