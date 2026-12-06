"""Report tables as plain SQL: each sql/<name>.sql is one SELECT over the views below, run by
DuckDB straight on the Parquet files and saved as data/gold/<name>.parquet."""

from pathlib import Path

import duckdb

from pitchline.adapters.statsbomb import LINEUPS_DIR, MATCHES_FILE, SILVER_DIR
from pitchline.metrics.actions import (
    ACTIONS_FILE,
    EVENT_CONTEXT_FILE,
    EVENTS_EXTRA_FILE,
    POSSESSIONS_FILE,
)

SQL_DIR = Path(__file__).with_name("sql")
GOLD_DIR = ACTIONS_FILE.parent
VIEWS = {  # name in SQL -> Parquet file(s)
    "events": SILVER_DIR / "*.parquet",
    "lineups": LINEUPS_DIR / "*.parquet",
    "matches": MATCHES_FILE.parent / "*.parquet",  # one file per source
    "actions": ACTIONS_FILE,
    "possessions": POSSESSIONS_FILE,
    "events_extra": EVENTS_EXTRA_FILE,  # events that aren't SPADL actions (pressures, ...)
    "event_context": EVENT_CONTEXT_FILE,  # each event's surroundings, from 360 freeze frames
}


def run(sql_dir: Path = SQL_DIR, gold_dir: Path = GOLD_DIR) -> list[Path]:
    """Run every .sql file in `sql_dir` and write its result to `gold_dir`; return the paths."""
    con = duckdb.connect()  # in memory: the views only point at the files
    for name, path in VIEWS.items():
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path}')")
    written = []
    for sql in sorted(sql_dir.glob("*.sql")):
        path = gold_dir / f"{sql.stem}.parquet"
        tmp = path.with_suffix(".tmp")
        query = sql.read_text().strip().removesuffix(";")  # COPY wraps it, so no ';' inside
        con.execute(f"COPY ({query}) TO '{tmp}' (FORMAT parquet)")
        tmp.replace(path)  # atomic, as in the other layers
        written.append(path)
    return written


if __name__ == "__main__":
    print(*run(), sep="\n")
