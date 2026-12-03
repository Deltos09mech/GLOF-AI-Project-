"""Tiny DB layer: SQLite locally, PostgreSQL on Render (set DATABASE_URL)."""
import os, sqlite3
URL = os.environ.get("DATABASE_URL", "")
PG = URL.startswith(("postgres://", "postgresql://"))
if PG:
    import psycopg2, psycopg2.extras
PH = "%s" if PG else "?"
SQLITE_PATH = os.environ.get("SQLITE_PATH", "data/users.db")

def _conn():
    if PG: return psycopg2.connect(URL)
    os.makedirs(os.path.dirname(SQLITE_PATH) or ".", exist_ok=True)
    c = sqlite3.connect(SQLITE_PATH); c.row_factory = sqlite3.Row; return c

def run(sql, args=(), fetch=None, insert=False):
    sql = sql.replace("?", PH); c = _conn()
    try:
        cur = c.cursor(cursor_factory=psycopg2.extras.RealDictCursor) if PG else c.cursor()
        if insert and PG: sql += " RETURNING id"
        cur.execute(sql, args); out = None
        if insert: out = cur.fetchone()["id"] if PG else cur.lastrowid
        elif fetch == "one":
            r = cur.fetchone(); out = dict(r) if r else None
        elif fetch == "all": out = [dict(r) for r in cur.fetchall()]
        c.commit(); return out
    finally: c.close()

def init():
    pk = "SERIAL PRIMARY KEY" if PG else "INTEGER PRIMARY KEY AUTOINCREMENT"
    dbl = "DOUBLE PRECISION" if PG else "REAL"
    run(f"CREATE TABLE IF NOT EXISTS users(id {pk}, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, "
        f"phone TEXT, home_lat {dbl}, home_lon {dbl}, created_at TEXT NOT NULL, last_login TEXT)")
    run(f"CREATE TABLE IF NOT EXISTS location_checks(id {pk}, user_id INTEGER NOT NULL, lat {dbl}, lon {dbl}, "
        f"status TEXT, top_lake TEXT, checked_at TEXT NOT NULL)")
