"""SQLite catalog. Models are stored as JSON rows; scalar columns exist for querying."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from travelstudio.core.privacy import PRIVATE_KEY as _PRIVATE_KEY
from travelstudio.core.models import (Analysis, CreativeRecipe, EditDecision, ErrorEvent, FramingRecipe, MediaAsset,
                                      Moment, ProxyRecord, RenderSegment, ReviewDecision, Shot, ShotRelationship,
                                      Timeline, canonical_json)

DB_VERSION = 6

# Ordered, append-only. Never edit a released migration; add a new one.
# A step is a SQL string or a callable(conn); steps must be re-runnable (an older build may reset db_version).
def _m2_inputs_hash(conn) -> None:
    if "inputs_hash" not in {r[1] for r in conn.execute("PRAGMA table_info(jobs)")}:
        conn.execute("ALTER TABLE jobs ADD COLUMN inputs_hash TEXT")


MIGRATIONS: dict[int, list] = {
    2: [_m2_inputs_hash],
    3: [
        "CREATE TABLE IF NOT EXISTS shots(shot_id TEXT PRIMARY KEY, asset_id TEXT NOT NULL, idx INTEGER NOT NULL, data TEXT NOT NULL)",
        "CREATE INDEX IF NOT EXISTS idx_shots_asset ON shots(asset_id, idx)",
        "CREATE TABLE IF NOT EXISTS analyses(analysis_id TEXT PRIMARY KEY, shot_id TEXT NOT NULL, asset_id TEXT NOT NULL, "
        "level TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL, data TEXT NOT NULL)",
        "CREATE INDEX IF NOT EXISTS idx_analyses_shot ON analyses(shot_id, kind)",
        "CREATE TABLE IF NOT EXISTS relationships(a TEXT NOT NULL, b TEXT NOT NULL, kind TEXT NOT NULL, method TEXT NOT NULL, "
        "version TEXT NOT NULL, score REAL NOT NULL, data TEXT NOT NULL, PRIMARY KEY(a, b, kind, method, version))",
        "CREATE INDEX IF NOT EXISTS idx_rel_a ON relationships(a, kind)",
        "CREATE INDEX IF NOT EXISTS idx_rel_b ON relationships(b, kind)",
        "CREATE TABLE IF NOT EXISTS embeddings(shot_id TEXT NOT NULL, provider_id TEXT NOT NULL, provider_version TEXT NOT NULL, "
        "dim INTEGER NOT NULL, vector BLOB NOT NULL, PRIMARY KEY(shot_id, provider_id, provider_version))",
        "CREATE TABLE IF NOT EXISTS upload_audit(id INTEGER PRIMARY KEY AUTOINCREMENT, shot_id TEXT, payload_hash TEXT NOT NULL, "
        "policy_version TEXT NOT NULL, decision TEXT NOT NULL, reason TEXT NOT NULL, face_status TEXT, "
        "provider TEXT NOT NULL, purpose TEXT NOT NULL, n_parts INTEGER NOT NULL DEFAULT 0, "
        "n_bytes INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS cost_ledger(id INTEGER PRIMARY KEY AUTOINCREMENT, provider TEXT NOT NULL, model TEXT NOT NULL, "
        "task TEXT NOT NULL, shot_id TEXT, tokens_in INTEGER NOT NULL, tokens_out INTEGER NOT NULL, "
        "cost_usd REAL NOT NULL, created_at TEXT NOT NULL)",
    ],
    4: [
        "CREATE TABLE IF NOT EXISTS moments(moment_id TEXT PRIMARY KEY, shot_id TEXT NOT NULL, end_shot_id TEXT, "
        "asset_id TEXT NOT NULL, "
        "src_in INTEGER NOT NULL, src_out INTEGER NOT NULL, kind TEXT NOT NULL, salience REAL NOT NULL, data TEXT NOT NULL)",
        "CREATE INDEX IF NOT EXISTS idx_moments_shot ON moments(shot_id)",
        "CREATE INDEX IF NOT EXISTS idx_moments_end_shot ON moments(end_shot_id)",
        "CREATE INDEX IF NOT EXISTS idx_moments_asset ON moments(asset_id, src_in)",
    ],
    # M3 T1: editorial (role=edit) proxies live in their own table, so the analysis rows in `proxies` stay untouched
    5: [
        "CREATE TABLE IF NOT EXISTS edit_proxies(asset_id TEXT PRIMARY KEY, data TEXT NOT NULL)",
    ],
    # M3 T7: editorial contracts. SQLite is canonical; `data` is canonical JSON (A3: same inputs -> identical rows).
    6: [
        "CREATE TABLE IF NOT EXISTS recipes(digest TEXT PRIMARY KEY, recipe_id TEXT NOT NULL, kind TEXT NOT NULL, "
        "version INTEGER NOT NULL, data TEXT NOT NULL)",
        "CREATE INDEX IF NOT EXISTS idx_recipes_kind ON recipes(kind, recipe_id)",
        "CREATE TABLE IF NOT EXISTS timelines(timeline_id TEXT PRIMARY KEY, data TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS edit_decisions(edit_id TEXT PRIMARY KEY, timeline_id TEXT NOT NULL, "
        "track TEXT NOT NULL, seq INTEGER NOT NULL, asset_id TEXT NOT NULL, moment_id TEXT, data TEXT NOT NULL, "
        "UNIQUE(timeline_id, track, seq))",
        "CREATE INDEX IF NOT EXISTS idx_edit_decisions_timeline ON edit_decisions(timeline_id, track, seq)",
        "CREATE INDEX IF NOT EXISTS idx_edit_decisions_asset ON edit_decisions(asset_id)",
        "CREATE TABLE IF NOT EXISTS review_decisions(review_id TEXT PRIMARY KEY, gate TEXT NOT NULL, "
        "created_at TEXT NOT NULL, data TEXT NOT NULL)",
        "CREATE INDEX IF NOT EXISTS idx_reviews_gate ON review_decisions(gate, created_at)",
        "CREATE TABLE IF NOT EXISTS render_segments(segment_key TEXT PRIMARY KEY, timeline_id TEXT NOT NULL, "
        "edit_id TEXT NOT NULL, data TEXT NOT NULL)",
        "CREATE INDEX IF NOT EXISTS idx_render_segments_timeline ON render_segments(timeline_id, edit_id)",
    ],
}



def _scrub(obj):
    """Recursively drop dict keys that look like location data (defence in depth for raw_metadata)."""
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items() if not _PRIVATE_KEY.search(str(k))}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return obj

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS assets(asset_id TEXT PRIMARY KEY, kind TEXT NOT NULL, device TEXT NOT NULL,
    status TEXT NOT NULL, data TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS asset_paths(path TEXT PRIMARY KEY, asset_id TEXT NOT NULL, size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL, online INTEGER NOT NULL DEFAULT 1, last_seen TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_asset_paths_asset ON asset_paths(asset_id);
CREATE TABLE IF NOT EXISTS raw_metadata(asset_id TEXT NOT NULL, tool TEXT NOT NULL, tool_version TEXT NOT NULL,
    data TEXT NOT NULL, PRIMARY KEY(asset_id, tool));
CREATE TABLE IF NOT EXISTS private_metadata(asset_id TEXT PRIMARY KEY, gps_lat REAL, gps_lon REAL, gps_alt REAL);
CREATE TABLE IF NOT EXISTS proxies(asset_id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS thumbnails(asset_id TEXT NOT NULL, kind TEXT NOT NULL, path TEXT NOT NULL,
    PRIMARY KEY(asset_id, kind));
CREATE TABLE IF NOT EXISTS jobs(stage TEXT NOT NULL, job_key TEXT NOT NULL, recipe_version TEXT NOT NULL,
    status TEXT NOT NULL, pid INTEGER, started_at TEXT, finished_at TEXT, outputs TEXT, error TEXT,
    PRIMARY KEY(stage, job_key, recipe_version));
CREATE TABLE IF NOT EXISTS error_events(id INTEGER PRIMARY KEY AUTOINCREMENT, stage TEXT NOT NULL, asset_id TEXT,
    path TEXT, message TEXT NOT NULL, created_at TEXT NOT NULL);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Path) -> sqlite3.Connection:
    """check_same_thread=False: by design only the calling (main) thread writes; worker threads must not use
    this connection."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA_SQL)
    conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('db_version', '1')")
    migrate(conn)
    return conn


def current_version(conn) -> int:
    row = conn.execute("SELECT value FROM meta WHERE key='db_version'").fetchone()
    return int(row["value"]) if row else 1


def migrate(conn) -> int:
    """Bring the catalog to the latest version. Must not be called inside an open transaction."""
    latest = max(MIGRATIONS) if MIGRATIONS else 1
    if current_version(conn) == latest:
        return latest  # fast path: opening a current catalog never takes the write lock
    with tx(conn):  # one write lock for the whole run; version re-read inside so two connections cannot both apply a step
        version = current_version(conn)
        if version > latest:
            raise RuntimeError(f"catalog version {version} is newer than this code ({latest}); upgrade travelstudio")
        for target in sorted(k for k in MIGRATIONS if k > version):
            for step in MIGRATIONS[target]:
                step(conn) if callable(step) else conn.execute(step)
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('db_version', ?)", (str(target),))
            version = target
    return version


@contextmanager
def tx(conn):
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


# --- assets -------------------------------------------------------------------------------------------------
def upsert_asset(conn, asset: MediaAsset) -> None:
    conn.execute(
        "INSERT INTO assets(asset_id, kind, device, status, data, updated_at) VALUES (?,?,?,?,?,?) "
        "ON CONFLICT(asset_id) DO UPDATE SET kind=excluded.kind, device=excluded.device, status=excluded.status, "
        "data=excluded.data, updated_at=excluded.updated_at",
        (asset.asset_id, asset.kind.value, asset.device.value, asset.status.value, asset.model_dump_json(), now_iso()),
    )


def get_asset(conn, asset_id: str) -> MediaAsset | None:
    row = conn.execute("SELECT data FROM assets WHERE asset_id=?", (asset_id,)).fetchone()
    return MediaAsset.model_validate_json(row["data"]) if row else None


def all_assets(conn) -> list[MediaAsset]:
    return [MediaAsset.model_validate_json(r["data"])
            for r in conn.execute("SELECT data FROM assets ORDER BY asset_id")]


# --- paths --------------------------------------------------------------------------------------------------
def path_record(conn, path: str):
    return conn.execute("SELECT * FROM asset_paths WHERE path=?", (path,)).fetchone()


def record_path(conn, path: str, asset_id: str, size: int, mtime_ns: int) -> None:
    conn.execute(
        "INSERT INTO asset_paths(path, asset_id, size, mtime_ns, online, last_seen) VALUES (?,?,?,?,1,?) "
        "ON CONFLICT(path) DO UPDATE SET asset_id=excluded.asset_id, size=excluded.size, "
        "mtime_ns=excluded.mtime_ns, online=1, last_seen=excluded.last_seen",
        (path, asset_id, size, mtime_ns, now_iso()),
    )


def online_paths(conn, asset_id: str) -> list[str]:
    return [r["path"] for r in conn.execute(
        "SELECT path FROM asset_paths WHERE asset_id=? AND online=1 ORDER BY path", (asset_id,))]


def mark_unseen_offline(conn, seen: set[str]) -> int:
    """Marks every online path not in `seen` offline. Call only after a complete scan of all input roots;
    an unmounted root correctly makes its assets offline."""
    with tx(conn):
        conn.execute("CREATE TEMP TABLE IF NOT EXISTS _seen(path TEXT PRIMARY KEY)")
        conn.execute("DELETE FROM _seen")
        conn.executemany("INSERT OR IGNORE INTO _seen(path) VALUES (?)", [(p,) for p in seen])
        cur = conn.execute("UPDATE asset_paths SET online=0 WHERE online=1 AND path NOT IN (SELECT path FROM _seen)")
        return cur.rowcount


# --- metadata -----------------------------------------------------------------------------------------------
def put_raw_metadata(conn, asset_id: str, tool: str, tool_version: str, data: dict) -> None:
    conn.execute("INSERT OR REPLACE INTO raw_metadata(asset_id, tool, tool_version, data) VALUES (?,?,?,?)",
                 (asset_id, tool, tool_version, json.dumps(_scrub(data), sort_keys=True, default=str)))


def get_raw_metadata(conn, asset_id: str, tool: str) -> dict | None:
    row = conn.execute("SELECT data FROM raw_metadata WHERE asset_id=? AND tool=?", (asset_id, tool)).fetchone()
    return json.loads(row["data"]) if row else None


def put_private_gps(conn, asset_id: str, lat, lon, alt) -> None:
    conn.execute("INSERT OR REPLACE INTO private_metadata(asset_id, gps_lat, gps_lon, gps_alt) VALUES (?,?,?,?)",
                 (asset_id, lat, lon, alt))


# --- proxies / thumbnails / errors --------------------------------------------------------------------------
# A proxy's role is where it is stored. `analysis` (the M1/M2 rows, the default) feeds every analysis job and frame
# payload; `edit` (M3) is the editorial look. Rows written before roles existed are analysis proxies.
_PROXY_TABLES = {"analysis": "proxies", "edit": "edit_proxies"}


def _proxy_table(role: str) -> str:
    try:
        return _PROXY_TABLES[role]
    except KeyError:
        raise ValueError(f"unknown proxy role {role!r}; expected one of {sorted(_PROXY_TABLES)}") from None


def put_proxy(conn, record: ProxyRecord, role: str = "analysis") -> None:
    conn.execute(f"INSERT OR REPLACE INTO {_proxy_table(role)}(asset_id, data) VALUES (?,?)",
                 (record.asset_id, record.model_dump_json()))


def get_proxy(conn, asset_id: str, role: str = "analysis") -> ProxyRecord | None:
    row = conn.execute(f"SELECT data FROM {_proxy_table(role)} WHERE asset_id=?", (asset_id,)).fetchone()
    return ProxyRecord.model_validate_json(row["data"]) if row else None


def put_thumbnail(conn, asset_id: str, kind: str, path: str) -> None:
    conn.execute("INSERT OR REPLACE INTO thumbnails(asset_id, kind, path) VALUES (?,?,?)", (asset_id, kind, path))


def thumbnails_for(conn, asset_id: str) -> dict[str, str]:
    return {r["kind"]: r["path"] for r in conn.execute(
        "SELECT kind, path FROM thumbnails WHERE asset_id=? ORDER BY kind", (asset_id,))}


def add_error(conn, stage: str, asset_id: str | None, path: str | None, message: str) -> None:
    conn.execute("INSERT INTO error_events(stage, asset_id, path, message, created_at) VALUES (?,?,?,?,?)",
                 (stage, asset_id, path, message, now_iso()))


def errors(conn) -> list[ErrorEvent]:
    return [ErrorEvent(stage=r["stage"], asset_id=r["asset_id"], path=r["path"], message=r["message"],
                       created_at=datetime.fromisoformat(r["created_at"]))
            for r in conn.execute("SELECT * FROM error_events ORDER BY id")]


# --- shots / analyses (M2) -----------------------------------------------------------------------------------
def replace_shots(conn, asset_id: str, shots: list[Shot]) -> None:
    keep = {s.shot_id for s in shots}
    with tx(conn):
        new_data = {s.shot_id: s.model_dump_json() for s in shots}
        old = {r["shot_id"]: r["data"] for r in conn.execute("SELECT shot_id, data FROM shots WHERE asset_id=?", (asset_id,))}
        # stale = id gone OR content changed (e.g. same src_in, new src_out): derived rows describe the old span
        stale = [sid for sid, d in old.items() if sid not in keep or new_data[sid] != d]
        for sid in stale:
            conn.execute("DELETE FROM analyses WHERE shot_id=?", (sid,))
            conn.execute("DELETE FROM moments WHERE shot_id=? OR end_shot_id=?", (sid, sid))
            # a spans_cut moment whose MIDDLE shot changed also describes the old span
            old_shot = json.loads(old[sid])
            conn.execute("DELETE FROM moments WHERE asset_id=? AND end_shot_id IS NOT NULL AND src_in<? AND src_out>?",
                         (asset_id, old_shot["src_out"], old_shot["src_in"]))
            conn.execute("DELETE FROM embeddings WHERE shot_id=?", (sid,))
            conn.execute("DELETE FROM relationships WHERE a=? OR b=?", (sid, sid))
        conn.execute("DELETE FROM shots WHERE asset_id=?", (asset_id,))
        for s in shots:
            conn.execute("INSERT INTO shots(shot_id, asset_id, idx, data) VALUES (?,?,?,?)",
                         (s.shot_id, s.asset_id, s.index, s.model_dump_json()))


def shots_for(conn, asset_id: str) -> list[Shot]:
    return [Shot.model_validate_json(r["data"]) for r in
            conn.execute("SELECT data FROM shots WHERE asset_id=? ORDER BY idx", (asset_id,))]


def all_shots(conn) -> list[Shot]:
    return [Shot.model_validate_json(r["data"]) for r in conn.execute("SELECT data FROM shots ORDER BY asset_id, idx")]


def get_shot(conn, shot_id: str) -> Shot | None:
    r = conn.execute("SELECT data FROM shots WHERE shot_id=?", (shot_id,)).fetchone()
    return Shot.model_validate_json(r["data"]) if r else None


def put_moment(conn, m: Moment) -> None:
    first = get_shot(conn, m.shot_id)
    last = get_shot(conn, m.end_shot_id) if m.end_shot_id else first
    if first is None or last is None or first.asset_id != m.asset_id or last.asset_id != m.asset_id:
        raise ValueError(f"moment {m.moment_id}: unknown parent shot")
    if last.index < first.index:
        raise ValueError(f"moment {m.moment_id}: end shot precedes start shot")
    chain = [r["data"] for r in conn.execute(
        "SELECT data FROM shots WHERE asset_id=? AND idx BETWEEN ? AND ? ORDER BY idx",
        (m.asset_id, first.index, last.index))]
    chain = [Shot.model_validate_json(d) for d in chain]
    if len(chain) != last.index - first.index + 1 or any(a.src_out != b.src_in for a, b in zip(chain, chain[1:])):
        raise ValueError(f"moment {m.moment_id}: parent shots are not contiguous")
    if m.src_in < first.src_in or m.src_out > last.src_out:
        raise ValueError(f"moment {m.moment_id}: [{m.src_in},{m.src_out}) lies outside shots "
                         f"[{first.src_in},{last.src_out})")
    conn.execute("INSERT OR REPLACE INTO moments(moment_id, shot_id, end_shot_id, asset_id, src_in, src_out, kind, "
                 "salience, data) VALUES (?,?,?,?,?,?,?,?,?)",
                 (m.moment_id, m.shot_id, m.end_shot_id, m.asset_id, m.src_in, m.src_out, m.kind, m.salience,
                  m.model_dump_json()))


def _moments(rows) -> list[Moment]:
    return [Moment.model_validate_json(r["data"]) for r in rows]


def moments_for_shot(conn, shot_id: str) -> list[Moment]:
    return _moments(conn.execute("SELECT data FROM moments WHERE shot_id=? ORDER BY src_in, src_out", (shot_id,)))


def moments_for_asset(conn, asset_id: str) -> list[Moment]:
    return _moments(conn.execute("SELECT data FROM moments WHERE asset_id=? ORDER BY src_in, src_out", (asset_id,)))


def moments_in_range(conn, asset_id: str, f0: int, f1: int) -> list[Moment]:
    """Moments overlapping [f0, f1), ordered by src_in."""
    return _moments(conn.execute("SELECT data FROM moments WHERE asset_id=? AND src_in<? AND src_out>? "
                                 "ORDER BY src_in, src_out, moment_id", (asset_id, f1, f0)))


def all_moments(conn) -> list[Moment]:
    return _moments(conn.execute("SELECT data FROM moments ORDER BY asset_id, src_in, src_out"))


def put_analysis(conn, a: Analysis) -> None:
    conn.execute("INSERT OR REPLACE INTO analyses(analysis_id, shot_id, asset_id, level, kind, status, data) "
                 "VALUES (?,?,?,?,?,?,?)",
                 (a.analysis_id, a.shot_id, a.asset_id, a.level, a.kind, a.status, a.model_dump_json()))


def get_analysis(conn, shot_id: str, kind: str) -> Analysis | None:
    r = conn.execute("SELECT data FROM analyses WHERE shot_id=? AND kind=?", (shot_id, kind)).fetchone()
    return Analysis.model_validate_json(r["data"]) if r else None


def analyses_for(conn, shot_id: str) -> list[Analysis]:
    return [Analysis.model_validate_json(r["data"]) for r in
            conn.execute("SELECT data FROM analyses WHERE shot_id=? ORDER BY kind", (shot_id,))]


# --- graph / embeddings ------------------------------------------------------------------------------------
def put_relationship(conn, r: ShotRelationship) -> None:
    conn.execute("INSERT OR REPLACE INTO relationships(a, b, kind, method, version, score, data) VALUES (?,?,?,?,?,?,?)",
                 (r.a, r.b, r.kind, r.method, r.version, r.score, r.model_dump_json()))


def relationships(conn, shot_id: str | None = None, kind: str | None = None) -> list[ShotRelationship]:
    q, args = "SELECT data FROM relationships WHERE 1=1", []
    if shot_id is not None:
        q += " AND (a=? OR b=?)"
        args += [shot_id, shot_id]
    if kind is not None:
        q += " AND kind=?"
        args.append(kind)
    return [ShotRelationship.model_validate_json(r["data"]) for r in conn.execute(q + " ORDER BY a, b, kind, method, version", args)]


def put_embedding(conn, shot_id: str, provider_id: str, version: str, vector) -> None:
    v = np.asarray(vector, dtype="<f4")
    conn.execute("INSERT OR REPLACE INTO embeddings(shot_id, provider_id, provider_version, dim, vector) "
                 "VALUES (?,?,?,?,?)", (shot_id, provider_id, version, int(v.size), v.tobytes()))


def embeddings(conn, provider_id: str, version: str) -> dict:
    return {r["shot_id"]: np.frombuffer(r["vector"], dtype="<f4").copy() for r in conn.execute(
        "SELECT shot_id, vector FROM embeddings WHERE provider_id=? AND provider_version=?", (provider_id, version))}


# --- privacy audit + cost ledger ---------------------------------------------------------------------------
def add_audit(conn, shot_id, payload_hash, policy_version, decision, reason, face_status, provider, purpose,
              n_parts: int = 0, n_bytes: int = 0) -> None:
    """Audit trail : what media, to which provider, for what purpose, when."""
    conn.execute("INSERT INTO upload_audit(shot_id, payload_hash, policy_version, decision, reason, face_status, "
                 "provider, purpose, n_parts, n_bytes, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                 (shot_id, payload_hash, policy_version, decision, reason, face_status, provider, purpose,
                  n_parts, n_bytes, now_iso()))


def record_media_view(conn, provider: str, purpose: str, refs: list[str]) -> int:
    """Direct inspection of owner media by an assistant (e.g. Claude reading a thumbnail): one audit row per file."""
    with tx(conn):
        for ref in refs:
            payload_hash, n_bytes, reason = ref, 0, "direct inspection"
            fp = Path(ref)
            if fp.is_file():
                payload_hash = "sha256:" + hashlib.sha256(fp.read_bytes()).hexdigest()
                n_bytes = fp.stat().st_size
                reason = f"direct inspection: {ref}"
            add_audit(conn, None, payload_hash, "owner_authorization", "allow", reason, None,
                      provider, purpose, 1, n_bytes)
    return len(refs)


def audits(conn) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM upload_audit ORDER BY id")]


def add_cost(conn, provider, model, task, shot_id, tokens_in, tokens_out, cost_usd) -> None:
    conn.execute("INSERT INTO cost_ledger(provider, model, task, shot_id, tokens_in, tokens_out, cost_usd, created_at) "
                 "VALUES (?,?,?,?,?,?,?,?)", (provider, model, task, shot_id, tokens_in, tokens_out, cost_usd, now_iso()))


def cost_total(conn) -> float:
    return float(conn.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM cost_ledger").fetchone()[0])


# --- editorial (M3 T7) ---------------------------------------------------------------------------------------
def put_recipe(conn, recipe: CreativeRecipe | FramingRecipe) -> str:
    """Content-addressed and immutable: the same content always maps to one row (the first provenance is kept).
    Returns the digest (for framing recipes, the T8 FramingRecipe digest)."""
    if isinstance(recipe, FramingRecipe):
        recipe = CreativeRecipe.from_framing(recipe)
    digest = recipe.digest()
    conn.execute("INSERT OR IGNORE INTO recipes(digest, recipe_id, kind, version, data) VALUES (?,?,?,?,?)",
                 (digest, recipe.recipe_id, recipe.kind, recipe.version, canonical_json(recipe)))
    return digest


def get_recipe(conn, digest: str) -> CreativeRecipe | None:
    r = conn.execute("SELECT data FROM recipes WHERE digest=?", (digest,)).fetchone()
    return CreativeRecipe.model_validate_json(r["data"]) if r else None


def list_recipes(conn, kind: str | None = None) -> list[CreativeRecipe]:
    q, args = "SELECT data FROM recipes", []
    if kind is not None:
        q, args = q + " WHERE kind=?", [kind]
    return [CreativeRecipe.model_validate_json(r["data"])
            for r in conn.execute(q + " ORDER BY kind, recipe_id, digest", args)]


def put_timeline(conn, t: Timeline) -> None:
    conn.execute("INSERT OR REPLACE INTO timelines(timeline_id, data) VALUES (?,?)", (t.timeline_id, canonical_json(t)))


def get_timeline(conn, timeline_id: str) -> Timeline | None:
    r = conn.execute("SELECT data FROM timelines WHERE timeline_id=?", (timeline_id,)).fetchone()
    return Timeline.model_validate_json(r["data"]) if r else None


def list_timelines(conn) -> list[Timeline]:
    return [Timeline.model_validate_json(r["data"]) for r in conn.execute("SELECT data FROM timelines ORDER BY timeline_id")]


def replace_edit_decisions(conn, timeline_id: str, decisions: list[EditDecision]) -> None:
    """Atomically replace a timeline's events (the EDL is regenerated as a whole; rows are canonical JSON)."""
    if get_timeline(conn, timeline_id) is None:
        raise ValueError(f"unknown timeline {timeline_id}")
    foreign = sorted({d.timeline_id for d in decisions} - {timeline_id})
    if foreign:
        raise ValueError(f"decisions for timeline(s) {foreign} cannot be stored under {timeline_id}")
    with tx(conn):
        conn.execute("DELETE FROM edit_decisions WHERE timeline_id=?", (timeline_id,))
        for d in sorted(decisions, key=lambda x: (x.track, x.seq)):
            conn.execute("INSERT INTO edit_decisions(edit_id, timeline_id, track, seq, asset_id, moment_id, data) "
                         "VALUES (?,?,?,?,?,?,?)",
                         (d.edit_id, d.timeline_id, d.track, d.seq, d.asset_id, d.moment_id, canonical_json(d)))


def edit_decisions_for(conn, timeline_id: str, track: str | None = None) -> list[EditDecision]:
    q, args = "SELECT data FROM edit_decisions WHERE timeline_id=?", [timeline_id]
    if track is not None:
        q, args = q + " AND track=?", args + [track]
    return [EditDecision.model_validate_json(r["data"]) for r in conn.execute(q + " ORDER BY track, seq", args)]


def get_edit_decision(conn, edit_id: str) -> EditDecision | None:
    r = conn.execute("SELECT data FROM edit_decisions WHERE edit_id=?", (edit_id,)).fetchone()
    return EditDecision.model_validate_json(r["data"]) if r else None


def put_review(conn, r: ReviewDecision) -> None:
    """Append-only: an owner decision is never rewritten; a new decision is a new row (latest per gate wins)."""
    try:
        conn.execute("INSERT INTO review_decisions(review_id, gate, created_at, data) VALUES (?,?,?,?)",
                     (r.review_id, r.gate, r.created_at.isoformat(), canonical_json(r)))
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"review {r.review_id} already exists (reviews are append-only)") from exc


def reviews(conn, gate: str | None = None) -> list[ReviewDecision]:
    q, args = "SELECT data FROM review_decisions", []
    if gate is not None:
        q, args = q + " WHERE gate=?", [gate]
    rows = [ReviewDecision.model_validate_json(r["data"]) for r in conn.execute(q, args)]
    return sorted(rows, key=lambda x: (x.created_at, x.review_id))


def latest_review(conn, gate: str, subject_id: str) -> ReviewDecision | None:
    from travelstudio.editorial.validation import approval_state
    return approval_state(reviews(conn, gate), gate, subject_id)


def put_render_segment(conn, s: RenderSegment) -> None:
    conn.execute("INSERT OR REPLACE INTO render_segments(segment_key, timeline_id, edit_id, data) VALUES (?,?,?,?)",
                 (s.segment_key, s.timeline_id, s.edit_id, canonical_json(s)))


def get_render_segment(conn, segment_key: str) -> RenderSegment | None:
    r = conn.execute("SELECT data FROM render_segments WHERE segment_key=?", (segment_key,)).fetchone()
    return RenderSegment.model_validate_json(r["data"]) if r else None


def render_segments_for(conn, timeline_id: str) -> list[RenderSegment]:
    return [RenderSegment.model_validate_json(r["data"]) for r in conn.execute(
        "SELECT data FROM render_segments WHERE timeline_id=? ORDER BY edit_id, segment_key", (timeline_id,))]
