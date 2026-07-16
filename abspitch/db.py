"""Database layer — SQLite + sqlite-vec for track/artist embeddings."""

from __future__ import annotations

import json
import sqlite3
import struct
from pathlib import Path

import sqlite_vec

DIMENSIONS = 1024


def _connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path: str | Path) -> sqlite3.Connection:
    """Create tables if they don't exist and return the connection."""
    conn = _connect(db_path)

    # -- Metadata tables -------------------------------------------------------
    conn.execute("""
        CREATE TABLE IF NOT EXISTS tracks (
            subsonic_id TEXT PRIMARY KEY,
            title       TEXT NOT NULL,
            album_name  TEXT NOT NULL,
            artist_id   TEXT NOT NULL,
            artist_name TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_tracks_artist
        ON tracks(artist_id)
    """)

    # Mapping artist_id -> integer rowid for vec0
    conn.execute("""
        CREATE TABLE IF NOT EXISTS artists (
            rowid     INTEGER PRIMARY KEY AUTOINCREMENT,
            artist_id TEXT UNIQUE NOT NULL
        )
    """)

    # -- Vector tables ---------------------------------------------------------
    # Track embeddings: rowid matches tracks via a separate mapping table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS track_vec_map (
            vec_rowid   INTEGER PRIMARY KEY AUTOINCREMENT,
            subsonic_id TEXT UNIQUE NOT NULL
        )
    """)
    conn.executescript(f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS track_embeddings USING vec0(
            embedding float[{DIMENSIONS}] distance_metric=cosine
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS artist_embeddings USING vec0(
            embedding float[{DIMENSIONS}] distance_metric=cosine
        );
    """)

    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _vec_json(embedding: list[float]) -> str:
    """Serialize embedding to JSON for vec0 INSERT."""
    return json.dumps(embedding)


def _vec_decode(blob: bytes) -> list[float]:
    """Decode a binary float32 blob returned by vec0 into a Python list."""
    n = len(blob) // 4
    return list(struct.unpack(f"<{n}f", blob))



def _artist_rowid(conn: sqlite3.Connection, artist_id: str, *, create: bool = False) -> int | None:
    row = conn.execute("SELECT rowid FROM artists WHERE artist_id = ?", (artist_id,)).fetchone()
    if row:
        return row[0]
    if create:
        cur = conn.execute("INSERT INTO artists (artist_id) VALUES (?)", (artist_id,))
        return cur.lastrowid
    return None


def artist_exists(conn: sqlite3.Connection, artist_id: str) -> bool:
    """Return True if the artist_id is present in the database."""
    return _artist_rowid(conn, artist_id) is not None



# ---------------------------------------------------------------------------
# Track CRUD
# ---------------------------------------------------------------------------

def insert_track(
    conn: sqlite3.Connection,
    subsonic_id: str,
    title: str,
    album_name: str,
    artist_id: str,
    artist_name: str,
    embedding: list[float],
) -> None:
    """Insert or replace a track and its embedding, then refresh the artist vector."""
    # If the track already exists, remove the old embedding first
    old = conn.execute("SELECT vec_rowid FROM track_vec_map WHERE subsonic_id = ?", (subsonic_id,)).fetchone()
    if old:
        vec_rowid = old[0]
        conn.execute("DELETE FROM track_embeddings WHERE rowid = ?", (vec_rowid,))
    else:
        # Insert into track_vec_map to generate a new vec_rowid
        cur = conn.execute(
            "INSERT INTO track_vec_map (subsonic_id) VALUES (?)",
            (subsonic_id,),
        )
        vec_rowid = cur.lastrowid

    conn.execute(
        "INSERT OR REPLACE INTO tracks (subsonic_id, title, album_name, artist_id, artist_name) VALUES (?, ?, ?, ?, ?)",
        (subsonic_id, title, album_name, artist_id, artist_name),
    )
    conn.execute(
        "INSERT INTO track_embeddings (rowid, embedding) VALUES (?, ?)",
        (vec_rowid, _vec_json(embedding)),
    )
    _refresh_artist_embedding(conn, artist_id)
    conn.commit()


def delete_track(conn: sqlite3.Connection, subsonic_id: str) -> bool:
    """Delete a track and its embedding. Returns True if found."""
    row = conn.execute(
        "SELECT t.artist_id, m.vec_rowid FROM tracks t JOIN track_vec_map m ON t.subsonic_id = m.subsonic_id WHERE t.subsonic_id = ?",
        (subsonic_id,),
    ).fetchone()
    if not row:
        return False
    artist_id, vec_rowid = row

    conn.execute("DELETE FROM track_embeddings WHERE rowid = ?", (vec_rowid,))
    conn.execute("DELETE FROM track_vec_map WHERE subsonic_id = ?", (subsonic_id,))
    conn.execute("DELETE FROM tracks WHERE subsonic_id = ?", (subsonic_id,))
    _refresh_artist_embedding(conn, artist_id)
    conn.commit()
    return True


def get_all_tracks(conn: sqlite3.Connection, limit: int = 50, offset: int = 0) -> list[dict]:
    rows = conn.execute(
        "SELECT subsonic_id, title, album_name, artist_id, artist_name FROM tracks LIMIT ? OFFSET ?",
        (limit, offset),
    ).fetchall()
    return [
        dict(zip(("subsonic_id", "title", "album_name", "artist_id", "artist_name"), r))
        for r in rows
    ]


def get_track(conn: sqlite3.Connection, subsonic_id: str) -> dict | None:
    row = conn.execute(
        "SELECT subsonic_id, title, album_name, artist_id, artist_name FROM tracks WHERE subsonic_id = ?",
        (subsonic_id,),
    ).fetchone()
    if not row:
        return None
    return dict(zip(("subsonic_id", "title", "album_name", "artist_id", "artist_name"), row))



def track_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]


def track_exists(conn: sqlite3.Connection, subsonic_id: str) -> bool:
    """Return True if the track (subsonic_id) exists in the database."""
    row = conn.execute("SELECT 1 FROM tracks WHERE subsonic_id = ?", (subsonic_id,)).fetchone()
    return row is not None



# ---------------------------------------------------------------------------
# Similarity queries
# ---------------------------------------------------------------------------

def get_neighbor_tracks(
    conn: sqlite3.Connection,
    subsonic_id: str,
    limit: int = 20,
    deduplicate: bool = False,
) -> list[dict]:
    """Return the nearest tracks to *subsonic_id* by cosine distance."""
    vec_row = conn.execute(
        "SELECT vec_rowid FROM track_vec_map WHERE subsonic_id = ?", (subsonic_id,)
    ).fetchone()
    if not vec_row:
        return []

    embedding = conn.execute(
        "SELECT embedding FROM track_embeddings WHERE rowid = ?", (vec_row[0],)
    ).fetchone()
    if not embedding:
        return []

    # If deduplicating, retrieve a larger candidate pool to avoid underfilling.
    k_val = (limit * 5) + 1 if deduplicate else limit + 1

    # KNN query — k_val because the query track itself will appear as distance=0
    rows = conn.execute(
        """
        SELECT te.rowid, te.distance
        FROM track_embeddings te
        WHERE te.embedding MATCH ?
          AND k = ?
        ORDER BY te.distance
        """,
        (embedding[0], k_val),
    ).fetchall()

    seen = set()
    if deduplicate:
        seed_meta = conn.execute(
            "SELECT artist_id, title FROM tracks WHERE subsonic_id = ?", (subsonic_id,)
        ).fetchone()
        if seed_meta:
            seen.add((seed_meta[0], seed_meta[1].lower().strip()))

    results = []
    for rowid, distance in rows:
        map_row = conn.execute("SELECT subsonic_id FROM track_vec_map WHERE vec_rowid = ?", (rowid,)).fetchone()
        if not map_row or map_row[0] == subsonic_id:
            continue
        meta = conn.execute(
            "SELECT subsonic_id, title, album_name, artist_id, artist_name FROM tracks WHERE subsonic_id = ?",
            (map_row[0],),
        ).fetchone()
        if meta:
            track_data = {
                **dict(zip(("subsonic_id", "title", "album_name", "artist_id", "artist_name"), meta)),
                "distance": distance,
            }
            if deduplicate:
                key = (track_data["artist_id"], track_data["title"].lower().strip())
                if key in seen:
                    continue
                seen.add(key)
            results.append(track_data)
    return results[:limit]


def get_neighbor_tracks_by_artists(
    conn: sqlite3.Connection,
    subsonic_id: str,
    artist_ids: list[str],
    limit: int = 100,
    deduplicate: bool = False,
) -> list[dict]:
    """KNN search on tracks, post-filtered to the given artist_ids."""
    # We over-fetch and filter since vec0 metadata columns can't filter on
    # joined tables. A generous multiplier keeps it practical.
    raw = get_neighbor_tracks(conn, subsonic_id, limit=limit * 5, deduplicate=deduplicate)
    filtered = [r for r in raw if r["artist_id"] in set(artist_ids)]
    return filtered[:limit]


def get_neighbor_artists(conn: sqlite3.Connection, artist_id: str, limit: int = 20) -> list[dict]:
    """Return the nearest artists by averaged track embeddings."""
    a_rowid = _artist_rowid(conn, artist_id)
    if a_rowid is None:
        return []

    embedding = conn.execute(
        "SELECT embedding FROM artist_embeddings WHERE rowid = ?", (a_rowid,)
    ).fetchone()
    if not embedding:
        return []

    rows = conn.execute(
        """
        SELECT ae.rowid, ae.distance
        FROM artist_embeddings ae
        WHERE ae.embedding MATCH ?
          AND k = ?
        ORDER BY ae.distance
        """,
        (embedding[0], limit + 1),
    ).fetchall()

    results = []
    for rowid, distance in rows:
        art = conn.execute("SELECT artist_id FROM artists WHERE rowid = ?", (rowid,)).fetchone()
        if not art or art[0] == artist_id:
            continue
        results.append({"artist_id": art[0], "distance": distance})
    return results[:limit]


# ---------------------------------------------------------------------------
# Sonic path — greedy walk from start to end via nearest neighbours
# ---------------------------------------------------------------------------

def get_sonic_path(
    conn: sqlite3.Connection,
    start_id: str,
    end_id: str,
    max_steps: int = 30,
) -> list[dict]:
    """
    Build a path from *start_id* to *end_id* by greedily stepping through
    nearest neighbours that are closest to the destination embedding.
    """
    # Resolve destination embedding
    end_vec_row = conn.execute("SELECT vec_rowid FROM track_vec_map WHERE subsonic_id = ?", (end_id,)).fetchone()
    if not end_vec_row:
        return []
    end_embedding = conn.execute("SELECT embedding FROM track_embeddings WHERE rowid = ?", (end_vec_row[0],)).fetchone()
    if not end_embedding:
        return []

    visited: set[str] = set()
    path: list[dict] = []

    current_id = start_id
    for _ in range(max_steps):
        meta = conn.execute(
            "SELECT subsonic_id, title, album_name, artist_id, artist_name FROM tracks WHERE subsonic_id = ?",
            (current_id,),
        ).fetchone()
        if not meta:
            break
        path.append(dict(zip(("subsonic_id", "title", "album_name", "artist_id", "artist_name"), meta)))
        visited.add(current_id)

        if current_id == end_id:
            break

        # Get neighbours of current track
        neighbours = get_neighbor_tracks(conn, current_id, limit=50)
        if not neighbours:
            break

        # Score each neighbour by distance to the destination
        best = None
        best_dist = float("inf")
        for n in neighbours:
            if n["subsonic_id"] in visited:
                continue
            n_vec = conn.execute(
                "SELECT m.vec_rowid FROM track_vec_map m WHERE m.subsonic_id = ?",
                (n["subsonic_id"],),
            ).fetchone()
            if not n_vec:
                continue
            n_emb = conn.execute("SELECT embedding FROM track_embeddings WHERE rowid = ?", (n_vec[0],)).fetchone()
            if not n_emb:
                continue
            dist = conn.execute(
                "SELECT vec_distance_cosine(?, ?)", (n_emb[0], end_embedding[0])
            ).fetchone()[0]
            if dist < best_dist:
                best_dist = dist
                best = n["subsonic_id"]

        if best is None:
            break
        current_id = best

    return path


# ---------------------------------------------------------------------------
# Artist embedding maintenance
# ---------------------------------------------------------------------------

def _refresh_artist_embedding(conn: sqlite3.Connection, artist_id: str) -> None:
    """
    Recompute and upsert the artist embedding as the element-wise average of
    all their track embeddings.
    """
    track_rowids = conn.execute(
        """
        SELECT m.vec_rowid
        FROM tracks t
        JOIN track_vec_map m ON t.subsonic_id = m.subsonic_id
        WHERE t.artist_id = ?
        """,
        (artist_id,),
    ).fetchall()

    a_rowid = _artist_rowid(conn, artist_id, create=True)

    if not track_rowids:
        # No tracks left for this artist — remove embedding and artist row
        conn.execute("DELETE FROM artist_embeddings WHERE rowid = ?", (a_rowid,))
        conn.execute("DELETE FROM artists WHERE rowid = ?", (a_rowid,))
        return

    # Gather all track vectors and average them
    vectors: list[list[float]] = []
    for (rid,) in track_rowids:
        row = conn.execute("SELECT embedding FROM track_embeddings WHERE rowid = ?", (rid,)).fetchone()
        if row:
            vectors.append(_vec_decode(row[0]))

    if not vectors:
        return

    n = len(vectors)
    avg = [sum(v[i] for v in vectors) / n for i in range(DIMENSIONS)]

    # Upsert: delete then insert (vec0 doesn't support UPDATE)
    conn.execute("DELETE FROM artist_embeddings WHERE rowid = ?", (a_rowid,))
    conn.execute(
        "INSERT INTO artist_embeddings (rowid, embedding) VALUES (?, ?)",
        (a_rowid, _vec_json(avg)),
    )
