"""Absolute Pitch — FastAPI application."""

from __future__ import annotations

import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Generator

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query

from abspitch import db
from abspitch.models import ArtistNeighbor, Detail, TrackIn, TrackNeighbor, TrackOut

DB_PATH = Path("abspitch.db")

def get_conn() -> Generator[sqlite3.Connection, None, None]:
    conn = db._connect(DB_PATH)
    try:
        yield conn
    finally:
        conn.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db(DB_PATH).close()
    yield


app = FastAPI(
    title="Absolute Pitch",
    version="0.1.0",
    description="Track embedding store for OpenSubsonic servers.",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Track endpoints
# ---------------------------------------------------------------------------


@app.post("/tracks", response_model=Detail, status_code=201)
def insert_track(track: TrackIn, conn: sqlite3.Connection = Depends(get_conn)):
    """Insert (or replace) a track and its 1024-d embedding."""
    db.insert_track(
        conn,
        subsonic_id=track.subsonic_id,
        title=track.title,
        album_name=track.album_name,
        artist_id=track.artist_id,
        artist_name=track.artist_name,
        embedding=track.embedding,
    )
    return Detail(detail=f"track {track.subsonic_id} inserted")


@app.delete("/tracks/{subsonic_id}", response_model=Detail)
def delete_track(subsonic_id: str, conn: sqlite3.Connection = Depends(get_conn)):
    """Delete a track and update its artist's averaged embedding."""
    if not db.delete_track(conn, subsonic_id):
        raise HTTPException(status_code=404, detail="track not found")
    return Detail(detail=f"track {subsonic_id} deleted")


@app.get("/tracks", response_model=list[TrackOut])
def list_tracks(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    conn: sqlite3.Connection = Depends(get_conn),
):
    """List all stored tracks (paginated)."""
    return db.get_all_tracks(conn, limit=limit, offset=offset)


@app.get("/tracks/count")
def count_tracks(conn: sqlite3.Connection = Depends(get_conn)):
    """Return the total number of stored tracks."""
    return {"count": db.track_count(conn)}


@app.get("/tracks/{subsonic_id}", response_model=TrackOut)
def get_track(subsonic_id: str, conn: sqlite3.Connection = Depends(get_conn)):
    """Retrieve metadata for a given track."""
    track = db.get_track(conn, subsonic_id)
    if not track:
        raise HTTPException(status_code=404, detail="track not found")
    return track



# ---------------------------------------------------------------------------
# Similarity endpoints
# ---------------------------------------------------------------------------


@app.get("/tracks/{subsonic_id}/neighbors", response_model=list[TrackNeighbor])
def neighbor_tracks(
    subsonic_id: str,
    limit: int = Query(20, ge=1, le=200),
    deduplicate: bool = Query(True, description="Deduplicate similar tracks by artist and title"),
    conn: sqlite3.Connection = Depends(get_conn),
):
    """K-nearest tracks by cosine distance."""
    if not db.track_exists(conn, subsonic_id):
        raise HTTPException(status_code=404, detail="track not found")
    return db.get_neighbor_tracks(conn, subsonic_id, limit=limit, deduplicate=deduplicate)


@app.get(
    "/tracks/{subsonic_id}/neighbors/by-artists",
    response_model=list[TrackNeighbor],
)
def neighbor_tracks_by_artists(
    subsonic_id: str,
    artist_ids: Annotated[list[str], Query()],
    limit: int = Query(100, ge=1, le=500),
    deduplicate: bool = Query(True, description="Deduplicate similar tracks by artist and title"),
    conn: sqlite3.Connection = Depends(get_conn),
):
    """K-nearest tracks filtered to a set of artist IDs."""
    if not db.track_exists(conn, subsonic_id):
        raise HTTPException(status_code=404, detail="track not found")
    return db.get_neighbor_tracks_by_artists(
        conn, subsonic_id, artist_ids, limit=limit, deduplicate=deduplicate
    )


@app.get("/artists/{artist_id}/neighbors", response_model=list[ArtistNeighbor])
def neighbor_artists(
    artist_id: str,
    limit: int = Query(20, ge=1, le=200),
    conn: sqlite3.Connection = Depends(get_conn),
):
    """K-nearest artists by averaged track embedding cosine distance."""
    if not db.artist_exists(conn, artist_id):
        raise HTTPException(status_code=404, detail="artist not found")
    return db.get_neighbor_artists(conn, artist_id, limit=limit)


# ---------------------------------------------------------------------------
# Sonic path
# ---------------------------------------------------------------------------


@app.get("/sonic-path", response_model=list[TrackOut])
def sonic_path(
    start: str = Query(..., description="subsonic_id of the start track"),
    end: str = Query(..., description="subsonic_id of the end track"),
    conn: sqlite3.Connection = Depends(get_conn),
):
    """
    Greedy walk from *start* to *end* through embedding space, returning the
    intermediate tracks as an ordered playlist.
    """
    path = db.get_sonic_path(conn, start, end)
    if not path:
        raise HTTPException(status_code=404, detail="could not build path")
    return path


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------


def cli():
    import argparse

    parser = argparse.ArgumentParser(description="Absolute Pitch server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--db", type=str, default="abspitch.db", help="path to SQLite database file")
    args = parser.parse_args()

    global DB_PATH
    DB_PATH = Path(args.db)

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    cli()
