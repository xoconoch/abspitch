"""Pydantic models for the Absolute Pitch API."""

from pydantic import BaseModel, Field


class TrackIn(BaseModel):
    """Payload for inserting a track."""

    subsonic_id: str
    title: str
    album_name: str
    artist_id: str
    artist_name: str
    embedding: list[float] = Field(..., min_length=1024, max_length=1024)


class TrackOut(BaseModel):
    """Track metadata without embedding."""

    subsonic_id: str
    title: str
    album_name: str
    artist_id: str
    artist_name: str


class TrackNeighbor(BaseModel):
    """A neighbouring track with its cosine similarity."""

    subsonic_id: str
    title: str
    album_name: str
    artist_id: str
    artist_name: str
    distance: float


class ArtistNeighbor(BaseModel):
    """A neighbouring artist with its cosine similarity."""

    artist_id: str
    distance: float


class Detail(BaseModel):
    """Generic message response."""

    detail: str
