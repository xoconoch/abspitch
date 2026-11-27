package main

type TrackIn struct {
	SubsonicID string    `json:"subsonic_id"`
	Title      string    `json:"title"`
	AlbumName  string    `json:"album_name"`
	ArtistID   string    `json:"artist_id"`
	ArtistName string    `json:"artist_name"`
	Embedding  []float32 `json:"embedding"`
}

type TrackOut struct {
	SubsonicID string `json:"subsonic_id"`
	Title      string `json:"title"`
	AlbumName  string `json:"album_name"`
	ArtistID   string `json:"artist_id"`
	ArtistName string `json:"artist_name"`
}

type TrackNeighbor struct {
	SubsonicID string  `json:"subsonic_id"`
	Title      string  `json:"title"`
	AlbumName  string  `json:"album_name"`
	ArtistID   string  `json:"artist_id"`
	ArtistName string  `json:"artist_name"`
	Distance   float64 `json:"distance"`
	Similarity float64 `json:"similarity"`
}

type ArtistNeighbor struct {
	ArtistID   string  `json:"artist_id"`
	Distance   float64 `json:"distance"`
	Similarity float64 `json:"similarity"`
}

type Detail struct {
	Detail string `json:"detail"`
}

type CountResponse struct {
	Count int `json:"count"`
}
