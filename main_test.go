package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"
)

func TestAPIE2E(t *testing.T) {
	dbFile := "test_api.db"
	_ = os.Remove(dbFile)
	defer os.Remove(dbFile)

	db, err := OpenDB(dbFile)
	if err != nil {
		t.Fatalf("OpenDB failed: %v", err)
	}
	defer db.Close()

	server := &Server{db: db}
	mux := http.NewServeMux()
	mux.HandleFunc("/tracks", server.handleTracks)
	mux.HandleFunc("/tracks/count", server.handleTrackCount)
	mux.HandleFunc("/tracks/", server.handleTrackByID)
	mux.HandleFunc("/artists/", server.handleArtists)
	mux.HandleFunc("/sonic-path", server.handleSonicPath)
	mux.HandleFunc("/admin/", server.handleAdmin)

	emb1 := randomVec(Dimensions)
	emb2 := randomVec(Dimensions)

	body1, _ := json.Marshal(TrackIn{
		SubsonicID: "t1",
		Title:      "Track 1",
		AlbumName:  "Album 1",
		ArtistID:   "a1",
		ArtistName: "Artist 1",
		Embedding:  emb1,
	})

	body2, _ := json.Marshal(TrackIn{
		SubsonicID: "t2",
		Title:      "Track 2",
		AlbumName:  "Album 2",
		ArtistID:   "a2",
		ArtistName: "Artist 2",
		Embedding:  emb2,
	})

	// POST /tracks
	req1 := httptest.NewRequest(http.MethodPost, "/tracks", bytes.NewReader(body1))
	w1 := httptest.NewRecorder()
	mux.ServeHTTP(w1, req1)
	if w1.Code != http.StatusCreated {
		t.Fatalf("expected 201 Created, got %d: %s", w1.Code, w1.Body.String())
	}

	req2 := httptest.NewRequest(http.MethodPost, "/tracks", bytes.NewReader(body2))
	w2 := httptest.NewRecorder()
	mux.ServeHTTP(w2, req2)
	if w2.Code != http.StatusCreated {
		t.Fatalf("expected 201 Created, got %d: %s", w2.Code, w2.Body.String())
	}

	// GET /tracks/count
	reqCount := httptest.NewRequest(http.MethodGet, "/tracks/count", nil)
	wCount := httptest.NewRecorder()
	mux.ServeHTTP(wCount, reqCount)
	if wCount.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", wCount.Code)
	}
	var countResp CountResponse
	json.NewDecoder(wCount.Body).Decode(&countResp)
	if countResp.Count != 2 {
		t.Fatalf("expected count 2, got %d", countResp.Count)
	}

	// GET /tracks/t1
	reqGet := httptest.NewRequest(http.MethodGet, "/tracks/t1", nil)
	wGet := httptest.NewRecorder()
	mux.ServeHTTP(wGet, reqGet)
	if wGet.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", wGet.Code)
	}

	// GET /tracks/t1/neighbors
	reqNeighbors := httptest.NewRequest(http.MethodGet, "/tracks/t1/neighbors?limit=10", nil)
	wNeighbors := httptest.NewRecorder()
	mux.ServeHTTP(wNeighbors, reqNeighbors)
	if wNeighbors.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", wNeighbors.Code, wNeighbors.Body.String())
	}
	var neighbors []TrackNeighbor
	json.NewDecoder(wNeighbors.Body).Decode(&neighbors)
	if len(neighbors) != 1 || neighbors[0].SubsonicID != "t2" {
		t.Fatalf("expected t2 as neighbor, got %+v", neighbors)
	}

	// GET /tracks/t1/neighbors/by-artists
	reqByArtists := httptest.NewRequest(http.MethodGet, "/tracks/t1/neighbors/by-artists?artist_ids=a2", nil)
	wByArtists := httptest.NewRecorder()
	mux.ServeHTTP(wByArtists, reqByArtists)
	if wByArtists.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", wByArtists.Code, wByArtists.Body.String())
	}
	var neighborsByArtists []TrackNeighbor
	json.NewDecoder(wByArtists.Body).Decode(&neighborsByArtists)
	if len(neighborsByArtists) != 1 || neighborsByArtists[0].SubsonicID != "t2" {
		t.Fatalf("expected t2, got %+v", neighborsByArtists)
	}

	// GET /artists/a1/neighbors
	reqArt := httptest.NewRequest(http.MethodGet, "/artists/a1/neighbors", nil)
	wArt := httptest.NewRecorder()
	mux.ServeHTTP(wArt, reqArt)
	if wArt.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", wArt.Code)
	}
	var artNeighbors []ArtistNeighbor
	json.NewDecoder(wArt.Body).Decode(&artNeighbors)
	if len(artNeighbors) != 1 || artNeighbors[0].ArtistID != "a2" {
		t.Fatalf("expected a2, got %+v", artNeighbors)
	}

	// GET /sonic-path?start=t1&end=t2
	reqPath := httptest.NewRequest(http.MethodGet, "/sonic-path?start=t1&end=t2", nil)
	wPath := httptest.NewRecorder()
	mux.ServeHTTP(wPath, reqPath)
	if wPath.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", wPath.Code, wPath.Body.String())
	}
	var path []TrackOut
	json.NewDecoder(wPath.Body).Decode(&path)
	if len(path) != 2 || path[0].SubsonicID != "t1" || path[1].SubsonicID != "t2" {
		t.Fatalf("expected path [t1, t2], got %+v", path)
	}

	// POST /admin/rebuild-stats
	reqAdmin := httptest.NewRequest(http.MethodPost, "/admin/rebuild-stats", nil)
	wAdmin := httptest.NewRecorder()
	mux.ServeHTTP(wAdmin, reqAdmin)
	if wAdmin.Code != http.StatusOK {
		t.Fatalf("expected 200 from rebuild-stats, got %d: %s", wAdmin.Code, wAdmin.Body.String())
	}

	reqArtists := httptest.NewRequest(http.MethodPost, "/admin/rebuild-artists", nil)
	wArtists := httptest.NewRecorder()
	mux.ServeHTTP(wArtists, reqArtists)
	if wArtists.Code != http.StatusOK {
		t.Fatalf("expected 200 from rebuild-artists, got %d: %s", wArtists.Code, wArtists.Body.String())
	}

	// DELETE /tracks/t1
	reqDel := httptest.NewRequest(http.MethodDelete, "/tracks/t1", nil)
	wDel := httptest.NewRecorder()
	mux.ServeHTTP(wDel, reqDel)
	if wDel.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", wDel.Code)
	}
}
