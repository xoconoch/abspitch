package main

import (
	"math/rand"
	"os"
	"testing"
)

func randomVec(dim int) []float32 {
	v := make([]float32, dim)
	for i := range v {
		v[i] = rand.Float32()
	}
	return v
}

func TestDBCrudAndKNN(t *testing.T) {
	dbFile := "test_abspitch.db"
	_ = os.Remove(dbFile)
	defer os.Remove(dbFile)

	database, err := OpenDB(dbFile)
	if err != nil {
		t.Fatalf("OpenDB failed: %v", err)
	}
	defer database.Close()

	emb1 := randomVec(Dimensions)
	emb2 := make([]float32, Dimensions)
	copy(emb2, emb1)
	// slightly perturb emb2
	emb2[0] += 0.01

	track1 := TrackIn{
		SubsonicID: "track-1",
		Title:      "Song One",
		AlbumName:  "Album A",
		ArtistID:   "artist-1",
		ArtistName: "Artist One",
		Embedding:  emb1,
	}

	track2 := TrackIn{
		SubsonicID: "track-2",
		Title:      "Song Two",
		AlbumName:  "Album A",
		ArtistID:   "artist-1",
		ArtistName: "Artist One",
		Embedding:  emb2,
	}

	if err := database.InsertTrack(track1); err != nil {
		t.Fatalf("InsertTrack 1 failed: %v", err)
	}
	if err := database.InsertTrack(track2); err != nil {
		t.Fatalf("InsertTrack 2 failed: %v", err)
	}

	count, err := database.TrackCount()
	if err != nil || count != 2 {
		t.Fatalf("expected count 2, got %d (err: %v)", count, err)
	}

	gotTrack, err := database.GetTrack("track-1")
	if err != nil || gotTrack == nil || gotTrack.Title != "Song One" {
		t.Fatalf("GetTrack failed: %v, got %+v", err, gotTrack)
	}

	opts := DefaultSimilarityOptions()
	opts.Deduplicate = false
	neighbors, err := database.GetNeighborTracks("track-1", 10, opts)
	if err != nil {
		t.Fatalf("GetNeighborTracks failed: %v", err)
	}
	if len(neighbors) != 1 || neighbors[0].SubsonicID != "track-2" {
		t.Fatalf("expected track-2 as neighbor, got %+v", neighbors)
	}

	artExists, err := database.ArtistExists("artist-1")
	if err != nil || !artExists {
		t.Fatalf("expected artist-1 to exist, got %v (err: %v)", artExists, err)
	}

	artNeighbors, err := database.GetNeighborArtists("artist-1", 10)
	if err != nil {
		t.Fatalf("GetNeighborArtists failed: %v", err)
	}
	// Only 1 artist, so no other artist neighbors
	if len(artNeighbors) != 0 {
		t.Fatalf("expected 0 artist neighbors, got %d", len(artNeighbors))
	}

	deleted, err := database.DeleteTrack("track-1")
	if err != nil || !deleted {
		t.Fatalf("DeleteTrack failed: %v, deleted: %v", err, deleted)
	}

	countAfter, err := database.TrackCount()
	if err != nil || countAfter != 1 {
		t.Fatalf("expected count 1, got %d", countAfter)
	}
}
