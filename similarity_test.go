package main

import (
	"fmt"
	"math"
	"math/rand"
	"net/http/httptest"
	"path/filepath"
	"testing"
)

func openTempDB(t *testing.T) *DB {
	t.Helper()
	path := filepath.Join(t.TempDir(), "test.db")
	db, err := OpenDB(path)
	if err != nil {
		t.Fatalf("OpenDB failed: %v", err)
	}
	t.Cleanup(func() { db.Close() })
	return db
}

func insertTestTrack(t *testing.T, db *DB, id, title, artistID string, emb []float32) {
	t.Helper()
	if err := db.InsertTrack(TrackIn{
		SubsonicID: id,
		Title:      title,
		AlbumName:  "Album",
		ArtistID:   artistID,
		ArtistName: artistID,
		Embedding:  emb,
	}); err != nil {
		t.Fatalf("InsertTrack(%s) failed: %v", id, err)
	}
}

func TestEmbeddingStatsMaintenance(t *testing.T) {
	db := openTempDB(t)

	v1 := make([]float32, Dimensions)
	v2 := make([]float32, Dimensions)
	v3 := make([]float32, Dimensions)
	for i := 0; i < Dimensions; i++ {
		v1[i] = 1
		v2[i] = 2
		v3[i] = 3
	}

	insertTestTrack(t, db, "t1", "One", "a1", v1)
	insertTestTrack(t, db, "t2", "Two", "a1", v2)

	if db.stats.count != 2 {
		t.Fatalf("expected count 2, got %d", db.stats.count)
	}
	if got := db.stats.sum[0]; math.Abs(got-3) > 1e-9 {
		t.Fatalf("expected sum[0] 3, got %f", got)
	}

	// Upsert t2 with a new vector: count must stay at 2 and the old vector
	// must be subtracted before adding the replacement.
	v2b := make([]float32, Dimensions)
	for i := 0; i < Dimensions; i++ {
		v2b[i] = 5
	}
	insertTestTrack(t, db, "t2", "Two", "a1", v2b)
	if db.stats.count != 2 {
		t.Fatalf("expected count 2 after upsert, got %d", db.stats.count)
	}
	if got := db.stats.sum[0]; math.Abs(got-6) > 1e-9 {
		t.Fatalf("expected sum[0] 6 after upsert, got %f", got)
	}

	insertTestTrack(t, db, "t3", "Three", "a2", v3)
	if db.stats.count != 3 {
		t.Fatalf("expected count 3, got %d", db.stats.count)
	}

	deleted, err := db.DeleteTrack("t1")
	if err != nil || !deleted {
		t.Fatalf("DeleteTrack failed: deleted=%v err=%v", deleted, err)
	}
	if db.stats.count != 2 {
		t.Fatalf("expected count 2 after delete, got %d", db.stats.count)
	}
	if got := db.stats.sum[0]; math.Abs(got-8) > 1e-9 {
		t.Fatalf("expected sum[0] 8 after delete, got %f", got)
	}
}

func TestEmbeddingStatsRebuildOnOpen(t *testing.T) {
	path := filepath.Join(t.TempDir(), "test.db")
	db, err := OpenDB(path)
	if err != nil {
		t.Fatalf("OpenDB failed: %v", err)
	}

	for i := 0; i < 3; i++ {
		v := make([]float32, Dimensions)
		for d := range v {
			v[d] = float32(i + 1)
		}
		insertTestTrack(t, db, fmt.Sprintf("t%d", i), "Song", "artist", v)
	}
	if _, err := db.db.Exec("DELETE FROM embedding_stats"); err != nil {
		t.Fatalf("delete stats failed: %v", err)
	}
	if err := db.Close(); err != nil {
		t.Fatalf("close failed: %v", err)
	}

	reopened, err := OpenDB(path)
	if err != nil {
		t.Fatalf("reopen failed: %v", err)
	}
	defer reopened.Close()
	if reopened.stats.count != 3 {
		t.Fatalf("expected rebuilt count 3, got %d", reopened.stats.count)
	}
	if got := reopened.stats.sum[0]; math.Abs(got-6) > 1e-9 {
		t.Fatalf("expected rebuilt sum[0] 6, got %f", got)
	}
}

func TestCenteredRankingRemovesHubTrack(t *testing.T) {
	db := openTempDB(t)
	rng := rand.New(rand.NewSource(7))

	const n = 12
	// A set of tracks sharing a very strong common direction. The hub is the
	// arithmetic mean of the others, so once the library mean is removed it
	// becomes (almost) the zero vector and must not be a neighbour.
	others := make([][]float32, n-1)
	var sums []float64 = make([]float64, Dimensions)
	for i := range others {
		v := make([]float32, Dimensions)
		for d := 0; d < Dimensions; d++ {
			v[d] = float32(10 + rng.NormFloat64()*2)
			sums[d] += float64(v[d])
		}
		others[i] = v
	}
	hub := make([]float32, Dimensions)
	for d := 0; d < Dimensions; d++ {
		hub[d] = float32(sums[d] / float64(len(others)))
	}

	insertTestTrack(t, db, "hub", "Hub", "a0", hub)
	for i, v := range others {
		insertTestTrack(t, db, trackID(i), "Track", "a0", v)
	}

	seed := trackID(0)

	rawOpts := DefaultSimilarityOptions()
	rawOpts.Mode = SimilarityModeRaw
	rawOpts.Deduplicate = false
	rawOpts.HubnessAlpha = 0
	rawNeighbours, err := db.GetNeighborTracks(seed, 5, rawOpts)
	if err != nil {
		t.Fatalf("raw neighbours failed: %v", err)
	}
	if len(rawNeighbours) == 0 {
		t.Fatal("expected raw neighbours")
	}

	centeredOpts := DefaultSimilarityOptions()
	centeredOpts.Mode = SimilarityModeCentered
	centeredOpts.Deduplicate = false
	centeredOpts.HubnessAlpha = 0
	centeredNeighbours, err := db.GetNeighborTracks(seed, 5, centeredOpts)
	if err != nil {
		t.Fatalf("centered neighbours failed: %v", err)
	}
	for _, n := range centeredNeighbours {
		if n.SubsonicID == "hub" {
			t.Fatalf("hub track should not be a centered neighbour: %+v", centeredNeighbours)
		}
	}
}

func trackID(i int) string {
	return fmt.Sprintf("track-%d", i)
}

func TestArtistCapAndDedup(t *testing.T) {
	db := openTempDB(t)

	base := make([]float32, Dimensions)
	for i := 0; i < Dimensions; i++ {
		base[i] = float32(i%7) + 1
	}

	// Five tracks from artist A, five from artist B.
	for i := 0; i < 5; i++ {
		v := append([]float32(nil), base...)
		v[i] += float32(i) * 0.01
		insertTestTrack(t, db, fmt.Sprintf("a-%d", i), fmt.Sprintf("A Song %d", i), "artist-a", v)
	}
	for i := 0; i < 5; i++ {
		v := append([]float32(nil), base...)
		v[i] += 0.5
		insertTestTrack(t, db, fmt.Sprintf("b-%d", i), fmt.Sprintf("B Song %d", i), "artist-b", v)
	}

	opts := DefaultSimilarityOptions()
	opts.Deduplicate = false
	opts.DuplicateThreshold = 0
	opts.ArtistCap = 2
	neighbours, err := db.GetNeighborTracks("a-0", 6, opts)
	if err != nil {
		t.Fatalf("GetNeighborTracks failed: %v", err)
	}
	perArtist := map[string]int{"artist-a": 1} // the seed occupies one slot
	for _, n := range neighbours {
		perArtist[n.ArtistID]++
	}
	if perArtist["artist-a"] > 2 {
		t.Fatalf("artist cap exceeded: %d artist-a tracks in %+v", perArtist["artist-a"], neighbours)
	}

	// Same artist + title must be deduplicated even when the IDs differ.
	insertTestTrack(t, db, "dup-1", "Same Song", "artist-c", base)
	insertTestTrack(t, db, "dup-2", "Same Song", "artist-c", base)
	dedupOpts := DefaultSimilarityOptions()
	dedupOpts.DuplicateThreshold = 0
	dedupNeighbours, err := db.GetNeighborTracks("dup-1", 10, dedupOpts)
	if err != nil {
		t.Fatalf("dedup neighbours failed: %v", err)
	}
	for _, n := range dedupNeighbours {
		if n.ArtistID == "artist-c" && n.Title == "Same Song" {
			t.Fatalf("duplicate should have been removed: %+v", dedupNeighbours)
		}
	}
}

func TestSimilarityScoresAreBounded(t *testing.T) {
	db := openTempDB(t)
	rng := rand.New(rand.NewSource(11))

	for i := 0; i < 10; i++ {
		v := make([]float32, Dimensions)
		for d := range v {
			v[d] = rng.Float32()
		}
		insertTestTrack(t, db, fmt.Sprintf("s%d", i), "Song", "artist", v)
	}

	for _, mode := range []SimilarityMode{SimilarityModeRaw, SimilarityModeCentered, SimilarityModeHybrid} {
		opts := DefaultSimilarityOptions()
		opts.Mode = mode
		neighbours, err := db.GetNeighborTracks("s0", 5, opts)
		if err != nil {
			t.Fatalf("mode %s failed: %v", mode, err)
		}
		for i, n := range neighbours {
			if n.Similarity < 0 || n.Similarity > 1 {
				t.Fatalf("mode %s: similarity out of range: %f", mode, n.Similarity)
			}
			if i > 0 && n.Similarity > neighbours[i-1].Similarity+1e-9 {
				t.Fatalf("mode %s: results not sorted by similarity: %+v", mode, neighbours)
			}
		}
	}

	filtered := DefaultSimilarityOptions()
	filtered.MinSimilarity = 0.8
	neighbours, err := db.GetNeighborTracks("s0", 5, filtered)
	if err != nil {
		t.Fatalf("filtered neighbours failed: %v", err)
	}
	for _, n := range neighbours {
		if n.Similarity < 0.8 {
			t.Fatalf("min_similarity not applied: %f", n.Similarity)
		}
	}
}

func TestExpansionAndDiversify(t *testing.T) {
	db := openTempDB(t)
	rng := rand.New(rand.NewSource(13))

	for i := 0; i < 12; i++ {
		v := make([]float32, Dimensions)
		for d := range v {
			v[d] = rng.Float32()
		}
		insertTestTrack(t, db, fmt.Sprintf("e%d", i), "Song", fmt.Sprintf("artist-%d", i%4), v)
	}

	opts := DefaultSimilarityOptions()
	opts.Expand = 0.25
	opts.Diversify = true
	opts.MMRLambda = 0.5
	opts.ArtistCap = 1
	neighbours, err := db.GetNeighborTracks("e0", 6, opts)
	if err != nil {
		t.Fatalf("GetNeighborTracks failed: %v", err)
	}
	if len(neighbours) == 0 {
		t.Fatal("expected neighbours")
	}
	seenArtists := map[string]bool{}
	for _, n := range neighbours {
		if seenArtists[n.ArtistID] {
			t.Fatalf("artist cap violated: %+v", neighbours)
		}
		seenArtists[n.ArtistID] = true
		if n.Similarity < 0 || n.Similarity > 1 {
			t.Fatalf("similarity out of range: %f", n.Similarity)
		}
	}
}

func TestRunEvalSmoke(t *testing.T) {
	db := openTempDB(t)
	rng := rand.New(rand.NewSource(17))
	for i := 0; i < 12; i++ {
		v := make([]float32, Dimensions)
		for d := range v {
			v[d] = rng.Float32()
		}
		insertTestTrack(t, db, fmt.Sprintf("eval-%d", i), fmt.Sprintf("Song %d", i%3), fmt.Sprintf("artist-%d", i%3), v)
	}
	if err := runEval(db, 10, 5); err != nil {
		t.Fatalf("runEval failed: %v", err)
	}
}

func TestParseSimilarityOptions(t *testing.T) {
	req := httptest.NewRequest("GET", "/tracks/x/neighbors?mode=raw&expand=0.5&hubness_alpha=0.3&artist_cap=2&diversify=true&mmr_lambda=0.4&duplicate_threshold=0.9&min_similarity=0.6&deduplicate=false", nil)
	opts := parseSimilarityOptions(req)
	if opts.Mode != SimilarityModeRaw {
		t.Fatalf("expected raw mode, got %s", opts.Mode)
	}
	if opts.Expand != 0.5 || opts.HubnessAlpha != 0.3 {
		t.Fatalf("unexpected weights: %+v", opts)
	}
	if opts.ArtistCap != 2 || !opts.Diversify || opts.MMRLambda != 0.4 {
		t.Fatalf("unexpected options: %+v", opts)
	}
	if opts.DuplicateThreshold != 0.9 || opts.MinSimilarity != 0.6 || opts.Deduplicate {
		t.Fatalf("unexpected dedup options: %+v", opts)
	}
}
