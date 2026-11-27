package main

import (
	"database/sql"
	"encoding/binary"
	"fmt"
	"math"
	"sort"
	"sync"

	sqlite_vec "github.com/asg017/sqlite-vec-go-bindings/cgo"
	_ "github.com/mattn/go-sqlite3"
)

const Dimensions = 1024

type DB struct {
	db *sql.DB
	mu sync.Mutex

	// Library mean of the track embeddings, maintained incrementally.
	stats      embeddingStats
	statsReady bool

	// Hubness reference set and lazily-computed per-track bias cache.
	vectorEpoch  uint64
	refEpoch     uint64
	hubnessRefs  []referenceVector
	hubnessCache map[int64]float64

	// Library mean of the artist embeddings, computed lazily.
	artistMean      []float64
	artistCount     int
	artistMeanDirty bool
}

func init() {
	sqlite_vec.Auto()
}

func OpenDB(dbPath string) (*DB, error) {
	// Enable WAL and foreign keys via DSN parameters
	dsn := fmt.Sprintf("%s?_journal_mode=WAL&_foreign_keys=on&_busy_timeout=5000", dbPath)
	conn, err := sql.Open("sqlite3", dsn)
	if err != nil {
		return nil, fmt.Errorf("open sqlite: %w", err)
	}

	// SQLite handles concurrent access best with a single writer or managed connections
	conn.SetMaxOpenConns(1)

	d := &DB{
		db:           conn,
		hubnessCache: make(map[int64]float64),
	}
	if err := d.initTables(); err != nil {
		conn.Close()
		return nil, fmt.Errorf("init tables: %w", err)
	}
	if err := d.ensureEmbeddingStats(); err != nil {
		conn.Close()
		return nil, fmt.Errorf("init embedding stats: %w", err)
	}

	return d, nil
}

func (d *DB) Close() error {
	return d.db.Close()
}

func (d *DB) initTables() error {
	queries := []string{
		`CREATE TABLE IF NOT EXISTS tracks (
			subsonic_id TEXT PRIMARY KEY,
			title       TEXT NOT NULL,
			album_name  TEXT NOT NULL,
			artist_id   TEXT NOT NULL,
			artist_name TEXT NOT NULL
		);`,
		`CREATE INDEX IF NOT EXISTS idx_tracks_artist ON tracks(artist_id);`,
		`CREATE TABLE IF NOT EXISTS artists (
			rowid     INTEGER PRIMARY KEY AUTOINCREMENT,
			artist_id TEXT UNIQUE NOT NULL
		);`,
		`CREATE TABLE IF NOT EXISTS track_vec_map (
			vec_rowid   INTEGER PRIMARY KEY AUTOINCREMENT,
			subsonic_id TEXT UNIQUE NOT NULL
		);`,
		fmt.Sprintf(`CREATE VIRTUAL TABLE IF NOT EXISTS track_embeddings USING vec0(
			embedding float[%d] distance_metric=cosine
		);`, Dimensions),
		fmt.Sprintf(`CREATE VIRTUAL TABLE IF NOT EXISTS artist_embeddings USING vec0(
			embedding float[%d] distance_metric=cosine
		);`, Dimensions),
		`CREATE TABLE IF NOT EXISTS embedding_stats (
			id    INTEGER PRIMARY KEY CHECK (id = 1),
			count INTEGER NOT NULL,
			sum   BLOB NOT NULL
		);`,
	}

	for _, q := range queries {
		if _, err := d.db.Exec(q); err != nil {
			return fmt.Errorf("exec %q: %w", q, err)
		}
	}
	return nil
}

// ensureEmbeddingStats loads the cached library mean, rebuilding it if the
// stats table is missing, stale, or unreadable.
func (d *DB) ensureEmbeddingStats() error {
	if d.statsReady {
		return nil
	}
	var count int64
	var blob []byte
	err := d.db.QueryRow("SELECT count, sum FROM embedding_stats WHERE id = 1").Scan(&count, &blob)
	if err == nil {
		var actual int64
		if err := d.db.QueryRow("SELECT COUNT(*) FROM track_embeddings").Scan(&actual); err != nil {
			return err
		}
		if count == actual && len(blob) == Dimensions*8 {
			d.stats = embeddingStats{count: count, sum: decodeF64(blob)}
			d.statsReady = true
			return nil
		}
	} else if err != sql.ErrNoRows {
		return err
	}
	return d.rebuildEmbeddingStats()
}

// RebuildStats forces a full recomputation of the stored library mean. Useful
// after manual database edits or long-running ingestion.
func (d *DB) RebuildStats() error {
	d.mu.Lock()
	defer d.mu.Unlock()

	d.statsReady = false
	if err := d.rebuildEmbeddingStats(); err != nil {
		return err
	}
	d.artistMeanDirty = true
	return nil
}

// RebuildArtists recomputes every artist centroid with the current
// per-track normalization. Useful after upgrading from an older database.
func (d *DB) RebuildArtists() error {
	d.mu.Lock()
	defer d.mu.Unlock()

	rows, err := d.db.Query("SELECT artist_id FROM artists")
	if err != nil {
		return err
	}
	ids := make([]string, 0)
	for rows.Next() {
		var id string
		if err := rows.Scan(&id); err != nil {
			rows.Close()
			return err
		}
		ids = append(ids, id)
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return err
	}
	rows.Close()

	tx, err := d.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	for _, id := range ids {
		if err := d.refreshArtistEmbeddingTx(tx, id); err != nil {
			return err
		}
	}
	if err := tx.Commit(); err != nil {
		return err
	}
	d.artistMeanDirty = true
	return nil
}

func (d *DB) rebuildEmbeddingStats() error {
	stats := newEmbeddingStats()
	rows, err := d.db.Query("SELECT embedding FROM track_embeddings")
	if err != nil {
		return err
	}
	for rows.Next() {
		var blob []byte
		if err := rows.Scan(&blob); err != nil {
			rows.Close()
			return err
		}
		stats.add(decodeVec(blob), 1)
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return err
	}
	rows.Close()

	if err := writeEmbeddingStats(d.db, stats); err != nil {
		return err
	}
	d.stats = stats
	d.statsReady = true
	d.vectorEpoch++
	return nil
}

type execer interface {
	Exec(query string, args ...interface{}) (sql.Result, error)
}

func writeEmbeddingStats(ex execer, stats embeddingStats) error {
	_, err := ex.Exec(
		"INSERT OR REPLACE INTO embedding_stats (id, count, sum) VALUES (1, ?, ?)",
		stats.count, encodeF64(stats.sum),
	)
	return err
}

func (d *DB) bumpVectorEpoch() {
	d.vectorEpoch++
}

func decodeVec(blob []byte) []float32 {
	n := len(blob) / 4
	vec := make([]float32, n)
	for i := 0; i < n; i++ {
		bits := binary.LittleEndian.Uint32(blob[i*4 : (i+1)*4])
		vec[i] = math.Float32frombits(bits)
	}
	return vec
}

func (d *DB) artistRowID(tx *sql.Tx, artistID string, create bool) (*int64, error) {
	var rowid int64
	err := tx.QueryRow("SELECT rowid FROM artists WHERE artist_id = ?", artistID).Scan(&rowid)
	if err == nil {
		return &rowid, nil
	}
	if err != sql.ErrNoRows {
		return nil, err
	}
	if !create {
		return nil, nil
	}
	res, err := tx.Exec("INSERT INTO artists (artist_id) VALUES (?)", artistID)
	if err != nil {
		return nil, err
	}
	lastID, err := res.LastInsertId()
	if err != nil {
		return nil, err
	}
	return &lastID, nil
}

func (d *DB) ArtistExists(artistID string) (bool, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	var rowid int64
	err := d.db.QueryRow("SELECT rowid FROM artists WHERE artist_id = ?", artistID).Scan(&rowid)
	if err == sql.ErrNoRows {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return true, nil
}

func (d *DB) TrackExists(subsonicID string) (bool, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	var one int
	err := d.db.QueryRow("SELECT 1 FROM tracks WHERE subsonic_id = ?", subsonicID).Scan(&one)
	if err == sql.ErrNoRows {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return true, nil
}

func (d *DB) TrackCount() (int, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	var count int
	err := d.db.QueryRow("SELECT COUNT(*) FROM tracks").Scan(&count)
	return count, err
}

func (d *DB) GetTrack(subsonicID string) (*TrackOut, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	var t TrackOut
	err := d.db.QueryRow(
		"SELECT subsonic_id, title, album_name, artist_id, artist_name FROM tracks WHERE subsonic_id = ?",
		subsonicID,
	).Scan(&t.SubsonicID, &t.Title, &t.AlbumName, &t.ArtistID, &t.ArtistName)
	if err == sql.ErrNoRows {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &t, nil
}

func (d *DB) GetAllTracks(limit, offset int) ([]TrackOut, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	rows, err := d.db.Query(
		"SELECT subsonic_id, title, album_name, artist_id, artist_name FROM tracks LIMIT ? OFFSET ?",
		limit, offset,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	tracks := make([]TrackOut, 0)
	for rows.Next() {
		var t TrackOut
		if err := rows.Scan(&t.SubsonicID, &t.Title, &t.AlbumName, &t.ArtistID, &t.ArtistName); err != nil {
			return nil, err
		}
		tracks = append(tracks, t)
	}
	return tracks, rows.Err()
}

func (d *DB) InsertTrack(track TrackIn) error {
	d.mu.Lock()
	defer d.mu.Unlock()

	if len(track.Embedding) != Dimensions {
		return fmt.Errorf("embedding must have length %d, got %d", Dimensions, len(track.Embedding))
	}
	if err := d.ensureEmbeddingStats(); err != nil {
		return fmt.Errorf("ensure embedding stats: %w", err)
	}

	embBlob, err := sqlite_vec.SerializeFloat32(track.Embedding)
	if err != nil {
		return fmt.Errorf("serialize embedding: %w", err)
	}

	tx, err := d.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()

	var vecRowID int64
	var oldVecRowID int64
	var oldEmbBlob []byte
	hasOldEmbedding := false
	err = tx.QueryRow("SELECT vec_rowid FROM track_vec_map WHERE subsonic_id = ?", track.SubsonicID).Scan(&oldVecRowID)
	if err == nil {
		vecRowID = oldVecRowID
		if err := tx.QueryRow("SELECT embedding FROM track_embeddings WHERE rowid = ?", vecRowID).Scan(&oldEmbBlob); err == nil {
			hasOldEmbedding = true
		} else if err != sql.ErrNoRows {
			return fmt.Errorf("read old track embedding: %w", err)
		}
		if _, err := tx.Exec("DELETE FROM track_embeddings WHERE rowid = ?", vecRowID); err != nil {
			return fmt.Errorf("delete old track embedding: %w", err)
		}
	} else if err == sql.ErrNoRows {
		res, err := tx.Exec("INSERT INTO track_vec_map (subsonic_id) VALUES (?)", track.SubsonicID)
		if err != nil {
			return fmt.Errorf("insert track_vec_map: %w", err)
		}
		vecRowID, err = res.LastInsertId()
		if err != nil {
			return fmt.Errorf("get last insert id: %w", err)
		}
	} else {
		return err
	}

	_, err = tx.Exec(
		"INSERT OR REPLACE INTO tracks (subsonic_id, title, album_name, artist_id, artist_name) VALUES (?, ?, ?, ?, ?)",
		track.SubsonicID, track.Title, track.AlbumName, track.ArtistID, track.ArtistName,
	)
	if err != nil {
		return fmt.Errorf("insert track metadata: %w", err)
	}

	_, err = tx.Exec(
		"INSERT INTO track_embeddings (rowid, embedding) VALUES (?, ?)",
		vecRowID, embBlob,
	)
	if err != nil {
		return fmt.Errorf("insert track embedding: %w", err)
	}

	if err := d.refreshArtistEmbeddingTx(tx, track.ArtistID); err != nil {
		return fmt.Errorf("refresh artist embedding: %w", err)
	}

	newStats := d.stats.clone()
	if hasOldEmbedding {
		newStats.add(decodeVec(oldEmbBlob), -1)
	}
	newStats.add(track.Embedding, 1)
	if err := writeEmbeddingStats(tx, newStats); err != nil {
		return fmt.Errorf("update embedding stats: %w", err)
	}

	if err := tx.Commit(); err != nil {
		return err
	}
	d.stats = newStats
	d.statsReady = true
	d.bumpVectorEpoch()
	d.artistMeanDirty = true
	return nil
}

func (d *DB) DeleteTrack(subsonicID string) (bool, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	if err := d.ensureEmbeddingStats(); err != nil {
		return false, fmt.Errorf("ensure embedding stats: %w", err)
	}

	tx, err := d.db.Begin()
	if err != nil {
		return false, err
	}
	defer tx.Rollback()

	var artistID string
	var vecRowID int64
	err = tx.QueryRow(
		"SELECT t.artist_id, m.vec_rowid FROM tracks t JOIN track_vec_map m ON t.subsonic_id = m.subsonic_id WHERE t.subsonic_id = ?",
		subsonicID,
	).Scan(&artistID, &vecRowID)
	if err == sql.ErrNoRows {
		return false, nil
	}
	if err != nil {
		return false, err
	}

	var oldEmbBlob []byte
	hasOldEmbedding := false
	if err := tx.QueryRow("SELECT embedding FROM track_embeddings WHERE rowid = ?", vecRowID).Scan(&oldEmbBlob); err == nil {
		hasOldEmbedding = true
	} else if err != sql.ErrNoRows {
		return false, fmt.Errorf("read old track embedding: %w", err)
	}

	if _, err := tx.Exec("DELETE FROM track_embeddings WHERE rowid = ?", vecRowID); err != nil {
		return false, err
	}
	if _, err := tx.Exec("DELETE FROM track_vec_map WHERE subsonic_id = ?", subsonicID); err != nil {
		return false, err
	}
	if _, err := tx.Exec("DELETE FROM tracks WHERE subsonic_id = ?", subsonicID); err != nil {
		return false, err
	}

	if err := d.refreshArtistEmbeddingTx(tx, artistID); err != nil {
		return false, err
	}

	newStats := d.stats.clone()
	if hasOldEmbedding {
		newStats.add(decodeVec(oldEmbBlob), -1)
	}
	if newStats.count < 0 {
		newStats.count = 0
	}
	if err := writeEmbeddingStats(tx, newStats); err != nil {
		return false, fmt.Errorf("update embedding stats: %w", err)
	}

	if err := tx.Commit(); err != nil {
		return false, err
	}
	d.stats = newStats
	d.statsReady = true
	d.bumpVectorEpoch()
	d.artistMeanDirty = true
	return true, nil
}

func (d *DB) refreshArtistEmbeddingTx(tx *sql.Tx, artistID string) error {
	rows, err := tx.Query(`
		SELECT m.vec_rowid
		FROM tracks t
		JOIN track_vec_map m ON t.subsonic_id = m.subsonic_id
		WHERE t.artist_id = ?
	`, artistID)
	if err != nil {
		return err
	}
	defer rows.Close()

	var trackRowIDs []int64
	for rows.Next() {
		var rid int64
		if err := rows.Scan(&rid); err != nil {
			return err
		}
		trackRowIDs = append(trackRowIDs, rid)
	}
	if err := rows.Err(); err != nil {
		return err
	}
	rows.Close()

	aRowID, err := d.artistRowID(tx, artistID, true)
	if err != nil {
		return err
	}

	if len(trackRowIDs) == 0 {
		if _, err := tx.Exec("DELETE FROM artist_embeddings WHERE rowid = ?", *aRowID); err != nil {
			return err
		}
		if _, err := tx.Exec("DELETE FROM artists WHERE rowid = ?", *aRowID); err != nil {
			return err
		}
		d.artistMeanDirty = true
		return nil
	}

	var vectors [][]float32
	for _, rid := range trackRowIDs {
		var blob []byte
		err := tx.QueryRow("SELECT embedding FROM track_embeddings WHERE rowid = ?", rid).Scan(&blob)
		if err == nil {
			vectors = append(vectors, decodeVec(blob))
		} else if err != sql.ErrNoRows {
			return err
		}
	}

	if len(vectors) == 0 {
		if _, err := tx.Exec("DELETE FROM artist_embeddings WHERE rowid = ?", *aRowID); err != nil {
			return err
		}
		d.artistMeanDirty = true
		return nil
	}

	// Normalize each track vector before averaging so that loud/high-magnitude
	// tracks do not dominate the artist centroid. Then normalize the centroid.
	avg := make([]float64, Dimensions)
	used := 0
	for _, v := range vectors {
		var norm float64
		for i := 0; i < Dimensions && i < len(v); i++ {
			norm += float64(v[i]) * float64(v[i])
		}
		norm = math.Sqrt(norm)
		if norm < minVectorNorm {
			continue
		}
		for i := 0; i < Dimensions && i < len(v); i++ {
			avg[i] += float64(v[i]) / norm
		}
		used++
	}
	if used == 0 {
		if _, err := tx.Exec("DELETE FROM artist_embeddings WHERE rowid = ?", *aRowID); err != nil {
			return err
		}
		d.artistMeanDirty = true
		return nil
	}
	inv := 1.0 / float64(used)
	for i := 0; i < Dimensions; i++ {
		avg[i] *= inv
	}
	avgNorm := l2norm(avg)
	if avgNorm >= minVectorNorm {
		for i := 0; i < Dimensions; i++ {
			avg[i] /= avgNorm
		}
	}
	avgF32 := make([]float32, Dimensions)
	for i := 0; i < Dimensions; i++ {
		avgF32[i] = float32(avg[i])
	}

	avgBlob, err := sqlite_vec.SerializeFloat32(avgF32)
	if err != nil {
		return err
	}

	if _, err := tx.Exec("DELETE FROM artist_embeddings WHERE rowid = ?", *aRowID); err != nil {
		return err
	}
	if _, err := tx.Exec("INSERT INTO artist_embeddings (rowid, embedding) VALUES (?, ?)", *aRowID, avgBlob); err != nil {
		return err
	}

	d.artistMeanDirty = true
	return nil
}

func (d *DB) GetNeighborTracks(subsonicID string, limit int, opts SimilarityOptions) ([]TrackNeighbor, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	return d.getNeighborTracksUnlocked(subsonicID, limit, opts)
}

func candidatePoolSize(limit int, opts SimilarityOptions) int {
	if limit < 1 {
		limit = 1
	}
	pool := limit * 10
	if pool < 200 {
		pool = 200
	}
	if opts.Deduplicate || opts.ArtistCap > 0 || opts.Diversify {
		pool *= 2
	}
	if pool > 2000 {
		pool = 2000
	}
	return pool
}

func (d *DB) getNeighborTracksUnlocked(subsonicID string, limit int, opts SimilarityOptions) ([]TrackNeighbor, error) {
	return d.getNeighborTracksUnlockedPool(subsonicID, limit, candidatePoolSize(limit, opts), opts)
}

func (d *DB) getNeighborTracksUnlockedPool(subsonicID string, limit, pool int, opts SimilarityOptions) ([]TrackNeighbor, error) {
	opts = opts.normalized()
	if err := d.ensureEmbeddingStats(); err != nil {
		return nil, err
	}

	var seedBlob []byte
	var seedArtistID, seedTitle string
	err := d.db.QueryRow(`
		SELECT te.embedding, t.artist_id, t.title
		FROM track_vec_map m
		JOIN track_embeddings te ON te.rowid = m.vec_rowid
		JOIN tracks t ON t.subsonic_id = m.subsonic_id
		WHERE m.subsonic_id = ?`, subsonicID).Scan(&seedBlob, &seedArtistID, &seedTitle)
	if err == sql.ErrNoRows {
		return []TrackNeighbor{}, nil
	}
	if err != nil {
		return nil, err
	}

	if limit < 1 {
		limit = 1
	}
	if pool < limit+1 {
		pool = limit + 1
	}

	rows, err := d.db.Query(`
		WITH knn AS (
			SELECT rowid, distance
			FROM track_embeddings
			WHERE embedding MATCH ?
			  AND k = ?
		)
		SELECT k.rowid, k.distance, te.embedding,
		       m.subsonic_id, t.title, t.album_name, t.artist_id, t.artist_name
		FROM knn k
		JOIN track_embeddings te ON te.rowid = k.rowid
		JOIN track_vec_map m ON m.vec_rowid = k.rowid
		JOIN tracks t ON t.subsonic_id = m.subsonic_id
		ORDER BY k.distance
	`, seedBlob, pool)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	candidates := make([]scoredCandidate, 0, pool)
	for rows.Next() {
		var c scoredCandidate
		if err := rows.Scan(
			&c.rowid, &c.track.Distance, &c.embedding,
			&c.track.SubsonicID, &c.track.Title, &c.track.AlbumName,
			&c.track.ArtistID, &c.track.ArtistName,
		); err != nil {
			return nil, err
		}
		if c.track.SubsonicID == subsonicID {
			continue
		}
		candidates = append(candidates, c)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	// Release the single SQLite connection before the hubness reference query.
	rows.Close()

	if opts.Mode == SimilarityModeHybrid && opts.HubnessAlpha > 0 {
		d.ensureHubnessReferences()
	}

	return d.rankTrackCandidates(seedBlob, seedArtistID, seedTitle, candidates, limit, opts), nil
}

func (d *DB) GetNeighborTracksByArtists(subsonicID string, artistIDs []string, limit int, opts SimilarityOptions) ([]TrackNeighbor, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	if limit < 1 {
		limit = 1
	}
	opts = opts.normalized()
	// MMR and the artist cap are global decisions; applying them before the
	// artist filter would hide valid results from the requested artists.
	opts.Diversify = false
	opts.ArtistCap = 0

	fetch := limit * 50
	if fetch < 1000 {
		fetch = 1000
	}
	if fetch > 2000 {
		fetch = 2000
	}

	raw, err := d.getNeighborTracksUnlockedPool(subsonicID, fetch, fetch, opts)
	if err != nil {
		return nil, err
	}

	artistSet := make(map[string]bool, len(artistIDs))
	for _, a := range artistIDs {
		artistSet[a] = true
	}

	results := make([]TrackNeighbor, 0, limit)
	for _, r := range raw {
		if artistSet[r.ArtistID] {
			results = append(results, r)
			if len(results) >= limit {
				break
			}
		}
	}

	return results, nil
}

func (d *DB) ensureArtistMean() error {
	if !d.artistMeanDirty && d.artistMean != nil {
		return nil
	}
	rows, err := d.db.Query("SELECT embedding FROM artist_embeddings")
	if err != nil {
		return err
	}
	defer rows.Close()

	mean := make([]float64, Dimensions)
	count := 0
	for rows.Next() {
		var blob []byte
		if err := rows.Scan(&blob); err != nil {
			return err
		}
		v := decodeVec(blob)
		for i := 0; i < Dimensions && i < len(v); i++ {
			mean[i] += float64(v[i])
		}
		count++
	}
	if err := rows.Err(); err != nil {
		return err
	}
	if count > 0 {
		inv := 1.0 / float64(count)
		for i := range mean {
			mean[i] *= inv
		}
	}
	d.artistMean = mean
	d.artistCount = count
	d.artistMeanDirty = false
	return nil
}

func (d *DB) GetNeighborArtists(artistID string, limit int) ([]ArtistNeighbor, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	if limit < 1 {
		limit = 1
	}
	if err := d.ensureArtistMean(); err != nil {
		return nil, err
	}

	var aRowID int64
	err := d.db.QueryRow("SELECT rowid FROM artists WHERE artist_id = ?", artistID).Scan(&aRowID)
	if err == sql.ErrNoRows {
		return []ArtistNeighbor{}, nil
	}
	if err != nil {
		return nil, err
	}

	var embBlob []byte
	err = d.db.QueryRow("SELECT embedding FROM artist_embeddings WHERE rowid = ?", aRowID).Scan(&embBlob)
	if err == sql.ErrNoRows {
		return []ArtistNeighbor{}, nil
	}
	if err != nil {
		return nil, err
	}

	rows, err := d.db.Query(`
		WITH knn AS (
			SELECT rowid, distance
			FROM artist_embeddings
			WHERE embedding MATCH ?
			  AND k = ?
		)
		SELECT k.rowid, k.distance, ae.embedding, a.artist_id
		FROM knn k
		JOIN artist_embeddings ae ON ae.rowid = k.rowid
		JOIN artists a ON a.rowid = k.rowid
		ORDER BY k.distance
	`, embBlob, limit*2+1)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	candidates := make([]artistCandidate, 0, limit*2+1)
	for rows.Next() {
		var c artistCandidate
		if err := rows.Scan(&c.rowid, &c.distance, &c.embedding, &c.id); err != nil {
			return nil, err
		}
		candidates = append(candidates, c)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	rows.Close()

	return d.rankArtistCandidates(artistID, embBlob, candidates, limit)
}

func (d *DB) rankArtistCandidates(artistID string, seedBlob []byte, candidates []artistCandidate, limit int) ([]ArtistNeighbor, error) {
	useCentered := d.artistCount >= minTracksForCentering && d.artistMean != nil
	seedVec := decodeVecF64(seedBlob)
	var seedCentered []float64
	var seedNorm float64
	if useCentered {
		seedCentered = subMean(seedVec, d.artistMean)
		seedNorm = l2norm(seedCentered)
		if seedNorm < minVectorNorm {
			useCentered = false
		}
	}

	type scored struct {
		id         string
		relevance  float64
		similarity float64
		distance   float64
	}
	out := make([]scored, 0, len(candidates))
	for _, c := range candidates {
		if c.id == artistID {
			continue
		}
		rawCos := 1 - c.distance
		s := rawCos
		sim := clamp01(rawCos)
		dist := c.distance
		if useCentered {
			cv := decodeVecF64(c.embedding)
			cc := subMean(cv, d.artistMean)
			n := l2norm(cc)
			if n >= minVectorNorm {
				s = dot(seedCentered, cc) / (seedNorm * n)
			} else {
				s = -1
			}
			sim = clamp01((s + 1) / 2)
			dist = 1 - sim
		}
		out = append(out, scored{id: c.id, relevance: s, similarity: sim, distance: dist})
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].relevance == out[j].relevance {
			return out[i].id < out[j].id
		}
		return out[i].relevance > out[j].relevance
	})
	if len(out) > limit {
		out = out[:limit]
	}
	results := make([]ArtistNeighbor, len(out))
	for i, c := range out {
		results[i] = ArtistNeighbor{
			ArtistID:   c.id,
			Distance:   c.distance,
			Similarity: c.similarity,
		}
	}
	return results, nil
}

func (d *DB) GetSonicPath(startID, endID string, maxSteps int) ([]TrackOut, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	if err := d.ensureEmbeddingStats(); err != nil {
		return nil, err
	}

	var endVecRowID int64
	err := d.db.QueryRow("SELECT vec_rowid FROM track_vec_map WHERE subsonic_id = ?", endID).Scan(&endVecRowID)
	if err != nil {
		return nil, nil
	}

	var endEmbBlob []byte
	err = d.db.QueryRow("SELECT embedding FROM track_embeddings WHERE rowid = ?", endVecRowID).Scan(&endEmbBlob)
	if err != nil {
		return nil, nil
	}

	opts := DefaultSimilarityOptions()
	opts.Deduplicate = false
	opts.DuplicateThreshold = 0
	opts.ArtistCap = 0
	opts.Diversify = false
	opts.Expand = 0

	mean := d.stats.mean()
	useCentered := d.stats.count >= minTracksForCentering
	endVec := decodeVecF64(endEmbBlob)
	var endCentered []float64
	var endNorm float64
	if useCentered {
		endCentered = subMean(endVec, mean)
		endNorm = l2norm(endCentered)
		if endNorm < minVectorNorm {
			useCentered = false
		}
	}

	visited := make(map[string]bool)
	path := make([]TrackOut, 0)
	currentID := startID

	for i := 0; i < maxSteps; i++ {
		var meta TrackOut
		err := d.db.QueryRow(
			"SELECT subsonic_id, title, album_name, artist_id, artist_name FROM tracks WHERE subsonic_id = ?",
			currentID,
		).Scan(&meta.SubsonicID, &meta.Title, &meta.AlbumName, &meta.ArtistID, &meta.ArtistName)
		if err != nil {
			break
		}
		path = append(path, meta)
		visited[currentID] = true

		if currentID == endID {
			break
		}

		neighbours, err := d.getNeighborTracksUnlocked(currentID, 50, opts)
		if err != nil || len(neighbours) == 0 {
			break
		}

		var best string
		bestDist := math.Inf(1)

		for _, n := range neighbours {
			if visited[n.SubsonicID] {
				continue
			}
			var nEmbBlob []byte
			err := d.db.QueryRow(`
				SELECT te.embedding
				FROM track_vec_map m
				JOIN track_embeddings te ON te.rowid = m.vec_rowid
				WHERE m.subsonic_id = ?`, n.SubsonicID).Scan(&nEmbBlob)
			if err != nil {
				continue
			}

			var dist float64
			if useCentered {
				nc := subMean(decodeVecF64(nEmbBlob), mean)
				nn := l2norm(nc)
				if nn < minVectorNorm {
					dist = 1
				} else {
					dist = 1 - dot(nc, endCentered)/(nn*endNorm)
				}
			} else {
				dist = 1 - cosine(decodeVecF64(nEmbBlob), endVec)
			}

			if dist < bestDist {
				bestDist = dist
				best = n.SubsonicID
			}
		}

		if best == "" {
			break
		}
		currentID = best
	}

	return path, nil
}
