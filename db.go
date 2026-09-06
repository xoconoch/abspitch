package main

import (
	"database/sql"
	"encoding/binary"
	"fmt"
	"math"
	"strings"
	"sync"

	sqlite_vec "github.com/asg017/sqlite-vec-go-bindings/cgo"
	_ "github.com/mattn/go-sqlite3"
)

const Dimensions = 1024

type DB struct {
	db *sql.DB
	mu sync.Mutex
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

	d := &DB{db: conn}
	if err := d.initTables(); err != nil {
		conn.Close()
		return nil, fmt.Errorf("init tables: %w", err)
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
	}

	for _, q := range queries {
		if _, err := d.db.Exec(q); err != nil {
			return fmt.Errorf("exec %q: %w", q, err)
		}
	}
	return nil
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
	err = tx.QueryRow("SELECT vec_rowid FROM track_vec_map WHERE subsonic_id = ?", track.SubsonicID).Scan(&oldVecRowID)
	if err == nil {
		vecRowID = oldVecRowID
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

	return tx.Commit()
}

func (d *DB) DeleteTrack(subsonicID string) (bool, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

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

	if err := tx.Commit(); err != nil {
		return false, err
	}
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
		return nil
	}

	n := float32(len(vectors))
	avg := make([]float32, Dimensions)
	for _, v := range vectors {
		for i := 0; i < Dimensions && i < len(v); i++ {
			avg[i] += v[i]
		}
	}
	for i := 0; i < Dimensions; i++ {
		avg[i] /= n
	}

	avgBlob, err := sqlite_vec.SerializeFloat32(avg)
	if err != nil {
		return err
	}

	if _, err := tx.Exec("DELETE FROM artist_embeddings WHERE rowid = ?", *aRowID); err != nil {
		return err
	}
	if _, err := tx.Exec("INSERT INTO artist_embeddings (rowid, embedding) VALUES (?, ?)", *aRowID, avgBlob); err != nil {
		return err
	}

	return nil
}

func (d *DB) GetNeighborTracks(subsonicID string, limit int, deduplicate bool) ([]TrackNeighbor, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	return d.getNeighborTracksUnlocked(subsonicID, limit, deduplicate)
}

func (d *DB) getNeighborTracksUnlocked(subsonicID string, limit int, deduplicate bool) ([]TrackNeighbor, error) {
	var vecRowID int64
	err := d.db.QueryRow("SELECT vec_rowid FROM track_vec_map WHERE subsonic_id = ?", subsonicID).Scan(&vecRowID)
	if err == sql.ErrNoRows {
		return []TrackNeighbor{}, nil
	}
	if err != nil {
		return nil, err
	}

	var embBlob []byte
	err = d.db.QueryRow("SELECT embedding FROM track_embeddings WHERE rowid = ?", vecRowID).Scan(&embBlob)
	if err == sql.ErrNoRows {
		return []TrackNeighbor{}, nil
	}
	if err != nil {
		return nil, err
	}

	kVal := limit + 1
	if deduplicate {
		kVal = (limit * 5) + 1
	}

	rows, err := d.db.Query(`
		SELECT te.rowid, te.distance
		FROM track_embeddings te
		WHERE te.embedding MATCH ?
		  AND k = ?
		ORDER BY te.distance
	`, embBlob, kVal)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	type neighborMatch struct {
		rowid    int64
		distance float64
	}
	var matches []neighborMatch
	for rows.Next() {
		var m neighborMatch
		if err := rows.Scan(&m.rowid, &m.distance); err != nil {
			return nil, err
		}
		matches = append(matches, m)
	}

	seen := make(map[string]bool)
	if deduplicate {
		var seedArtistID, seedTitle string
		err := d.db.QueryRow("SELECT artist_id, title FROM tracks WHERE subsonic_id = ?", subsonicID).Scan(&seedArtistID, &seedTitle)
		if err == nil {
			seen[seedArtistID+":"+strings.ToLower(strings.TrimSpace(seedTitle))] = true
		}
	}

	var results []TrackNeighbor
	for _, m := range matches {
		var mappedSubsonicID string
		err := d.db.QueryRow("SELECT subsonic_id FROM track_vec_map WHERE vec_rowid = ?", m.rowid).Scan(&mappedSubsonicID)
		if err != nil || mappedSubsonicID == subsonicID {
			continue
		}

		var tn TrackNeighbor
		err = d.db.QueryRow(
			"SELECT subsonic_id, title, album_name, artist_id, artist_name FROM tracks WHERE subsonic_id = ?",
			mappedSubsonicID,
		).Scan(&tn.SubsonicID, &tn.Title, &tn.AlbumName, &tn.ArtistID, &tn.ArtistName)
		if err != nil {
			continue
		}
		tn.Distance = m.distance

		if deduplicate {
			key := tn.ArtistID + ":" + strings.ToLower(strings.TrimSpace(tn.Title))
			if seen[key] {
				continue
			}
			seen[key] = true
		}

		results = append(results, tn)
		if len(results) >= limit {
			break
		}
	}

	if results == nil {
		results = []TrackNeighbor{}
	}
	return results, nil
}

func (d *DB) GetNeighborTracksByArtists(subsonicID string, artistIDs []string, limit int, deduplicate bool) ([]TrackNeighbor, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	raw, err := d.getNeighborTracksUnlocked(subsonicID, limit*5, deduplicate)
	if err != nil {
		return nil, err
	}

	artistSet := make(map[string]bool, len(artistIDs))
	for _, a := range artistIDs {
		artistSet[a] = true
	}

	results := make([]TrackNeighbor, 0)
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

func (d *DB) GetNeighborArtists(artistID string, limit int) ([]ArtistNeighbor, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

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
		SELECT ae.rowid, ae.distance
		FROM artist_embeddings ae
		WHERE ae.embedding MATCH ?
		  AND k = ?
		ORDER BY ae.distance
	`, embBlob, limit+1)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	type neighborMatch struct {
		rowid    int64
		distance float64
	}
	var matches []neighborMatch
	for rows.Next() {
		var m neighborMatch
		if err := rows.Scan(&m.rowid, &m.distance); err != nil {
			return nil, err
		}
		matches = append(matches, m)
	}

	results := make([]ArtistNeighbor, 0)
	for _, m := range matches {
		var artID string
		err := d.db.QueryRow("SELECT artist_id FROM artists WHERE rowid = ?", m.rowid).Scan(&artID)
		if err != nil || artID == artistID {
			continue
		}
		results = append(results, ArtistNeighbor{
			ArtistID: artID,
			Distance: m.distance,
		})
		if len(results) >= limit {
			break
		}
	}

	return results, nil
}

func (d *DB) GetSonicPath(startID, endID string, maxSteps int) ([]TrackOut, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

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

		neighbours, err := d.getNeighborTracksUnlocked(currentID, 50, false)
		if err != nil || len(neighbours) == 0 {
			break
		}

		var best string
		bestDist := math.Inf(1)

		for _, n := range neighbours {
			if visited[n.SubsonicID] {
				continue
			}
			var nVecRowID int64
			err := d.db.QueryRow("SELECT vec_rowid FROM track_vec_map WHERE subsonic_id = ?", n.SubsonicID).Scan(&nVecRowID)
			if err != nil {
				continue
			}

			var nEmbBlob []byte
			err = d.db.QueryRow("SELECT embedding FROM track_embeddings WHERE rowid = ?", nVecRowID).Scan(&nEmbBlob)
			if err != nil {
				continue
			}

			var dist float64
			err = d.db.QueryRow("SELECT vec_distance_cosine(?, ?)", nEmbBlob, endEmbBlob).Scan(&dist)
			if err != nil {
				continue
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
