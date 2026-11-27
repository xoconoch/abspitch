package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

type Server struct {
	db *DB
}

func (s *Server) writeJSON(w http.ResponseWriter, status int, data interface{}) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(data)
}

func (s *Server) writeError(w http.ResponseWriter, status int, detail string) {
	s.writeJSON(w, status, Detail{Detail: detail})
}

func (s *Server) handleTracks(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		limit := 50
		offset := 0
		if qLimit := r.URL.Query().Get("limit"); qLimit != "" {
			if l, err := strconv.Atoi(qLimit); err == nil && l >= 1 {
				if l > 500 {
					l = 500
				}
				limit = l
			}
		}
		if qOffset := r.URL.Query().Get("offset"); qOffset != "" {
			if o, err := strconv.Atoi(qOffset); err == nil && o >= 0 {
				offset = o
			}
		}

		tracks, err := s.db.GetAllTracks(limit, offset)
		if err != nil {
			s.writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		s.writeJSON(w, http.StatusOK, tracks)

	case http.MethodPost:
		var track TrackIn
		if err := json.NewDecoder(r.Body).Decode(&track); err != nil {
			s.writeError(w, http.StatusUnprocessableEntity, "invalid JSON body: "+err.Error())
			return
		}
		if len(track.Embedding) != Dimensions {
			s.writeError(w, http.StatusUnprocessableEntity, fmt.Sprintf("embedding must have length %d, got %d", Dimensions, len(track.Embedding)))
			return
		}

		if err := s.db.InsertTrack(track); err != nil {
			s.writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		s.writeJSON(w, http.StatusCreated, Detail{Detail: fmt.Sprintf("track %s inserted", track.SubsonicID)})

	default:
		http.Error(w, "Method Not Allowed", http.StatusMethodNotAllowed)
	}
}

func (s *Server) handleTrackCount(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "Method Not Allowed", http.StatusMethodNotAllowed)
		return
	}
	count, err := s.db.TrackCount()
	if err != nil {
		s.writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	s.writeJSON(w, http.StatusOK, CountResponse{Count: count})
}

func (s *Server) handleTrackByID(w http.ResponseWriter, r *http.Request) {
	// Path pattern: /tracks/{subsonic_id} or /tracks/{subsonic_id}/neighbors or /tracks/{subsonic_id}/neighbors/by-artists
	path := strings.TrimPrefix(r.URL.Path, "/tracks/")
	parts := strings.Split(path, "/")
	subsonicID := parts[0]

	if len(parts) == 1 {
		switch r.Method {
		case http.MethodGet:
			track, err := s.db.GetTrack(subsonicID)
			if err != nil {
				s.writeError(w, http.StatusInternalServerError, err.Error())
				return
			}
			if track == nil {
				s.writeError(w, http.StatusNotFound, "track not found")
				return
			}
			s.writeJSON(w, http.StatusOK, track)

		case http.MethodDelete:
			deleted, err := s.db.DeleteTrack(subsonicID)
			if err != nil {
				s.writeError(w, http.StatusInternalServerError, err.Error())
				return
			}
			if !deleted {
				s.writeError(w, http.StatusNotFound, "track not found")
				return
			}
			s.writeJSON(w, http.StatusOK, Detail{Detail: fmt.Sprintf("track %s deleted", subsonicID)})

		default:
			http.Error(w, "Method Not Allowed", http.StatusMethodNotAllowed)
		}
		return
	}

	if len(parts) == 2 && parts[1] == "neighbors" {
		if r.Method != http.MethodGet {
			http.Error(w, "Method Not Allowed", http.StatusMethodNotAllowed)
			return
		}
		exists, err := s.db.TrackExists(subsonicID)
		if err != nil {
			s.writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		if !exists {
			s.writeError(w, http.StatusNotFound, "track not found")
			return
		}

		limit := 20
		if qLimit := r.URL.Query().Get("limit"); qLimit != "" {
			if l, err := strconv.Atoi(qLimit); err == nil && l >= 1 {
				if l > 200 {
					l = 200
				}
				limit = l
			}
		}
		opts := parseSimilarityOptions(r)

		neighbors, err := s.db.GetNeighborTracks(subsonicID, limit, opts)
		if err != nil {
			s.writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		s.writeJSON(w, http.StatusOK, neighbors)
		return
	}

	if len(parts) == 3 && parts[1] == "neighbors" && parts[2] == "by-artists" {
		if r.Method != http.MethodGet {
			http.Error(w, "Method Not Allowed", http.StatusMethodNotAllowed)
			return
		}
		exists, err := s.db.TrackExists(subsonicID)
		if err != nil {
			s.writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		if !exists {
			s.writeError(w, http.StatusNotFound, "track not found")
			return
		}

		artistIDs := r.URL.Query()["artist_ids"]
		limit := 100
		if qLimit := r.URL.Query().Get("limit"); qLimit != "" {
			if l, err := strconv.Atoi(qLimit); err == nil && l >= 1 {
				if l > 500 {
					l = 500
				}
				limit = l
			}
		}
		opts := parseSimilarityOptions(r)

		neighbors, err := s.db.GetNeighborTracksByArtists(subsonicID, artistIDs, limit, opts)
		if err != nil {
			s.writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		s.writeJSON(w, http.StatusOK, neighbors)
		return
	}

	http.NotFound(w, r)
}

func (s *Server) handleArtists(w http.ResponseWriter, r *http.Request) {
	// Path pattern: /artists/{artist_id}/neighbors
	path := strings.TrimPrefix(r.URL.Path, "/artists/")
	parts := strings.Split(path, "/")
	if len(parts) == 2 && parts[1] == "neighbors" {
		if r.Method != http.MethodGet {
			http.Error(w, "Method Not Allowed", http.StatusMethodNotAllowed)
			return
		}
		artistID := parts[0]
		exists, err := s.db.ArtistExists(artistID)
		if err != nil {
			s.writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		if !exists {
			s.writeError(w, http.StatusNotFound, "artist not found")
			return
		}

		limit := 20
		if qLimit := r.URL.Query().Get("limit"); qLimit != "" {
			if l, err := strconv.Atoi(qLimit); err == nil && l >= 1 {
				if l > 200 {
					l = 200
				}
				limit = l
			}
		}

		neighbors, err := s.db.GetNeighborArtists(artistID, limit)
		if err != nil {
			s.writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		s.writeJSON(w, http.StatusOK, neighbors)
		return
	}

	http.NotFound(w, r)
}

func (s *Server) handleSonicPath(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "Method Not Allowed", http.StatusMethodNotAllowed)
		return
	}
	start := r.URL.Query().Get("start")
	end := r.URL.Query().Get("end")
	if start == "" || end == "" {
		s.writeError(w, http.StatusUnprocessableEntity, "both start and end query params are required")
		return
	}

	path, err := s.db.GetSonicPath(start, end, 30)
	if err != nil {
		s.writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	if len(path) == 0 {
		s.writeError(w, http.StatusNotFound, "could not build path")
		return
	}
	s.writeJSON(w, http.StatusOK, path)
}

func (s *Server) handleAdmin(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method Not Allowed", http.StatusMethodNotAllowed)
		return
	}
	switch strings.TrimPrefix(r.URL.Path, "/admin/") {
	case "rebuild-stats":
		if err := s.db.RebuildStats(); err != nil {
			s.writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		s.writeJSON(w, http.StatusOK, Detail{Detail: "embedding stats rebuilt"})
	case "rebuild-artists":
		if err := s.db.RebuildArtists(); err != nil {
			s.writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		s.writeJSON(w, http.StatusOK, Detail{Detail: "artist embeddings rebuilt"})
	default:
		http.NotFound(w, r)
	}
}

func parseSimilarityOptions(r *http.Request) SimilarityOptions {
	opts := DefaultSimilarityOptions()
	q := r.URL.Query()

	switch strings.ToLower(q.Get("mode")) {
	case "raw":
		opts.Mode = SimilarityModeRaw
	case "centered":
		opts.Mode = SimilarityModeCentered
	case "hybrid":
		opts.Mode = SimilarityModeHybrid
	}

	if v := q.Get("deduplicate"); v != "" {
		opts.Deduplicate = v != "false" && v != "0"
	}
	if v, err := strconv.ParseFloat(q.Get("expand"), 64); err == nil {
		opts.Expand = clamp01(v)
	}
	alpha := q.Get("hubness_alpha")
	if alpha == "" {
		alpha = q.Get("alpha")
	}
	if v, err := strconv.ParseFloat(alpha, 64); err == nil {
		opts.HubnessAlpha = clamp01(v)
	}
	if v, err := strconv.Atoi(q.Get("artist_cap")); err == nil && v >= 0 {
		if v > 50 {
			v = 50
		}
		opts.ArtistCap = v
	}
	if v := q.Get("diversify"); v != "" {
		opts.Diversify = v != "false" && v != "0"
	}
	if v, err := strconv.ParseFloat(q.Get("mmr_lambda"), 64); err == nil {
		opts.MMRLambda = clamp01(v)
	}
	if v, err := strconv.ParseFloat(q.Get("duplicate_threshold"), 64); err == nil {
		opts.DuplicateThreshold = clamp01(v)
	}
	if v, err := strconv.ParseFloat(q.Get("min_similarity"), 64); err == nil {
		opts.MinSimilarity = clamp01(v)
	}

	return opts
}

func main() {
	host := flag.String("host", "127.0.0.1", "host to listen on")
	port := flag.Int("port", 8100, "port to listen on")
	dbPath := flag.String("db", "abspitch.db", "path to SQLite database file")
	eval := flag.Bool("eval", false, "evaluate similarity modes on the library and exit")
	evalSeeds := flag.Int("eval-seeds", 100, "number of seeds used by --eval")
	evalK := flag.Int("eval-k", 10, "neighbours per seed used by --eval")
	flag.Parse()

	// Ensure parent dir of DB exists
	dir := filepath.Dir(*dbPath)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0755); err != nil {
			log.Fatalf("failed to create db directory: %v", err)
		}
	}

	database, err := OpenDB(*dbPath)
	if err != nil {
		log.Fatalf("failed to open database: %v", err)
	}
	defer database.Close()

	if *eval {
		if err := runEval(database, *evalSeeds, *evalK); err != nil {
			log.Fatalf("evaluation failed: %v", err)
		}
		return
	}

	server := &Server{db: database}

	mux := http.NewServeMux()
	mux.HandleFunc("/tracks", server.handleTracks)
	mux.HandleFunc("/tracks/count", server.handleTrackCount)
	mux.HandleFunc("/tracks/", server.handleTrackByID)
	mux.HandleFunc("/artists/", server.handleArtists)
	mux.HandleFunc("/sonic-path", server.handleSonicPath)
	mux.HandleFunc("/admin/", server.handleAdmin)

	addr := fmt.Sprintf("%s:%d", *host, *port)
	log.Printf("Absolute Pitch Go server listening on %s (db: %s)", addr, *dbPath)
	if err := http.ListenAndServe(addr, mux); err != nil {
		log.Fatalf("server error: %v", err)
	}
}
