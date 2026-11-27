package main

import (
	"fmt"
	"sort"
	"strings"
	"time"
)

type evalResult struct {
	mode          SimilarityMode
	seeds         int
	k             int
	sameArtist    float64
	sameAlbum     float64
	duplicateRate float64
	uniqueArtists float64
	top1HubShare  float64
	latencyMs     float64
}

// runEval measures artist/album coherence, duplicate rate, and latency for the
// raw, centered, and hybrid rankers on the current library. It is a proxy for
// perceptual precision: same-artist and same-album matches are not always
// "correct", but a ranking that cannot recover them is almost certainly wrong.
func runEval(db *DB, seedCount, k int) error {
	if seedCount < 1 {
		seedCount = 1
	}
	if k < 1 {
		k = 1
	}

	ids, err := sampleTrackIDs(db, seedCount)
	if err != nil {
		return err
	}
	if len(ids) == 0 {
		fmt.Println("no tracks in the library")
		return nil
	}

	modes := []SimilarityMode{SimilarityModeRaw, SimilarityModeCentered, SimilarityModeHybrid}
	results := make([]evalResult, 0, len(modes))
	for _, mode := range modes {
		opts := DefaultSimilarityOptions()
		opts.Mode = mode
		// Measure the ranking itself, not the post-filters.
		opts.Deduplicate = false
		opts.DuplicateThreshold = 0

		type seed struct {
			id       string
			artistID string
			album    string
			title    string
		}
		seeds := make([]seed, 0, len(ids))
		for _, id := range ids {
			var s seed
			err := db.db.QueryRow(
				"SELECT artist_id, album_name, title FROM tracks WHERE subsonic_id = ?", id,
			).Scan(&s.artistID, &s.album, &s.title)
			if err == nil {
				s.id = id
				seeds = append(seeds, s)
			}
		}
		if len(seeds) == 0 {
			continue
		}

		var sameArtist, sameAlbum, duplicates, uniqueArtists int
		top1 := make(map[string]int)
		start := time.Now()
		for _, s := range seeds {
			neighbours, err := db.GetNeighborTracks(s.id, k, opts)
			if err != nil {
				return err
			}
			if len(neighbours) == 0 {
				continue
			}
			top1[neighbours[0].SubsonicID]++
			artistSet := make(map[string]bool, len(neighbours))
			for _, n := range neighbours {
				artistSet[n.ArtistID] = true
				if n.ArtistID == s.artistID {
					sameArtist++
				}
				if n.AlbumName == s.album {
					sameAlbum++
				}
				if n.ArtistID == s.artistID && strings.EqualFold(strings.TrimSpace(n.Title), strings.TrimSpace(s.title)) {
					duplicates++
				}
			}
			uniqueArtists += len(artistSet)
		}
		elapsed := time.Since(start)

		total := float64(len(seeds) * k)
		res := evalResult{
			mode:          mode,
			seeds:         len(seeds),
			k:             k,
			sameArtist:    float64(sameArtist) / total,
			sameAlbum:     float64(sameAlbum) / total,
			duplicateRate: float64(duplicates) / total,
			uniqueArtists: float64(uniqueArtists) / total,
			latencyMs:     float64(elapsed.Milliseconds()) / float64(len(seeds)),
		}
		if len(top1) > 0 {
			counts := make([]int, 0, len(top1))
			for _, c := range top1 {
				counts = append(counts, c)
			}
			sort.Sort(sort.Reverse(sort.IntSlice(counts)))
			res.top1HubShare = float64(counts[0]) / float64(len(seeds))
		}
		results = append(results, res)
	}

	fmt.Printf("%-10s %10s %10s %10s %12s %12s %11s\n",
		"mode", "same_art", "same_album", "dup_rate", "unique_art", "top1_hub", "latency_ms")
	for _, r := range results {
		fmt.Printf("%-10s %10.3f %10.3f %10.3f %12.3f %12.3f %11.2f\n",
			r.mode, r.sameArtist, r.sameAlbum, r.duplicateRate, r.uniqueArtists,
			r.top1HubShare, r.latencyMs)
	}
	return nil
}

func sampleTrackIDs(db *DB, count int) ([]string, error) {
	rows, err := db.db.Query("SELECT subsonic_id FROM tracks ORDER BY subsonic_id")
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	all := make([]string, 0, count)
	for rows.Next() {
		var id string
		if err := rows.Scan(&id); err != nil {
			return nil, err
		}
		all = append(all, id)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if len(all) <= count {
		return all, nil
	}
	step := len(all) / count
	if step < 1 {
		step = 1
	}
	sampled := make([]string, 0, count)
	for i := 0; i < len(all) && len(sampled) < count; i += step {
		sampled = append(sampled, all[i])
	}
	return sampled, nil
}
