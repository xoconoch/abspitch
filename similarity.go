package main

import (
	"encoding/binary"
	"math"
	"sort"
	"strings"
)

// Similarity tuning constants.
const (
	// Centering needs a few samples before the library mean is meaningful.
	// Below this threshold raw cosine is more reliable than centered cosine.
	minTracksForCentering = 8
	// Number of tracks used as the reference set for the hubness estimate.
	hubnessRefCount = 64
	// Vectors whose centered norm is below this are effectively the library
	// mean (hub vectors) and are excluded from centered ranking.
	minVectorNorm = 1e-4
)

type SimilarityMode string

const (
	// SimilarityModeRaw is the legacy behaviour: raw cosine over the stored
	// track vectors, with no centering or hubness correction.
	SimilarityModeRaw SimilarityMode = "raw"
	// SimilarityModeCentered removes the library mean before comparing vectors.
	SimilarityModeCentered SimilarityMode = "centered"
	// SimilarityModeHybrid adds a hubness penalty on top of centered cosine.
	SimilarityModeHybrid SimilarityMode = "hybrid"
)

// SimilarityOptions controls the two-stage similarity search.
type SimilarityOptions struct {
	Mode               SimilarityMode
	Expand             float64 // query expansion weight, 0 disables it
	HubnessAlpha       float64 // weight of the hubness penalty
	ArtistCap          int     // max tracks per artist, 0 disables the cap
	Diversify          bool    // use MMR to diversify the result set
	MMRLambda          float64 // relevance/diversity trade-off for MMR
	DuplicateThreshold float64 // audio near-duplicate threshold, 0 disables it
	MinSimilarity      float64 // drop results below this similarity, 0 disables it
	Deduplicate        bool    // remove same artist+title and near-duplicates
}

func DefaultSimilarityOptions() SimilarityOptions {
	return SimilarityOptions{
		Mode:               SimilarityModeHybrid,
		Expand:             0,
		HubnessAlpha:       0.15,
		ArtistCap:          0,
		Diversify:          false,
		MMRLambda:          0.85,
		DuplicateThreshold: 0.995,
		MinSimilarity:      0,
		Deduplicate:        true,
	}
}

func (o SimilarityOptions) normalized() SimilarityOptions {
	switch o.Mode {
	case SimilarityModeRaw, SimilarityModeCentered, SimilarityModeHybrid:
	default:
		o.Mode = SimilarityModeHybrid
	}
	o.Expand = clamp01(o.Expand)
	o.HubnessAlpha = clamp01(o.HubnessAlpha)
	o.MMRLambda = clamp01(o.MMRLambda)
	if o.ArtistCap < 0 {
		o.ArtistCap = 0
	}
	o.DuplicateThreshold = clamp01(o.DuplicateThreshold)
	o.MinSimilarity = clamp01(o.MinSimilarity)
	return o
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

// embeddingStats tracks the sum of all stored track vectors so the library
// mean can be maintained incrementally.
type embeddingStats struct {
	count int64
	sum   []float64
}

func newEmbeddingStats() embeddingStats {
	return embeddingStats{sum: make([]float64, Dimensions)}
}

func (s embeddingStats) clone() embeddingStats {
	out := embeddingStats{count: s.count, sum: make([]float64, Dimensions)}
	copy(out.sum, s.sum)
	return out
}

func (s *embeddingStats) add(vec []float32, delta int64) {
	if s.sum == nil {
		s.sum = make([]float64, Dimensions)
	}
	n := len(vec)
	if n > Dimensions {
		n = Dimensions
	}
	for i := 0; i < n; i++ {
		s.sum[i] += float64(vec[i]) * float64(delta)
	}
	s.count += delta
}

func (s embeddingStats) mean() []float64 {
	mean := make([]float64, Dimensions)
	if s.count <= 0 || s.sum == nil {
		return mean
	}
	inv := 1.0 / float64(s.count)
	for i := 0; i < Dimensions && i < len(s.sum); i++ {
		mean[i] = s.sum[i] * inv
	}
	return mean
}

func encodeF64(vec []float64) []byte {
	buf := make([]byte, len(vec)*8)
	for i, v := range vec {
		binary.LittleEndian.PutUint64(buf[i*8:], math.Float64bits(v))
	}
	return buf
}

func decodeF64(blob []byte) []float64 {
	n := len(blob) / 8
	vec := make([]float64, n)
	for i := 0; i < n; i++ {
		vec[i] = math.Float64frombits(binary.LittleEndian.Uint64(blob[i*8 : (i+1)*8]))
	}
	return vec
}

func decodeVecF64(blob []byte) []float64 {
	n := len(blob) / 4
	out := make([]float64, n)
	for i := 0; i < n; i++ {
		bits := binary.LittleEndian.Uint32(blob[i*4 : (i+1)*4])
		out[i] = float64(math.Float32frombits(bits))
	}
	return out
}

func subMean(vec, mean []float64) []float64 {
	out := make([]float64, len(vec))
	for i := range vec {
		if i < len(mean) {
			out[i] = vec[i] - mean[i]
		} else {
			out[i] = vec[i]
		}
	}
	return out
}

func dot(a, b []float64) float64 {
	var sum float64
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

func l2norm(vec []float64) float64 {
	var sum float64
	for _, v := range vec {
		sum += v * v
	}
	return math.Sqrt(sum)
}

func cosine(a, b []float64) float64 {
	na := l2norm(a)
	nb := l2norm(b)
	if na < minVectorNorm || nb < minVectorNorm {
		return 0
	}
	return dot(a, b) / (na * nb)
}

type referenceVector struct {
	vec  []float64 // centered and normalized
	norm float64
}

// ensureHubnessReferences (re)builds the fixed reference set used to estimate
// how "generic" a track is. A track that is close to many arbitrary reference
// tracks is a hub and gets penalised during ranking.
func (d *DB) ensureHubnessReferences() {
	if d.refEpoch == d.vectorEpoch && d.hubnessRefs != nil {
		return
	}
	d.hubnessRefs = nil
	d.hubnessCache = make(map[int64]float64)
	d.refEpoch = d.vectorEpoch

	if d.stats.count < minTracksForCentering {
		return
	}
	mean := d.stats.mean()

	rows, err := d.db.Query("SELECT vec_rowid FROM track_vec_map ORDER BY vec_rowid")
	if err != nil {
		return
	}
	ids := make([]int64, 0, hubnessRefCount)
	for rows.Next() {
		var id int64
		if err := rows.Scan(&id); err != nil {
			rows.Close()
			return
		}
		ids = append(ids, id)
	}
	rows.Close()
	if len(ids) == 0 {
		return
	}

	step := len(ids) / hubnessRefCount
	if step < 1 {
		step = 1
	}
	selected := make([]int64, 0, hubnessRefCount)
	for i := 0; i < len(ids) && len(selected) < hubnessRefCount; i += step {
		selected = append(selected, ids[i])
	}

	blobs, err := d.fetchEmbeddings(selected)
	if err != nil {
		return
	}
	for _, id := range selected {
		blob, ok := blobs[id]
		if !ok {
			continue
		}
		cv := subMean(decodeVecF64(blob), mean)
		n := l2norm(cv)
		if n < minVectorNorm {
			continue
		}
		for i := range cv {
			cv[i] /= n
		}
		d.hubnessRefs = append(d.hubnessRefs, referenceVector{vec: cv, norm: 1})
	}
	if d.hubnessRefs == nil {
		// Mark the attempt as complete even when every reference vector was
		// degenerate (for example, a library of identical embeddings).
		d.hubnessRefs = []referenceVector{}
	}
}

func (d *DB) hubnessBias(rowid int64, centered []float64, norm float64) float64 {
	if norm < minVectorNorm || len(d.hubnessRefs) == 0 {
		return 0
	}
	if bias, ok := d.hubnessCache[rowid]; ok {
		return bias
	}
	var sum float64
	for _, ref := range d.hubnessRefs {
		sum += dot(centered, ref.vec) / (norm * ref.norm)
	}
	bias := sum / float64(len(d.hubnessRefs))
	d.hubnessCache[rowid] = bias
	return bias
}

func (d *DB) fetchEmbeddings(rowids []int64) (map[int64][]byte, error) {
	out := make(map[int64][]byte, len(rowids))
	if len(rowids) == 0 {
		return out, nil
	}
	placeholders := make([]string, len(rowids))
	args := make([]interface{}, len(rowids))
	for i, id := range rowids {
		placeholders[i] = "?"
		args[i] = id
	}
	query := "SELECT rowid, embedding FROM track_embeddings WHERE rowid IN (" + strings.Join(placeholders, ",") + ")"
	rows, err := d.db.Query(query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	for rows.Next() {
		var id int64
		var blob []byte
		if err := rows.Scan(&id, &blob); err != nil {
			return nil, err
		}
		out[id] = blob
	}
	return out, rows.Err()
}

type artistCandidate struct {
	rowid     int64
	id        string
	distance  float64
	embedding []byte
}

type scoredCandidate struct {
	rowid       int64
	track       TrackNeighbor
	embedding   []byte
	rawVec      []float64
	centered    []float64
	norm        float64
	rawCos      float64
	centeredCos float64
	relevance   float64
	similarity  float64
	distance    float64
}

func (d *DB) rankTrackCandidates(
	seedBlob []byte,
	seedArtistID, seedTitle string,
	candidates []scoredCandidate,
	limit int,
	opts SimilarityOptions,
) []TrackNeighbor {
	if limit <= 0 || len(candidates) == 0 {
		return []TrackNeighbor{}
	}

	mean := d.stats.mean()
	useCentered := opts.Mode != SimilarityModeRaw && d.stats.count >= minTracksForCentering

	seedVec := decodeVecF64(seedBlob)
	var seedCentered []float64
	var seedNorm float64
	if useCentered {
		seedCentered = subMean(seedVec, mean)
		seedNorm = l2norm(seedCentered)
		if seedNorm < minVectorNorm {
			useCentered = false
		}
	}

	for i := range candidates {
		c := &candidates[i]
		c.rawCos = 1 - c.track.Distance
		c.rawVec = decodeVecF64(c.embedding)
		if useCentered {
			c.centered = subMean(c.rawVec, mean)
			c.norm = l2norm(c.centered)
			if c.norm >= minVectorNorm {
				c.centeredCos = dot(seedCentered, c.centered) / (seedNorm * c.norm)
			} else {
				c.centeredCos = -1
			}
		}
	}

	if useCentered && opts.Expand > 0 {
		applyQueryExpansion(seedCentered, seedNorm, candidates, opts.Expand)
	}

	for i := range candidates {
		c := &candidates[i]
		if useCentered {
			relevance := c.centeredCos
			if opts.Mode == SimilarityModeHybrid && opts.HubnessAlpha > 0 {
				relevance -= opts.HubnessAlpha * d.hubnessBias(c.rowid, c.centered, c.norm)
			}
			c.relevance = relevance
			c.similarity = clamp01((relevance + 1) / 2)
			c.distance = 1 - c.similarity
		} else {
			c.relevance = c.rawCos
			c.similarity = clamp01(c.rawCos)
			c.distance = c.track.Distance
		}
		c.track.Distance = c.distance
		c.track.Similarity = c.similarity
	}

	sort.SliceStable(candidates, func(i, j int) bool {
		if candidates[i].relevance == candidates[j].relevance {
			return candidates[i].rowid < candidates[j].rowid
		}
		return candidates[i].relevance > candidates[j].relevance
	})

	selected := make([]scoredCandidate, 0, limit)
	seen := make(map[string]bool)
	if opts.Deduplicate {
		seen[dedupKey(seedArtistID, seedTitle)] = true
	}
	artistCounts := make(map[string]int)
	if opts.ArtistCap > 0 {
		artistCounts[seedArtistID] = 1
	}

	eligible := func(c *scoredCandidate) bool {
		if opts.MinSimilarity > 0 && c.similarity < opts.MinSimilarity {
			return false
		}
		if opts.Deduplicate {
			if seen[dedupKey(c.track.ArtistID, c.track.Title)] {
				return false
			}
			if opts.DuplicateThreshold > 0 && c.track.ArtistID == seedArtistID {
				if useCentered && seedNorm >= minVectorNorm && c.norm >= minVectorNorm {
					sim := dot(seedCentered, c.centered) / (seedNorm * c.norm)
					if sim >= opts.DuplicateThreshold {
						return false
					}
				} else if c.rawVec != nil {
					if cosine(seedVec, c.rawVec) >= opts.DuplicateThreshold {
						return false
					}
				}
			}
			if isAudioDuplicate(*c, selected, opts.DuplicateThreshold) {
				return false
			}
		}
		if opts.ArtistCap > 0 && artistCounts[c.track.ArtistID] >= opts.ArtistCap {
			return false
		}
		return true
	}

	add := func(c scoredCandidate) {
		selected = append(selected, c)
		if opts.Deduplicate {
			seen[dedupKey(c.track.ArtistID, c.track.Title)] = true
		}
		if opts.ArtistCap > 0 {
			artistCounts[c.track.ArtistID]++
		}
	}

	if !opts.Diversify {
		for i := range candidates {
			if len(selected) >= limit {
				break
			}
			c := &candidates[i]
			if !eligible(c) {
				continue
			}
			add(*c)
		}
	} else {
		remaining := candidates
		for len(selected) < limit && len(remaining) > 0 {
			best := -1
			bestScore := math.Inf(-1)
			for i := range remaining {
				c := &remaining[i]
				if !eligible(c) {
					continue
				}
				diversity := 0.0
				for j := range selected {
					sim := candidateSimilarity(*c, selected[j])
					if sim > diversity {
						diversity = sim
					}
				}
				score := opts.MMRLambda*c.similarity - (1-opts.MMRLambda)*diversity
				if score > bestScore {
					bestScore = score
					best = i
				}
			}
			if best < 0 {
				break
			}
			add(remaining[best])
			remaining = append(remaining[:best], remaining[best+1:]...)
		}
	}

	out := make([]TrackNeighbor, len(selected))
	for i, c := range selected {
		out[i] = c.track
	}
	return out
}

func applyQueryExpansion(seed []float64, seedNorm float64, candidates []scoredCandidate, beta float64) {
	if seedNorm < minVectorNorm {
		return
	}
	// Pick the three strongest initial matches as expansion terms.
	type ranked struct {
		idx int
		cos float64
	}
	top := make([]ranked, 0, 3)
	for i := range candidates {
		if candidates[i].norm < minVectorNorm {
			continue
		}
		top = append(top, ranked{idx: i, cos: candidates[i].centeredCos})
	}
	sort.SliceStable(top, func(i, j int) bool { return top[i].cos > top[j].cos })
	if len(top) > 3 {
		top = top[:3]
	}

	q := make([]float64, Dimensions)
	for i := range q {
		if i < len(seed) {
			q[i] = seed[i] / seedNorm
		}
	}
	used := 0
	for _, t := range top {
		if t.cos <= 0 {
			continue
		}
		c := &candidates[t.idx]
		for i := range q {
			if i < len(c.centered) {
				q[i] += beta * t.cos * c.centered[i] / c.norm
			}
		}
		used++
	}
	if used == 0 {
		return
	}
	qn := l2norm(q)
	if qn < minVectorNorm {
		return
	}
	for i := range candidates {
		c := &candidates[i]
		if c.norm < minVectorNorm {
			continue
		}
		c.centeredCos = dot(q, c.centered) / (qn * c.norm)
	}
}

func isAudioDuplicate(c scoredCandidate, selected []scoredCandidate, threshold float64) bool {
	if threshold <= 0 {
		return false
	}
	for i := range selected {
		s := selected[i]
		if c.track.ArtistID != s.track.ArtistID {
			continue
		}
		if candidateSimilarity(c, s) >= threshold {
			return true
		}
	}
	return false
}

func candidateSimilarity(a, b scoredCandidate) float64 {
	if a.centered != nil && b.centered != nil && a.norm >= minVectorNorm && b.norm >= minVectorNorm {
		return dot(a.centered, b.centered) / (a.norm * b.norm)
	}
	if a.rawVec != nil && b.rawVec != nil {
		return cosine(a.rawVec, b.rawVec)
	}
	return 0
}

func dedupKey(artistID, title string) string {
	return artistID + ":" + strings.ToLower(strings.TrimSpace(title))
}
