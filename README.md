# Absolute Pitch

Lightweight Go backend serving as a track embedding store for OpenSubsonic servers. Uses SQLite and `sqlite-vec` for 1024-dimensional vector similarity searches. Similarity ranking uses centered cosine plus a hubness penalty by default, with optional query expansion, MMR diversification, duplicate suppression, and per-artist caps.

## Run with Docker

```bash
docker run -d \
  -p 8100:8100 \
  -v ./data:/data \
  ghcr.io/xoconoch/abspitch:latest
```

Database is saved at `/data/abspitch.db`.

This is supposed to run in the same machine as your subsonic server. Since it
lacks any form of authentication, it is highly encouraged **not to expose to
the public internet**.

Once you have this running, you must populate it with the
[absmouth](https://github.com/xoconoch/absmouth) client so that you can
actually start exploring your music collection.

The current recommended pipeline is absmouth with `muq_v0.2.0.onnx`:
30-second windows, hidden-state layer `0`, per-chunk normalization, and
`FORCE_REPROCESS_ALL=true` for the first run after upgrading from the old
10-second model. Layer `0` is the best default for the centered cosine
ranking used here.

## Integrations

[abspitch-nv](https://github.com/xoconoch/abspitch-nv): Navidrome plugin

## Development

```bash
# Enter nix devshell
nix develop

# Run the server locally
go run . --host 127.0.0.1 --port 8100 --db abspitch.db

# Run tests
go test -v ./...

# Compare raw / centered / hybrid ranking on your library
go run . --db abspitch.db --eval --eval-seeds 200 --eval-k 10
```

`--eval` is a proxy: it reports same-artist/same-album coherence, duplicate
rate, top-1 hub share, and latency. Centering can lower same-artist coherence
because it partially removes artist identity, so pair the numbers with listening
tests rather than optimizing a single column.

## API Endpoints

### Tracks
* `POST /tracks` - Insert or replace track and its 1024-d embedding.
* `DELETE /tracks/{id}` - Delete track and refresh artist average embedding.
* `GET /tracks` - Paginated track list.
* `GET /tracks/count` - Get total track count.

### Similarity & Recommendations
* `GET /tracks/{id}/neighbors` - K-nearest tracks (centered cosine + hubness correction by default).
* `GET /tracks/{id}/neighbors/by-artists` - K-nearest tracks filtered to list of artist IDs.
* `GET /artists/{id}/neighbors` - K-nearest artists (centered cosine of averaged track embeddings).
* `GET /sonic-path` - Greedy path (playlist) connecting start and end track in embedding space.
* `POST /admin/rebuild-stats` - Force a rebuild of the library mean used for centered cosine.
* `POST /admin/rebuild-artists` - Recompute all artist centroids (run once after upgrading from an older database).

Neighbor responses include both `distance` and `similarity` (0..1). In the
default `hybrid` mode `distance = 1 - similarity`; in `raw` mode `distance` is
the literal cosine distance from `sqlite-vec`.

#### Similarity query parameters

The track neighbor endpoints accept these query parameters:

| Parameter | Default | Description |
| --- | --- | --- |
| `mode` | `hybrid` | `raw`, `centered`, or `hybrid` (centered cosine + hubness penalty). |
| `limit` | `20` | Number of results. |
| `deduplicate` | `true` | Remove same artist+title and near-duplicate tracks. |
| `duplicate_threshold` | `0.995` | Centered-cosine threshold for audio near-duplicates (`0` disables). |
| `min_similarity` | `0` | Drop results below this similarity (`0` disables). |
| `artist_cap` | `0` | Max results per artist (`0` disables). The seed artist counts as one. |
| `diversify` | `false` | Use MMR to spread results across the library. |
| `mmr_lambda` | `0.85` | Relevance/diversity trade-off when `diversify=true`. |
| `expand` | `0` | Query-expansion weight; blends the seed with its top matches (`0` disables). |
| `hubness_alpha` | `0.15` | Weight of the hubness penalty in `hybrid` mode. |

Centering subtracts the library mean before computing cosine, which removes
the dominant "generic" direction shared by most embeddings. The hubness penalty
then suppresses tracks that are close to everything. Both are computed from the
stored vectors and require no re-embedding. Stats are maintained incrementally
on insert/delete and rebuilt automatically when an existing database lacks them.

Note: `distance` in `centered`/`hybrid` mode is a relevance distance, not a
literal cosine distance. Use `similarity` for thresholds.

### Upgrading an existing database

The track-mean stats table is created and rebuilt automatically on first start.
Artist centroids are updated incrementally, but to apply the new per-track
normalization to an existing library, call `POST /admin/rebuild-artists` once
after upgrading.
