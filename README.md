# What plays next? Playlist continuation for Deezer

**🏆 Winner – Deezer AI Hackathon, Data Challenge track (November 2026)**
Team **theodoraTEAM**: Faraz, Ponnie, Aiman, Gabriel 

## The challenge

During a 24-hour hackathon organised by Unaite × Deezer, teams had to build a system that **completes unfinished playlists**: for each of 7,000 test playlists, recommend 50 new tracks that were really in it but hidden.

Playlists came in six scenarios, depending on how much was visible:

| Scenario | Visible input | Playlists |
|---|---|---|
| S1 | Title only | 702 |
| S2 | Title + first track | 682 |
| S3 | First 5 tracks | 710 |
| S4 | First 10 tracks | 722 |
| S5 | Title + first 10 tracks | 3,500 |
| S6 | Title + 25 random tracks | 684 |

**Data:** full training playlists, track metadata (artist, album, popularity, lyrics extract), collaborative embeddings and optional audio embeddings. The data belongs to Deezer and is not included in this repository.

**Metric:** harmonic mean of **NDCG@50** (are the right tracks near the top?) and **Recall@50** (how many hidden tracks are found?), averaged over playlists.

## Our approach

A multi-stage recommender: *retrieve broadly, rank precisely, then fuse.*

1. **Retrieve** hundreds of candidate tracks per playlist from several sources: similar playlists, track co-occurrence, title matching, artist and album matches, collaborative embeddings, graph-based and sequential signals.
2. **Rank** the candidates with learned models: gradient-boosted trees (LightGBM / XGBoost) and a neural cross-encoder that compares each candidate with each visible track.
3. **Fuse** three independent models with weighted reciprocal-rank fusion (80 / 15 / 5), with a dedicated policy for title-only playlists.

This repository contains the CPU baseline and the **Thunder GPU pipeline** (learned retrieval, cross-encoder and tree ranking), which produced R13, the main model of our final ensemble.

## Results

| | Public leaderboard | Private leaderboard (final) |
|---|---|---|
| Score | 0.210 | **0.2062** |
| NDCG@50 | 0.253 | 0.2472 |
| Recall@50 | 0.179 | 0.1769 |

Top 3 on the leaderboard, and named **winners of the Data Challenge track** after the final pitch.

**Key lessons:** combining diverse models beat any single architecture; finding more candidates doesn't automatically improve the final top 50; and choosing the final submission carefully kept public and private scores close.

---


Train and run a playlist recommender using local Parquet files. The project includes retrieval, ranking, and evaluation code.

## Local inputs

Place one or more Parquet shards in each of the following directories under a data folder. Choose your own shard names.

| Directory | Required columns | Optional columns |
| --- | --- | --- |
| `catalog/` | `song_id` (string) | `popularity_rank`, `artist_id`, `album_id`, `artist_name`, `collaborative_embedding`, `collaborative_embedding_scale` |
| `train/` | `playlist_id` (string), `tracks` (list of strings) | `title` |
| `queries/` | `playlist_id` (string), `tracks` (list of strings) | `title` |
| `audio/` (with `--audio`) | `song_id` (string), `audio_embedding` (list of numbers) | `audio_embedding_scale` |

Track IDs in playlist rows refer to `song_id` in the catalog. A query's `tracks` are the tracks already visible in the playlist. Provide enough catalog tracks to return 50 recommendations per query after excluding its visible tracks.

Keep input data, model files, and generated predictions outside your Git checkout.

## Run the baseline

Install the Python dependencies, then pass the paths to your own inputs and outputs.

```sh
python -m pip install -r requirements.txt
python -m deezer_apc --dataset /path/to/local-inputs --output /path/to/local-output \
  --baseline-only --validation-playlists 0
```

The output includes `submission.csv` with `playlist_id`, `rank`, and `track_id` columns. Run `python -m deezer_apc --help` for training, validation, and optional feature flags.

The C++ kernels under `thunder_v2/` operate on arrays supplied by the caller.
