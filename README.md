# Atlantic US Top 50 — Playlist Intelligence

**Live demo:** [Open the Streamlit application](https://atlantic-us-top50-playlist-analysis-k46vm2bxfwgexbcimejmd6.streamlit.app/)

An interactive data analytics project exploring US Top 50 chart performance across songs, artists, albums, and time. The application uses Python, pandas, Streamlit and Plotly to turn chart snapshots into an exploratory dashboard.

## Dataset

The included [Atlantic_United_States.csv](Atlantic_United_States.csv) contains 27,800 raw records from 18 May 2024 through 27 November 2025, across 555 distinct dates. The dashboard parses dates, removes exact duplicates, and retains the first observation for each date and chart position. After this step there are **27,750 chart-position observations**, 297 distinct artist labels and 977 distinct song/artist pairs.

| Field | Meaning |
| --- | --- |
| `date` | Chart snapshot date (day-month-year) |
| `position` | Position on the chart; 1 is best |
| `song`, `artist` | Song title and artist label |
| `popularity` | Popularity score in the source dataset (not stream counts) |
| `duration_ms` | Track duration in milliseconds |
| `album_type`, `total_tracks` | Release type and track count |
| `is_explicit` | Explicit-content flag |
| `album_cover_url` | Cover-image URL used as an album identifier in the dashboard |

The source platform, collection process and license are not documented in the original repository. Confirm these before reusing or redistributing the dataset outside this project.

## Findings from the cleaned dataset

- **Taylor Swift** has the most chart-position appearances by artist label (2,015), followed by Zach Bryan (1,857) and Morgan Wallen (1,669). Appearances are not unique days or stream counts.
- **Something in the Orange — Zach Bryan** appears on 536 distinct dates, ahead of Last Night (492) and I Remember Everything (446).
- **Not Like Us — Kendrick Lamar** leads observed number-one positions (48), followed by Lovin On Me (38) and Taste (35).
- **47.9%** of cleaned observations are labeled explicit; this describes chart appearances, not the percentage of unique tracks or artists.
- **71.0%** of cleaned observations belong to album-type releases (as recorded by `album_type`).

Data quality note: 1 March 2025 has 100 raw rows for 50 chart positions, including repeated rank keys. The dashboard's first-record rule reduces this date to one observation per position; its conflicting records should be validated against the original source.

## Dashboard functionality

- Filter by date, artist, rank and album type.
- Examine daily and monthly popularity trends.
- Compare songs using rank, longevity and popularity.
- Explore artist performance and album-level chart presence.
- Compare release type, explicit status and track duration.

## Run locally

```bash
python -m venv .venv
# Activate the environment for your operating system.
pip install -r requirements.txt
streamlit run dashboard.py
```

## Project structure

```text
dashboard.py                       Streamlit application
Untitled.ipynb                     Original exploratory notebook
Atlantic_United_States.csv         Included chart observations
requirements.txt                  Python dependencies
.streamlit/                       Application configuration
```

## Limitations and future work

Chart rank and popularity score do not measure total streams or causality. The window is bounded by the supplied dataset, so longevity is observed chart presence, not necessarily lifetime performance. A future version should validate duplicate snapshots, document the data source, add reproducible tests and report further insights by time period.
