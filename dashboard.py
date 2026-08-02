import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Atlantic US Top 50",
    page_icon="🎵",
    layout="wide"
)

# ── Styling ───────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Circular+Std:wght@400;700&family=Inter:wght@300;400;500;600&display=swap');

/* ── Base ── */
.stApp {
    background-color: #0a0a0f;
    color: #ffffff;
    font-family: 'Inter', sans-serif;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background-color: #111116;
    border-right: 1px solid #1db95422;
}

section[data-testid="stSidebar"] .stMarkdown p {
    color: #6a6a8a;
    font-size: 11px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

/* ── Metric cards ── */
div[data-testid="metric-container"] {
    background-color: #141420;
    border: 1px solid #1e1e2e;
    border-left: 3px solid #1db954;
    border-radius: 8px;
    padding: 16px;
}

div[data-testid="metric-container"] label {
    color: #6a6a8a !important;
    font-size: 11px !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 28px !important;
    font-weight: 600 !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background-color: #111116;
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
    border: 1px solid #1e1e2e;
}

.stTabs [data-baseweb="tab"] {
    color: #6a6a8a;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 500;
    padding: 8px 16px;
}

.stTabs [aria-selected="true"] {
    background-color: #158a3e !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}

/* ── Headings ── */
h1 {
    color: #ffffff;
    font-weight: 700;
    letter-spacing: -0.02em;
}

h2, h3 {
    color: #ffffff;
    font-weight: 600;
    border-left: 3px solid #1db954;
    padding-left: 18px;
    margin-top: 28px;
    margin-bottom: 16px;
}

/* ── Waveform signature element ── */
.waveform {
    display: flex;
    align-items: center;
    gap: 3px;
    margin: 8px 0 24px 0;
}

.waveform span {
    display: inline-block;
    width: 3px;
    background: #1db954;
    border-radius: 2px;
    opacity: 0.8;
}

/* ── Dataframe ── */
.stDataFrame {
    border: 1px solid #1e1e2e;
    border-radius: 8px;
}

/* ── Selectbox, multiselect ── */
div[data-baseweb="select"] > div {
    background-color: #141420 !important;
    border-color: #1e1e2e !important;
    color: #ffffff !important;
}

/* ── Slider ── */
div[data-testid="stSlider"] div[role="slider"] {
    background-color: #1db954 !important;
}

/* ── Radio ── */
div[data-testid="stRadio"] label {
    color: #a0a0b0 !important;
}

/* ── General text ── */
p, li {
    color: #a0a0b0;
}

/* ── Scrollbar ── */
::-webkit-scrollbar {
    width: 6px;
}
::-webkit-scrollbar-track {
    background: #0a0a0f;
}
::-webkit-scrollbar-thumb {
    background: #1db954;
    border-radius: 3px;
}

/* Softer multiselect tags */
span[data-baseweb="tag"] {
    background-color: #158a3e !important;
    border-radius: 4px !important;
}
</style>
""", unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("Atlantic_United_States.csv")
    
    #----------CLEANING------------------
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df = df.drop_duplicates()
    df = df.copy()
    df = df.drop_duplicates(subset=["date", "position"], keep="first")
    
    #----------FEATURE ENGINEERING------------------
    df["duration_mins"] = df["duration_ms"]/60000
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.month_name()
    
    df["duration_bucket"] = pd.cut(
    df["duration_mins"],
    bins=[0, 2, 3, 4, 5, 6, 7, 99],
    labels=["<2 min", "2-3 min", "3-4 min", "4-5 min", "5-6 min", "6-7 min", ">7 min"]
    )
    
    df["album_size"] = pd.cut(
    df["total_tracks"],
    bins=[0, 1, 5, 15, 25, 999],
    labels=["Single (1)", "EP (2-5)", "Standard Album (6-15)", "Large Album (16-25)", "Massive Album (25+)"]
    )
    
    df["album_id"] = df["album_cover_url"].factorize()[0]
    
    #----------------Making SUMMARY DATAFRAMES----------------
    
    #song_df
    song_df = df.groupby(["song", "artist"]).agg(
    days_on_chart = ("date", "nunique"),
    avg_rank = ("position", "mean"),
    best_rank = ("position", "min"),
    worst_rank = ("position", "max"),
    rank_volatility = ("position", "std"),
    avg_popularity = ("popularity", "mean"),
    peak_popularity = ("popularity", "max")
    ).reset_index()
    song_df["rank_volatility"] = song_df["rank_volatility"].fillna(0)
    song_df["avg_rank_flipped"] = 51 - song_df["avg_rank"]
    
    song_first_appearance = df.sort_values("date").groupby(["song", "artist"]).first()[["position"]].reset_index()
    song_first_appearance.columns = ["song", "artist", "entry_rank"]
    song_df = song_df.merge(song_first_appearance, on=["song", "artist"], how="left")
    
    song_last_appearance = df.sort_values("date").groupby(["song", "artist"]).last()[["position"]].reset_index()
    song_last_appearance.columns = ["song", "artist", "exit_rank"]
    song_df = song_df.merge(song_last_appearance, on=["song", "artist"], how="left")
    
    song_df["entry_to_exit"] = song_df["exit_rank"] - song_df["entry_rank"]
    song_df["rank_change"] = song_df["entry_rank"] - song_df["avg_rank"]
    
    #artist_df
    artist_df = df.groupby("artist").agg(
    unique_songs = ("song", "nunique"),
    total_days = ("date", "nunique"),
    avg_rank = ("position", "mean"),
    best_rank = ("position", "min"),
    avg_popularity = ("popularity", "mean"),
    ).reset_index()
    
    #album_df
    album_df = df.groupby("album_id").agg(
    artist=("artist", "first"),
    album_type=("album_type", "first"),
    total_tracks=("total_tracks", "first"),
    songs_that_charted=("song", "nunique"),
    total_appearances=("song", "count"),
    avg_rank=("position", "mean"),
    avg_popularity=("popularity", "mean"),
    album_cover_url=("album_cover_url", "first")
    ).reset_index()
    
    # explicit analysis
    explicit_df = df.groupby("is_explicit").agg(
        avg_rank=("position", "mean"),
        avg_popularity=("popularity", "mean"),
        total_appearances=("song", "count"),
        unique_songs=("song", "nunique")
    ).reset_index()
    explicit_df["avg_appearances_per_song"] = (
        explicit_df["total_appearances"] / explicit_df["unique_songs"]
    ).round(2)

# duration analysis
    duration_df = df.groupby("duration_bucket", observed=False).agg(
        avg_rank=("position", "mean"),
        avg_popularity=("popularity", "mean"),
        unique_songs=("song", "nunique")
    ).reset_index()

# album size analysis
    album_size_df = df.groupby("album_size", observed=False).agg(
        avg_rank=("position", "mean"),
        avg_popularity=("popularity", "mean"),
        unique_songs=("song", "nunique")
    ).reset_index()

# monthly analysis
    monthly_df = df.groupby(["year", "month", "month_name"]).agg(
        avg_rank=("position", "mean"),
        avg_popularity=("popularity", "mean"),
        unique_songs=("song", "nunique")
    ).reset_index().sort_values(["year", "month"])
    monthly_df["year_month"] = monthly_df["year"].astype(str) + "-" + monthly_df["month"].astype(str).str.zfill(2)

    return df, song_df, artist_df, album_df, explicit_df, duration_df, album_size_df, monthly_df

df, song_df, artist_df, album_df, explicit_df, duration_df, album_size_df, monthly_df = load_data()

PLOTLY_DARK = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#a0a0b0', family='Inter'),
    xaxis=dict(gridcolor='#1a1a2e', linecolor='#1e1e2e', zerolinecolor='#1e1e2e'),
    yaxis=dict(gridcolor='#1a1a2e', linecolor='#1e1e2e', zerolinecolor='#1e1e2e'),
    colorway=['#1db954', '#4ade80', '#86efac', '#ffffff', '#6a6a8a']
)

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎛️ Filters")
    
    #DATE RANGE
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()
    
    date_range = st.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    #ARTIST FILTER
    all_artists = sorted(df["artist"].unique())
    selected_artists = st.multiselect(
        "Filter by artist (blank = All)",
        options = all_artists
    )
    
    #RANK RANGE
    rank_range = st.slider("Rank Range", 1, 50, (1, 50), step=1)
    
    #ALBUM TYPE
    album_types = st.multiselect(
        "Album Type",
        options=["album", "single", "compilation"],
        default=["album", "single", "compilation"]
    )
    
    #Explicit Filter
    explicit_filter = st.radio(
        "Content",
        ["All", "Explicit Only", "Clean Only"]
    )
    
    
# ── Apply filters ─────────────────────────────────────────────
if len(date_range) == 2:
    d1, d2 = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    
else:
    d1, d2 = pd.Timestamp(min_date), pd.Timestamp(max_date)
    
fdf = df[
    (df["date"] >= d1) & (df["date"] <= d2) &
    (df["position"] >= rank_range[0]) & (df["position"] <= rank_range[1]) &
    (df["album_type"].isin(album_types))
]

if selected_artists:
    fdf = fdf[df["artist"].isin(selected_artists)]
    
if explicit_filter == "Explicit Only":
    fdf = fdf[fdf["is_explicit"] == True]
    
elif explicit_filter == "Clean Only":
    fdf = fdf[fdf["is_explicit"] == False]


# ── Header ────────────────────────────────────────────────────
st.markdown("""
<div style="display:flex; align-items:center; gap:16px; margin-bottom:4px;">
    <span style="font-size:11px; letter-spacing:0.2em; color:#1db954; 
    text-transform:uppercase; font-weight:600;">
        Atlantic Recording Corporation
    </span>
</div>
<h1 style="margin:0; font-size:38px;">US Top 50 · Playlist Intelligence</h1>
<div class="waveform">
    <span style="height:8px"></span>
    <span style="height:16px"></span>
    <span style="height:24px"></span>
    <span style="height:32px"></span>
    <span style="height:20px"></span>
    <span style="height:28px"></span>
    <span style="height:12px"></span>
    <span style="height:24px"></span>
    <span style="height:36px"></span>
    <span style="height:20px"></span>
    <span style="height:16px"></span>
    <span style="height:28px"></span>
    <span style="height:8px"></span>
</div>
""", unsafe_allow_html=True)

# ── KPI Cards ─────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)

k1.metric("Snapshot Days", f"{fdf['date'].nunique():,}")
k2.metric("Unique Songs", f"{fdf['song'].nunique():,}")
k3.metric("Unique Artists", f"{fdf['artist'].nunique():,}")
k4.metric("Avg Popularity", f"{fdf['popularity'].mean():.1f}")
k5.metric("Explicit Share", f"{fdf['is_explicit'].mean()*100:.1f}%")

# ── Tabs ──────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📅 Timeline & Rankings",
    "🎵 Song Analysis", 
    "🎤 Artist Analysis",
    "🏷️ Content Attributes",
    "💿 Album Analysis"
])

with tab1:
    st.markdown('<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">Daily Popularity Trend</h2>', unsafe_allow_html=True)
    
    daily = fdf.groupby("date").agg(
        avg_popularity=("popularity", "mean"),
        unique_songs=("song", "nunique")
    ).reset_index()
    
    fig = px.line(
        daily, x="date", y="avg_popularity",
        title="Average Popularity Over Time",
        labels={"avg_popularity": "Avg Popularity", "date": "Date"}
    )
    
    fig.update_layout(
            yaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e'),
            xaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e')
        )
    
    fig.update_layout(
    **PLOTLY_DARK
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">Song Rank Trajectory</h2>', unsafe_allow_html=True)
    
    available_songs = sorted(fdf["song"].unique())
    selected_songs = st.multiselect(
        "Select songs to track (max 6)",
        options=available_songs,
        default=available_songs[:3] if len(available_songs) >= 3 else available_songs,
        max_selections=6
    )
    
    if selected_songs:
        trajectory_df = fdf[fdf["song"].isin(selected_songs)]
        
        fig2 = px.line(
            trajectory_df,
            x="date",
            y="position",
            color="song",
            title="Rank Trajectory Over Time",
            labels={"position": "Rank", "date": "Date", "song": "Song"}
        )
        
        fig2.update_layout(
            yaxis=dict(autorange="reversed", gridcolor='#1a1a2e', linecolor='#1a1a2e'),
            xaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e')
        )
        
        fig2.update_layout(
            **PLOTLY_DARK
        )
        
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Select at least one song to see its trajectory.")
        

with tab2:
    st.markdown('<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">Song Performance — Rank vs Popularity</h2>', unsafe_allow_html=True)
    
    # Filter song_df based on fdf songs
    f_song_df = song_df[song_df["song"].isin(fdf["song"].unique())].copy()
    
    min_days = st.slider(
        "Minimum days on chart", 
        1, 300, 50,
        key="song_days_slider"
    )
    
    plot_songs = f_song_df[f_song_df["days_on_chart"] >= min_days]
    
    fig3 = px.scatter(
        plot_songs,
        x="avg_rank",
        y="avg_popularity",
        size="days_on_chart",
        hover_name="song",
        hover_data={"artist": True, "days_on_chart": True, 
                    "best_rank": True, "avg_popularity": True},
        title=f"Rank vs Popularity — Songs with {min_days}+ Days on Chart",
        labels={
            "avg_rank": "Avg Rank (lower = better)",
            "avg_popularity": "Avg Popularity",
            "days_on_chart": "Days on Chart"
        }
    )
    
    fig3.update_layout(
        xaxis=dict(autorange="reversed", gridcolor='#1a1a2e', linecolor='#1a1a2e'),
        yaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e')
    )
    
    fig3.update_layout(
        **PLOTLY_DARK
    )
    
    st.plotly_chart(fig3, use_container_width=True)
    
    st.markdown('<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">Song Leaderboard</h2>', unsafe_allow_html=True)
    
    sort_options = {
        "Days on Chart": "days_on_chart",
        "Avg Popularity": "avg_popularity", 
        "Best Rank": "best_rank",
        "Rank Volatility": "rank_volatility"
    }
    
    sort_by = st.selectbox(
        "Sort by",
        options=list(sort_options.keys()),
        key="song_sort"
    )
    
    ascending = sort_by == "Best Rank"  # lower is better for rank
    
    top_songs = f_song_df.sort_values(
        sort_options[sort_by], 
        ascending=ascending
    ).head(15)[["song", "artist", "days_on_chart", "avg_rank", 
                "best_rank", "rank_volatility", "avg_popularity"]]
    
    top_songs.columns = ["Song", "Artist", "Days on Chart", 
                         "Avg Rank", "Best Rank", "Volatility", "Avg Popularity"]
    
    st.dataframe(top_songs, use_container_width=True, hide_index=True)
    
    # Entry VS Exit Behavior
    st.markdown('<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">Song Entry vs Exit Behavior</h2>', unsafe_allow_html=True)
    
    f_song_df2 = song_df[song_df["song"].isin(fdf["song"].unique())].copy()
    
    fig_ee = px.scatter(
        f_song_df2,
        x="entry_rank",
        y="exit_rank",
        color="days_on_chart",
        hover_name="song",
        hover_data={"artist": True, "days_on_chart": True,
                    "entry_rank": True, "exit_rank": True},
        color_continuous_scale="Greens_r",
        title="Entry Rank vs Exit Rank (above diagonal = declined)",
        labels={
            "entry_rank": "Entry Rank",
            "exit_rank": "Exit Rank",
            "days_on_chart": "Days on Chart"
        }
    )
    
    # Add diagonal reference line
    fig_ee.add_shape(
        type="line",
        x0=1, y0=1, x1=50, y1=50,
        line=dict(color="red", dash="dash", width=1)
    )
    
    fig_ee.update_layout(
        xaxis=dict(autorange="reversed", gridcolor='#1a1a2e', linecolor='#1a1a2e'),
        yaxis=dict(autorange="reversed", gridcolor='#1a1a2e', linecolor='#1a1a2e')
    )
    
    fig_ee.update_layout(
        **PLOTLY_DARK
    )
    
    st.plotly_chart(fig_ee, use_container_width=True)
    
with tab3:
    # Artist Dominance Leaderboard
    st.markdown('<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">Artist Dominance Leaderboard</h2>', unsafe_allow_html=True)
    
    f_artist_df = artist_df[artist_df["artist"].isin(fdf["artist"].unique())].copy()
    
    top_n = st.slider("Top N Artists", 5, 30, 10, key="artist_n")
    
    top_artists = f_artist_df.nlargest(top_n, "total_days")
    
    fig4 = px.bar(
        top_artists,
        x="total_days",
        y="artist",
        orientation="h",
        color="avg_popularity",
        color_continuous_scale="Greens",
        title=f"Top {top_n} Artists by Total Days on Chart",
        labels={
            "total_days": "Total Days on Chart",
            "artist": "Artist",
            "avg_popularity": "Avg Popularity"
        },
        text="unique_songs"
    )
    
    fig4.update_layout(
        yaxis=dict(autorange="reversed", gridcolor='#1a1a2e', linecolor='#1a1a2e'),
        xaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e')
    )
    
    fig4.update_layout(
        **PLOTLY_DARK
    )
    
    fig4.update_traces(texttemplate="%{text} songs", textposition="inside")
    st.plotly_chart(fig4, use_container_width=True) 
    
    # Artist Deep Dive
    st.markdown('<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">Artist Deep Dive</h2>', unsafe_allow_html=True)
    
    all_chart_artists = sorted(fdf["artist"].unique())
    selected_artist = st.selectbox(
        "Select Artist",
        options=all_chart_artists,
        key="artist_select"
    )
    
    if selected_artist:
        artist_data = fdf[fdf["artist"].str.contains(
            selected_artist, case=False, na=False
        )]
        
        # Artist KPIs
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Days on Chart", artist_data["date"].nunique())
        a2.metric("Unique Songs", artist_data["song"].nunique())
        a3.metric("Best Rank", f"#{(artist_data['position'].min())}")
        a4.metric("Avg Popularity", f"{artist_data['popularity'].mean():.1f}")
        
        # Artist songs performance
        artist_songs = song_df[
            song_df["artist"].str.contains(selected_artist, case=False, na=False)
        ].sort_values("days_on_chart", ascending=False)
        
        fig5 = px.scatter(
            artist_songs,
            x="avg_rank",
            y="avg_popularity",
            size="days_on_chart",
            hover_name="song",
            title=f"{selected_artist} — Song Performance",
            labels={
                "avg_rank": "Avg Rank (lower=better)",
                "avg_popularity": "Avg Popularity"
            }
        )
        
        fig5.update_layout(
            xaxis=dict(autorange="reversed", gridcolor='#1a1a2e', linecolor='#1a1a2e'),
            yaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e')
        )
        
        fig5.update_layout(
            **PLOTLY_DARK
        )
        
        st.plotly_chart(fig5, use_container_width=True)
        
        # Monthly presence
        st.markdown(f'<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">{selected_artist} — Monthly Chart Presence</h2>', unsafe_allow_html=True)
        
        artist_monthly = artist_data.groupby(
            ["year", "month", "month_name"]
        ).agg(
            unique_songs=("song", "nunique"),
            avg_rank=("position", "mean")
        ).reset_index().sort_values(["year", "month"])
        
        artist_monthly["year_month"] = (
            artist_monthly["year"].astype(str) + "-" + 
            artist_monthly["month"].astype(str).str.zfill(2)
        )
        
        fig6 = px.bar(
            artist_monthly,
            x="year_month",
            y="unique_songs",
            color="avg_rank",
            color_continuous_scale="Greens_r",
            title=f"{selected_artist} — Unique Songs per Month (color = avg rank)",
            labels={
                "year_month": "Month",
                "unique_songs": "Unique Songs",
                "avg_rank": "Avg Rank"
            }
        )
        
        fig6.update_layout(
            yaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e'),
            xaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e')
        )
        
        fig6.update_layout(
            **PLOTLY_DARK
        )
        
        st.plotly_chart(fig6, use_container_width=True)
        

with tab4:
    
    # Explicit vs Clean
    st.markdown('<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">Explicit vs Clean Performance</h2>', unsafe_allow_html=True)
    
    f_explicit = fdf.groupby("is_explicit").agg(
        avg_rank=("position", "mean"),
        avg_popularity=("popularity", "mean"),
        unique_songs=("song", "nunique"),
        total_appearances=("song", "count")
    ).reset_index()
    f_explicit["avg_appearances_per_song"] = (
        f_explicit["total_appearances"] / f_explicit["unique_songs"]
    ).round(2)
    f_explicit["label"] = f_explicit["is_explicit"].map(
        {True: "Explicit", False: "Clean"}
    )
    
    e1, e2 = st.columns(2)
    
    with e1:
        fig7 = px.bar(
            f_explicit,
            x="label",
            y="avg_rank",
            color="label",
            color_discrete_map={"Explicit": "#535353", "Clean": "#1db954"},
            title="Avg Rank — Explicit vs Clean",
            labels={"label": "", "avg_rank": "Avg Rank (lower=better)"}
        )
        
        fig7.update_layout(
            yaxis=dict(autorange="reversed", gridcolor='#1a1a2e', linecolor='#1a1a2e'),
            xaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e')
        )
        
        fig7.update_layout(
            **PLOTLY_DARK
        )
        
        st.plotly_chart(fig7, use_container_width=True)
    
    with e2:
        fig8 = px.bar(
            f_explicit,
            x="label",
            y="avg_appearances_per_song",
            color="label",
            color_discrete_map={"Explicit": "#535353", "Clean": "#1db954"},
            title="Avg Chart Longevity — Explicit vs Clean",
            labels={"label": "", "avg_appearances_per_song": "Avg Days on Chart"}
        )
        
        fig8.update_layout(
            xaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e'),
            yaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e')
        )
        
        fig8.update_layout(
            **PLOTLY_DARK
        )
        
        st.plotly_chart(fig8, use_container_width=True)
        
        
    # Duration Analysis
    st.markdown('<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">Song Duration Impact</h2>', unsafe_allow_html=True)
    
    f_duration = fdf.groupby("duration_bucket", observed=False).agg(
        avg_rank=("position", "mean"),
        avg_popularity=("popularity", "mean"),
        unique_songs=("song", "nunique")
    ).reset_index()
    
    d1, d2 = st.columns(2)
    
    with d1:
        fig9 = px.bar(
            f_duration,
            x="duration_bucket",
            y="avg_rank",
            color="avg_rank",
            color_continuous_scale="Greens_r",
            title="Avg Rank by Song Duration",
            labels={
                "duration_bucket": "Duration",
                "avg_rank": "Avg Rank (lower=better)"
            }
        )
        
        fig9.update_layout(
            yaxis=dict(autorange="reversed", gridcolor='#1a1a2e', linecolor='#1a1a2e'),
            xaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e'), 
            showlegend=False
        )
        
        fig9.update_layout(
            **PLOTLY_DARK
        )
        st.plotly_chart(fig9, use_container_width=True)
    
    with d2:
        fig10 = px.bar(
            f_duration,
            x="duration_bucket",
            y="avg_popularity",
            color="avg_popularity",
            color_continuous_scale="Greens",
            title="Avg Popularity by Song Duration",
            labels={
                "duration_bucket": "Duration",
                "avg_popularity": "Avg Popularity"
            }
        )
        
        fig10.update_layout(
            xaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e'),
            yaxis=dict(gridcolor='#1a1a2e', linecolor='#1a1a2e')
        )
        
        fig10.update_layout(
            **PLOTLY_DARK
        )
        
        st.plotly_chart(fig10, use_container_width=True)
        
    

with tab5:
    # Top Albums Leaderboard
    st.markdown('<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">Top Albums by Chart Presence</h2>', unsafe_allow_html=True)
    
    top_albums = album_df.nlargest(15, "total_appearances")[
        ["artist", "total_tracks", "songs_that_charted",
         "total_appearances", "avg_rank", "avg_popularity"]
    ].round(2)
    top_albums.columns = ["Artist", "Total Tracks", "Songs Charted",
                          "Total Appearances", "Avg Rank", "Avg Popularity"]
    st.dataframe(top_albums, use_container_width=True, hide_index=True)
    
    # Album Type Performance
    st.markdown('<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">Album Type Performance</h2>', unsafe_allow_html=True)
    
    f_album_type = fdf.groupby("album_type").agg(
        avg_rank=("position", "mean"),
        avg_popularity=("popularity", "mean"),
        unique_songs=("song", "nunique"),
        avg_appearances=("song", "count")
    ).reset_index()
    f_album_type["avg_appearances_per_song"] = (
        f_album_type["avg_appearances"] / f_album_type["unique_songs"]
    ).round(2)
    
    at1, at2 = st.columns(2)
    
    with at1:
        fig_at1 = px.bar(
            f_album_type,
            x="album_type",
            y="avg_popularity",
            color="avg_rank",
            color_continuous_scale="Greens_r",
            title="Avg Popularity by Album Type",
            labels={
                "album_type": "Album Type",
                "avg_popularity": "Avg Popularity",
                "avg_rank": "Avg Rank"
            }
        )
        fig_at1.update_layout(**PLOTLY_DARK)
        st.plotly_chart(fig_at1, use_container_width=True)
    
    with at2:
        fig_at2 = px.bar(
            f_album_type,
            x="album_type",
            y="avg_appearances_per_song",
            color="avg_rank",
            color_continuous_scale="Greens_r",
            title="Avg Chart Longevity by Album Type",
            labels={
                "album_type": "Album Type",
                "avg_appearances_per_song": "Avg Days on Chart",
                "avg_rank": "Avg Rank"
            }
        )
        fig_at2.update_layout(**PLOTLY_DARK)
        st.plotly_chart(fig_at2, use_container_width=True)
    
    # Album Size Performance
    st.markdown('<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">Album Size Impact</h2>', unsafe_allow_html=True)
    
    f_album_size = fdf.groupby("album_size", observed=False).agg(
        avg_rank=("position", "mean"),
        avg_popularity=("popularity", "mean"),
        unique_songs=("song", "nunique")
    ).reset_index()
    
    as1, as2 = st.columns(2)
    
    with as1:
        fig_as1 = px.bar(
            f_album_size,
            x="album_size",
            y="avg_rank",
            color="avg_rank",
            color_continuous_scale="Greens_r",
            title="Avg Rank by Album Size",
            labels={
                "album_size": "Album Size",
                "avg_rank": "Avg Rank (lower=better)"
            }
        )
        fig_as1.update_layout(yaxis=dict(autorange="reversed"))
        fig_as1.update_layout(**PLOTLY_DARK)
        st.plotly_chart(fig_as1, use_container_width=True)
    
    with as2:
        fig_as2 = px.bar(
            f_album_size,
            x="album_size",
            y="avg_popularity",
            color="avg_popularity",
            color_continuous_scale="Greens",
            title="Avg Popularity by Album Size",
            labels={
                "album_size": "Album Size",
                "avg_popularity": "Avg Popularity"
            }
        )
        fig_as2.update_layout(**PLOTLY_DARK)
        st.plotly_chart(fig_as2, use_container_width=True)
    
    # Album Deep Dive
    st.markdown('<h2 style="border-left: 3px solid #1db954; padding-left: 16px; margin-bottom: 20px;">Album Deep Dive</h2>', unsafe_allow_html=True)
    
    selected_album_artist = st.selectbox(
        "Select Artist to explore albums",
        options=sorted(album_df["artist"].unique()),
        key="album_artist_select"
    )
    
    if selected_album_artist:
        artist_albums = album_df[
            album_df["artist"] == selected_album_artist
        ].sort_values("total_appearances", ascending=False)
        
        st.dataframe(
            artist_albums[["total_tracks", "songs_that_charted",
                           "total_appearances", "avg_rank", "avg_popularity"]].round(2),
            use_container_width=True
        )
        
    