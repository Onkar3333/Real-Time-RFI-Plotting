from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from rfi_huber_analysis import analyze_row, parse_row_spectrum, get_fully_covered_bands, plot_analysis


st.set_page_config(page_title="Huber RFI UI", layout="wide")
st.title("Huber Regression RFI Analysis")

st.sidebar.header("Input")
uploaded_file = st.sidebar.file_uploader("Upload tab-separated txt file", type=["txt"])

if uploaded_file is None:
    st.info("Upload a txt file to begin Huber-based RFI analysis.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file, sep="\t", header=None)
except Exception as exc:
    st.error(f"Failed to read file: {exc}")
    st.stop()

if df.empty:
    st.error("Uploaded file is empty.")
    st.stop()

st.sidebar.header("Row Selection")
row_index = st.sidebar.slider(
    "Row index",
    min_value=0,
    max_value=max(0, len(df) - 1),
    value=max(0, len(df) - 1),
    step=1,
)

selected_row = df.iloc[row_index]

try:
    freq_mhz, _ = parse_row_spectrum(selected_row)
except Exception as exc:
    st.error(f"Failed to parse selected row: {exc}")
    st.stop()

covered_bands = get_fully_covered_bands(freq_mhz)
if not covered_bands:
    st.error("No fully covered predefined band found for selected row.")
    st.stop()

st.sidebar.header("Analysis Controls")
band_name = st.sidebar.selectbox("Band", options=["auto"] + sorted(covered_bands.keys()), index=0)
sigma_multiplier = st.sidebar.slider("Strong sigma", min_value=2.0, max_value=6.0, value=3.0, step=0.5)
degree = st.sidebar.slider("Huber polynomial degree", min_value=1, max_value=8, value=4, step=1)
epsilon = st.sidebar.slider("Huber epsilon", min_value=1.0, max_value=3.0, value=1.35, step=0.05)
alpha = st.sidebar.number_input("Huber alpha", min_value=0.0, value=0.0001, step=0.0001, format="%.4f")
max_iter = st.sidebar.slider("Huber max iterations", min_value=100, max_value=3000, value=800, step=100)
show_threshold = st.sidebar.checkbox("Show threshold line", value=True)

try:
    result = analyze_row(
        row=selected_row,
        band_name=band_name,
        sigma_multiplier=sigma_multiplier,
        degree=degree,
        epsilon=epsilon,
        alpha=alpha,
        max_iter=max_iter,
    )
except Exception as exc:
    st.error(f"Analysis failed: {exc}")
    st.stop()

meta_col1, meta_col2, meta_col3, meta_col4 = st.columns(4)
meta_col1.metric("Row Index", row_index)
meta_col2.metric("Station", result["station"])
meta_col3.metric("Band", result["band_name"])
meta_col4.metric("Timestamp", result["timestamp"])

stats_col1, stats_col2, stats_col3, stats_col4, stats_col5 = st.columns(5)
stats_col1.metric("Bandwidth Points", int(result["total_bw_points"]))
stats_col2.metric("Detected RFI Points", int(result["detected_points"]))
stats_col3.metric("Corrupted % (Points)", f"{result['corrupted_pct_bw']:.2f}%")
stats_col4.metric("Known % (Bandwidth)", f"{result['known_pct_bw']:.2f}%")
stats_col5.metric("Unknown % (Bandwidth)", f"{result['unknown_pct_bw']:.2f}%")

st.caption(
    f"Known points: {result['known_points']} | Unknown points: {result['unknown_points']} | "
    f"Known names: {result['known_names']}"
)

st.pyplot(plot_analysis(result, show_threshold=show_threshold), width="stretch")

st.subheader("Detected RFI Points")
points_df = result["points_df"]
if points_df.empty:
    st.write("No RFI points crossed threshold for selected row.")
else:
    st.dataframe(points_df, width="stretch")

    csv_data = points_df.to_csv(index=False).encode("utf-8")
    out_name = Path(uploaded_file.name).stem
    st.download_button(
        label="Download detected points CSV",
        data=csv_data,
        file_name=f"{out_name}_row{row_index}_huber_points.csv",
        mime="text/csv",
    )

st.subheader("Unknown Frequencies")
if points_df.empty:
    st.write("No unknown frequencies (no detections).")
else:
    unknown_df = points_df[points_df["RFI Class"] == "Unknown RFI"].copy()
    if unknown_df.empty:
        st.write("No unknown frequencies in selected row.")
    else:
        st.dataframe(unknown_df[["Frequency (MHz)", "Power (dB)", "RFI Name(s)"]], width="stretch")
