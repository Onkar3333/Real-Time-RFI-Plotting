import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="RFI Plot Dashboard", layout="wide")
st.title("RFI Plot Dashboard")


BAND_RANGES_MHZ = {
    "Band-2": (120.0, 250.0),
    "Band-3": (250.0, 500.0),
    "Band-4": (550.0, 850.0),
    "Band-5": (1000.0, 1460.0),
}

RFI_CATALOG = [
    {"name": "Police Wireless", "type": "point", "min_mhz": 163.0, "max_mhz": 163.0},
    {"name": "ATC", "type": "range", "min_mhz": 118.0, "max_mhz": 136.0},
    {"name": "Us military Satellite", "type": "range", "min_mhz": 230.0, "max_mhz": 270.0},
    {"name": "MUOS", "type": "range", "min_mhz": 260.0, "max_mhz": 280.0},
    {"name": "ATC", "type": "point", "min_mhz": 350.0, "max_mhz": 350.0},
    {"name": "Private Land Mobile Radio Services", "type": "point", "min_mhz": 470.0, "max_mhz": 470.0},
    {"name": "TV", "type": "point", "min_mhz": 535.0, "max_mhz": 535.0},
    {"name": "TV", "type": "point", "min_mhz": 540.0, "max_mhz": 540.0},
    {"name": "BSNL", "type": "range", "min_mhz": 793.0, "max_mhz": 803.0},
    {"name": "Jio 5G", "type": "range", "min_mhz": 778.0, "max_mhz": 788.0},
    {"name": "Airtel UL", "type": "range", "min_mhz": 824.0, "max_mhz": 829.0},
    {"name": "Airtel DL", "type": "range", "min_mhz": 869.0, "max_mhz": 878.0},
    {"name": "900 MHz GSM", "type": "range", "min_mhz": 890.0, "max_mhz": 960.0},
    {"name": "Surveillance Radar", "type": "point", "min_mhz": 1090.0, "max_mhz": 1090.0},
    {"name": "GPS Satellite", "type": "range", "min_mhz": 1190.0, "max_mhz": 1320.0},
]


def get_power_values(row: pd.Series) -> np.ndarray:
    return pd.to_numeric(row.iloc[11:], errors="coerce").dropna().to_numpy(dtype=float)


def get_available_bands(f_start_hz: float, f_stop_hz: float) -> dict[str, tuple[float, float]]:
    file_min_mhz = min(f_start_hz, f_stop_hz) / 1e6
    file_max_mhz = max(f_start_hz, f_stop_hz) / 1e6
    available = {}

    for band_name, (band_min, band_max) in BAND_RANGES_MHZ.items():
        if file_min_mhz <= band_min and file_max_mhz >= band_max:
            available[band_name] = (band_min, band_max)

    return available


def classify_rfi_frequency(freq_mhz: float, tolerance_mhz: float) -> list[str]:
    matches: list[str] = []

    for entry in RFI_CATALOG:
        if entry["type"] == "point":
            if abs(freq_mhz - entry["min_mhz"]) <= tolerance_mhz:
                matches.append(entry["name"])
            continue

        band_min = entry["min_mhz"] - tolerance_mhz
        band_max = entry["max_mhz"] + tolerance_mhz
        if band_min <= freq_mhz <= band_max:
            matches.append(entry["name"])

    seen = set()
    unique_matches = []
    for match in matches:
        if match in seen:
            continue
        seen.add(match)
        unique_matches.append(match)

    return unique_matches


def format_rfi_names(matches: list[str]) -> str:
    return ", ".join(matches) if matches else "Unknown RFI"


def infer_baseline_window(power_values: np.ndarray) -> int:
    n_points = len(power_values)
    if n_points < 9:
        return 3

    window = int(round(n_points * 0.08))
    window = max(9, window)
    if window >= n_points:
        window = n_points - 1
    if window % 2 == 0:
        window += 1
    return max(3, min(window, n_points if n_points % 2 == 1 else n_points - 1))


def rolling_lower_envelope_baseline(power_values: np.ndarray, window_size: int) -> np.ndarray:
    baseline = (
        pd.Series(power_values)
        .rolling(window=window_size, center=True, min_periods=max(3, window_size // 3))
        .quantile(0.25)
        .to_numpy(dtype=float)
    )
    if np.isnan(baseline).any():
        valid_indices = np.where(~np.isnan(baseline))[0]
        if len(valid_indices) == 0:
            return np.full_like(power_values, float(np.median(power_values)), dtype=float)
        if len(valid_indices) == 1:
            return np.full_like(power_values, float(baseline[valid_indices[0]]), dtype=float)
        baseline = np.interp(
            np.arange(len(power_values), dtype=float),
            valid_indices.astype(float),
            baseline[valid_indices],
        )
    return baseline.astype(float)


def compute_robust_residual_sigma(residual: np.ndarray) -> tuple[float, float]:
    if len(residual) == 0:
        return 0.0, 1e-12

    working = np.asarray(residual, dtype=float)
    center = float(np.median(working))
    sigma = 1e-12

    for _ in range(3):
        if len(working) == 0:
            break

        center = float(np.median(working))
        noise_floor = working[working <= center]
        sigma_source = noise_floor if len(noise_floor) >= 5 else working

        mad = float(np.median(np.abs(sigma_source - center)))
        sigma = float(1.4826 * mad) if mad > 0 else float(np.std(sigma_source))
        if sigma <= 0:
            sigma = 1e-12

        upper_clip = center + 2.5 * sigma
        clipped = working[working <= upper_clip]
        if len(clipped) < max(8, len(working) // 3):
            break
        if len(clipped) == len(working):
            break
        working = clipped

    return center, sigma


def apply_weak_temporal_persistence(
    freq_mhz: np.ndarray,
    weak_indices: np.ndarray,
    temporal_history_freqs: list[np.ndarray] | None,
    tolerance_mhz: float,
    min_hits: int = 1,
) -> np.ndarray:
    if len(weak_indices) == 0:
        return np.array([], dtype=int)
    if not temporal_history_freqs:
        return np.asarray(weak_indices, dtype=int)

    accepted: list[int] = []
    for idx in np.asarray(weak_indices, dtype=int):
        target_freq = float(freq_mhz[int(idx)])
        hits = 0
        for history_freqs in temporal_history_freqs:
            if len(history_freqs) == 0:
                continue
            if np.any(np.abs(np.asarray(history_freqs, dtype=float) - target_freq) <= tolerance_mhz):
                hits += 1
        if hits >= min_hits:
            accepted.append(int(idx))
    return np.array(accepted, dtype=int)


def compute_rfi_analysis(
    row: pd.Series,
    sigma_multiplier: float,
    band_limits_mhz: tuple[float, float],
    temporal_history_freqs: list[np.ndarray] | None = None,
    min_weak_persistence_hits: int = 1,
) -> dict:
    timestamp = str(row.iloc[1])
    station_info = str(row.iloc[2])
    f_start = float(row.iloc[3])
    f_stop = float(row.iloc[4])

    power_raw = get_power_values(row)
    freqs = np.linspace(f_start, f_stop, len(power_raw))
    band_min_hz = band_limits_mhz[0] * 1e6
    band_max_hz = band_limits_mhz[1] * 1e6
    band_mask = (freqs >= band_min_hz) & (freqs <= band_max_hz)

    freqs = freqs[band_mask]
    power_raw = power_raw[band_mask]

    if len(freqs) < 5:
        raise ValueError("Not enough samples are available inside the selected band for analysis.")

    freq_resolution_mhz = float(abs(freqs[1] - freqs[0]) / 1e6) if len(freqs) > 1 else 1.0

    baseline_window = infer_baseline_window(power_raw)
    baseline = rolling_lower_envelope_baseline(power_raw, window_size=baseline_window)
    residual = power_raw - baseline
    residual_center, sigma_robust = compute_robust_residual_sigma(residual)
    rms_value = float(np.sqrt(np.mean(residual**2)))

    detection_threshold = baseline + residual_center + (sigma_multiplier * sigma_robust)
    weak_multiplier = max(1.0, sigma_multiplier * 0.5)
    weak_threshold = baseline + residual_center + (weak_multiplier * sigma_robust)

    strong_indices = np.where(power_raw >= detection_threshold)[0].astype(int)
    weak_indices = np.where((power_raw >= weak_threshold) & (power_raw < detection_threshold))[0].astype(int)
    weak_indices = apply_weak_temporal_persistence(
        freq_mhz=freqs / 1e6,
        weak_indices=weak_indices,
        temporal_history_freqs=temporal_history_freqs,
        tolerance_mhz=max(0.75, freq_resolution_mhz * 1.5),
        min_hits=min_weak_persistence_hits,
    )

    rfi_indices = np.union1d(strong_indices, weak_indices)

    rfi_names = []
    rfi_status = []
    for freq_hz in freqs[rfi_indices]:
        matches = classify_rfi_frequency(float(freq_hz) / 1e6, tolerance_mhz=max(0.75, freq_resolution_mhz * 1.5))
        rfi_names.append(format_rfi_names(matches))
        rfi_status.append("Known RFI" if matches else "Unknown RFI")

    known_count = int(sum(status == "Known RFI" for status in rfi_status))
    unknown_count = int(len(rfi_status) - known_count)
    total_bandwidth_points = int(len(power_raw))
    known_percentage = (known_count / total_bandwidth_points * 100.0) if total_bandwidth_points > 0 else 0.0
    unknown_percentage = (unknown_count / total_bandwidth_points * 100.0) if total_bandwidth_points > 0 else 0.0

    return {
        "timestamp": timestamp,
        "station_info": station_info,
        "freqs": freqs,
        "power_raw": power_raw,
        "baseline": baseline,
        "detection_threshold": detection_threshold,
        "weak_threshold": weak_threshold,
        "rfi_indices": rfi_indices,
        "strong_indices": strong_indices,
        "weak_indices": weak_indices,
        "rms_value": rms_value,
        "sigma_robust": sigma_robust,
        "residual_center": residual_center,
        "detection_sigma_value": sigma_robust,
        "band_limits_mhz": band_limits_mhz,
        "rfi_names": rfi_names,
        "rfi_status": rfi_status,
        "known_count": known_count,
        "unknown_count": unknown_count,
        "known_percentage": known_percentage,
        "unknown_percentage": unknown_percentage,
        "freq_resolution_mhz": freq_resolution_mhz,
        "total_bandwidth_points": total_bandwidth_points,
        "detected_freqs_mhz": [round(float((freqs[idx]) / 1e6), 4) for idx in rfi_indices],
    }


def build_rfi_point_records(analysis: dict) -> list[dict]:
    freqs = analysis["freqs"]
    power_raw = analysis["power_raw"]
    rfi_indices = analysis["rfi_indices"]
    freq_resolution_mhz = float(analysis.get("freq_resolution_mhz", 1.0))
    tolerance_mhz = max(0.75, freq_resolution_mhz * 1.5)

    records = []
    for idx, rfi_index in enumerate(rfi_indices):
        freq_mhz = float(freqs[rfi_index] / 1e6)
        matches = classify_rfi_frequency(freq_mhz, tolerance_mhz=tolerance_mhz)
        records.append(
            {
                "Frequency (MHz)": round(freq_mhz, 4),
                "Power (dB)": round(float(power_raw[rfi_index]), 4),
                "RFI Name(s)": format_rfi_names(matches),
                "RFI Class": "Known RFI" if matches else "Unknown RFI",
                "Matched Names": matches,
                "Index": int(rfi_index),
            }
        )

    return records


def analyze_file_rfi_summary(
    channel_df: pd.DataFrame,
    sigma_multiplier: float,
    band_limits_mhz: tuple[float, float],
    min_weak_persistence_hits: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    per_row_records = []
    all_point_records = []
    temporal_history_freqs: list[np.ndarray] = []
    total_bandwidth_points = 0

    for _, row in channel_df.iterrows():
        try:
            analysis = compute_rfi_analysis(
                row,
                sigma_multiplier,
                band_limits_mhz,
                temporal_history_freqs=temporal_history_freqs,
                min_weak_persistence_hits=min_weak_persistence_hits,
            )
        except ValueError:
            continue

        detected_freqs = np.asarray(analysis.get("detected_freqs_mhz", []), dtype=float)
        if len(detected_freqs) > 0:
            temporal_history_freqs.append(detected_freqs)
            temporal_history_freqs = temporal_history_freqs[-3:]

        row_timestamp = str(row.iloc[1])
        row_station = str(row.iloc[2])
        rfi_points = build_rfi_point_records(analysis)
        row_bandwidth_points = int(analysis.get("total_bandwidth_points", len(analysis["power_raw"])))
        total_bandwidth_points += row_bandwidth_points

        has_any_known = False
        has_any_unknown = False
        matched_names_in_row = set()

        for point in rfi_points:
            point["Timestamp"] = row_timestamp
            point["Station"] = row_station
            point["Source Timestamp"] = analysis["timestamp"]
            all_point_records.append(point)

            if point["RFI Class"] == "Known RFI":
                has_any_known = True
                matched_names_in_row.update(point["Matched Names"])
            else:
                has_any_unknown = True

        per_row_records.append(
            {
                "Timestamp": row_timestamp,
                "Station": row_station,
                "Bandwidth Points": row_bandwidth_points,
                "Detected RFI Points": len(rfi_points),
                "RFI Density %": round((len(rfi_points) / row_bandwidth_points * 100.0), 2) if row_bandwidth_points > 0 else 0.0,
                "Known Points": int(sum(1 for item in rfi_points if item["RFI Class"] == "Known RFI")),
                "Unknown Points": int(sum(1 for item in rfi_points if item["RFI Class"] == "Unknown RFI")),
                "Corrupted": "Yes" if rfi_points else "No",
                "Known RFI Present": "Yes" if has_any_known else "No",
                "Unknown RFI Present": "Yes" if has_any_unknown else "No",
                "Matched RFI Name(s)": ", ".join(sorted(matched_names_in_row)) if matched_names_in_row else "Unknown RFI",
            }
        )

    rows_df = pd.DataFrame(per_row_records)
    points_df = pd.DataFrame(all_point_records)

    total_rows = int(len(channel_df))
    corrupted_rows = int((rows_df["Detected RFI Points"] > 0).sum()) if not rows_df.empty else 0
    known_rows = int((rows_df["Known Points"] > 0).sum()) if not rows_df.empty else 0
    unknown_rows = int((rows_df["Unknown Points"] > 0).sum()) if not rows_df.empty else 0

    total_detected_points = int(len(points_df))
    known_points = int((points_df["RFI Class"] == "Known RFI").sum()) if not points_df.empty else 0
    unknown_points = int((points_df["RFI Class"] == "Unknown RFI").sum()) if not points_df.empty else 0

    summary = {
        "total_rows": total_rows,
        "corrupted_rows": corrupted_rows,
        "corrupted_rows_percentage": (corrupted_rows / total_rows * 100.0) if total_rows > 0 else 0.0,
        "total_bandwidth_points": int(total_bandwidth_points),
        "corrupted_percentage": (total_detected_points / total_bandwidth_points * 100.0) if total_bandwidth_points > 0 else 0.0,
        "known_rows": known_rows,
        "unknown_rows": unknown_rows,
        "known_row_percentage": (known_rows / total_rows * 100.0) if total_rows > 0 else 0.0,
        "unknown_row_percentage": (unknown_rows / total_rows * 100.0) if total_rows > 0 else 0.0,
        "total_detected_points": total_detected_points,
        "known_points": known_points,
        "unknown_points": unknown_points,
        "known_point_percentage": (known_points / total_bandwidth_points * 100.0) if total_bandwidth_points > 0 else 0.0,
        "unknown_point_percentage": (unknown_points / total_bandwidth_points * 100.0) if total_bandwidth_points > 0 else 0.0,
    }

    if not points_df.empty:
        known_points_df = points_df[points_df["RFI Class"] == "Known RFI"].copy()
        rfi_summary = (
            known_points_df.groupby("RFI Name(s)", as_index=False)
            .agg(
                Total_Points=("RFI Name(s)", "size"),
                Rows_Present=("Timestamp", pd.Series.nunique),
            )
            .sort_values(["Total_Points", "Rows_Present"], ascending=[False, False])
            .reset_index(drop=True)
        )
        rfi_summary["Point_Percentage"] = (rfi_summary["Total_Points"] / total_detected_points * 100.0).round(2)
        rfi_summary["Bandwidth_Impact_Percentage"] = (rfi_summary["Total_Points"] / total_bandwidth_points * 100.0).round(2) if total_bandwidth_points > 0 else 0.0
        rfi_summary["Time_Presence_Percentage"] = (rfi_summary["Rows_Present"] / total_rows * 100.0).round(2)
    else:
        rfi_summary = pd.DataFrame(columns=["RFI Name(s)", "Total_Points", "Rows_Present", "Point_Percentage", "Bandwidth_Impact_Percentage", "Time_Presence_Percentage"])

    return rows_df, points_df, {"summary": summary, "rfi_summary": rfi_summary}


def build_plot(analysis: dict):
    freqs = analysis["freqs"]
    power_raw = analysis["power_raw"]
    baseline = analysis["baseline"]
    threshold = analysis["detection_threshold"]
    weak_threshold = analysis["weak_threshold"]
    rfi_indices = analysis["rfi_indices"]
    rfi_status = analysis["rfi_status"]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(freqs / 1e6, power_raw, color="#0B6E4F", alpha=0.95, label="Observed Signal")
    ax.plot(freqs / 1e6, baseline, color="#1F3A93", lw=1.8, label="Baseline")
    ax.plot(
        freqs / 1e6,
        weak_threshold,
        color="#FFA500",
        ls="--",
        lw=1.1,
        label="Weak Spike Threshold",
    )
    ax.plot(
        freqs / 1e6,
        threshold,
        color="#7D3C98",
        ls=":",
        lw=1.1,
        label="Strong Spike Threshold",
    )

    if len(rfi_indices) > 0:
        rfi_freqs_mhz = freqs[rfi_indices] / 1e6
        rfi_powers = power_raw[rfi_indices]
        known_mask = np.array([status == "Known RFI" for status in rfi_status], dtype=bool)
        unknown_mask = ~known_mask

        if known_mask.any():
            ax.scatter(
                rfi_freqs_mhz[known_mask],
                rfi_powers[known_mask],
                color="#D62728",
                s=18,
                marker="x",
                label=f"Known RFI ({int(known_mask.sum())} pts)",
            )
        if unknown_mask.any():
            ax.scatter(
                rfi_freqs_mhz[unknown_mask],
                rfi_powers[unknown_mask],
                color="#FF8C00",
                s=18,
                marker="x",
                label=f"Unknown RFI ({int(unknown_mask.sum())} pts)",
            )

    ax.set_title(
        f"RFI Analysis: {analysis['station_info']} | {analysis['timestamp']} | "
        f"{analysis['band_limits_mhz'][0]:.1f}-{analysis['band_limits_mhz'][1]:.1f} MHz"
    )
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Power Spectral Density (dB)")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="upper right")
    ax.set_ylim(np.min(power_raw) - 5, np.max(power_raw) + 10)
    fig.tight_layout()
    return fig


st.sidebar.header("Choose Data Source")
uploaded_file = st.sidebar.file_uploader("Upload .txt file", type=["txt"])

if uploaded_file is None:
    st.info("Upload a .txt file to start the RFI analysis.")
    st.stop()


df = pd.read_csv(uploaded_file, sep="\t", header=None)
source_name = uploaded_file.name

if df.empty:
    st.error("The selected file is empty.")
    st.stop()


st.sidebar.header("File Summary")
st.sidebar.write(f"Source: {source_name}")
st.sidebar.write(f"Rows: {len(df)}")
st.sidebar.write(f"Frequency Range: {float(df.iloc[0, 3]) / 1e6:.2f} - {float(df.iloc[0, 4]) / 1e6:.2f} MHz")

available_bands = get_available_bands(float(df.iloc[0, 3]), float(df.iloc[0, 4]))
if not available_bands:
    st.error("This file does not overlap with Band-2, Band-3, Band-4, or Band-5.")
    st.stop()

selected_band = st.sidebar.selectbox("Select band", list(available_bands.keys()))
band_limits_mhz = available_bands[selected_band]
st.sidebar.write(f"Band Range Used: {band_limits_mhz[0]:.2f} - {band_limits_mhz[1]:.2f} MHz")

channels = sorted(df.iloc[:, 2].dropna().astype(str).unique())
selected_channel = st.selectbox("Select antenna/channel", channels)

channel_df = df[df.iloc[:, 2].astype(str) == selected_channel].sort_values(by=1).reset_index(drop=True)
timestamps = channel_df.iloc[:, 1].astype(str).tolist()

control_col1, control_col2, control_col3 = st.columns(3)
with control_col1:
    selected_timestamp = st.selectbox("Select timestamp", timestamps)
with control_col2:
    sigma_multiplier = st.slider("Detection sigma", min_value=2.0, max_value=6.0, value=3.0, step=0.5)
with control_col3:
    min_weak_persistence_hits = st.slider("Weak persistence hits", min_value=0, max_value=3, value=1, step=1)

selected_row = channel_df[channel_df.iloc[:, 1].astype(str) == selected_timestamp].iloc[0]

try:
    analysis = compute_rfi_analysis(
        selected_row,
        sigma_multiplier,
        band_limits_mhz,
        temporal_history_freqs=None,
        min_weak_persistence_hits=min_weak_persistence_hits,
    )
except ValueError as exc:
    st.error(str(exc))
    st.stop()

file_rows_df, file_points_df, file_summary_data = analyze_file_rfi_summary(
    channel_df,
    sigma_multiplier,
    band_limits_mhz,
    min_weak_persistence_hits=min_weak_persistence_hits,
)
file_summary = file_summary_data["summary"]
file_rfi_summary = file_summary_data["rfi_summary"]

st.pyplot(build_plot(analysis))

st.subheader("Statistics")
stats_row1_col1, stats_row1_col2, stats_row1_col3, stats_row1_col4 = st.columns(4)
stats_row1_col1.metric("RMS Residual", f"{analysis['rms_value']:.4f} dB")
stats_row1_col2.metric("Robust Sigma", f"{analysis['sigma_robust']:.4f} dB")
stats_row1_col3.metric("Residual Center", f"{analysis['residual_center']:.4f} dB")
stats_row1_col4.metric(
    "Detection Sigma Used",
    f"{analysis['detection_sigma_value']:.4f} dB",
    help="Robust sigma from baseline residuals",
)

stats_row2_col1, stats_row2_col2, stats_row2_col3, stats_row2_col4 = st.columns(4)
stats_row2_col1.metric("Bandwidth Points", int(analysis["total_bandwidth_points"]))
stats_row2_col2.metric("Detected RFI Points", int(len(analysis["rfi_indices"])))
stats_row2_col3.metric("Known % (Bandwidth)", f"{analysis['known_percentage']:.2f}%")
stats_row2_col4.metric("Unknown % (Bandwidth)", f"{analysis['unknown_percentage']:.2f}%")

st.subheader("Whole File Summary")
summary_col1, summary_col2, summary_col3, summary_col4, summary_col5 = st.columns(5)
summary_col1.metric("File Rows", file_summary["total_rows"])
summary_col2.metric("Bandwidth Points", file_summary.get("total_bandwidth_points", 0))
summary_col3.metric("Detected RFI Points", file_summary.get("total_detected_points", 0))
summary_col4.metric("Known % (Bandwidth)", f"{file_summary['known_point_percentage']:.2f}%")
summary_col5.metric("Unknown % (Bandwidth)", f"{file_summary['unknown_point_percentage']:.2f}%")

time_col1, time_col2, time_col3, time_col4 = st.columns(4)
time_col1.metric("Rows With RFI", f"{file_summary['corrupted_rows_percentage']:.2f}%")
time_col2.metric("Rows With Known RFI", f"{file_summary['known_row_percentage']:.2f}%")
time_col3.metric("Rows With Unknown RFI", f"{file_summary['unknown_row_percentage']:.2f}%")
time_col4.metric("Corrupted % (Points)", f"{file_summary['corrupted_percentage']:.2f}%")

st.caption(
    f"Analysis limited to {selected_band} "
    f"({band_limits_mhz[0]:.2f}-{band_limits_mhz[1]:.2f} MHz). "
    f"Total bandwidth points: {file_summary.get('total_bandwidth_points', 0)} | "
    f"Detected RFI points: {file_summary.get('total_detected_points', 0)} | "
    f"Strong threshold: baseline + residual center + {sigma_multiplier:.1f} x robust sigma "
    f"({analysis['detection_sigma_value']:.4f} dB). "
    f"Weak points are filtered by persistence hits >= {min_weak_persistence_hits}."
)   


st.subheader("Detected RFI Points")
rfi_table = pd.DataFrame(
    {
        "Frequency (MHz)": (analysis["freqs"][analysis["rfi_indices"]] / 1e6).round(4),
        "Power (dB)": analysis["power_raw"][analysis["rfi_indices"]].round(4),
    }
)

if rfi_table.empty:
    st.write("No RFI points crossed the selected threshold.")
else:
    rfi_table["RFI Name(s)"] = analysis["rfi_names"]
    rfi_table["RFI Class"] = analysis["rfi_status"]
    rfi_table["Band"] = selected_band
    st.dataframe(rfi_table, use_container_width=True)

st.subheader("Unknown Frequencies (Selected Row)")
selected_unknown_df = rfi_table[rfi_table["RFI Class"] == "Unknown RFI"].copy() if not rfi_table.empty else pd.DataFrame()
if selected_unknown_df.empty:
    st.write("No unknown frequencies detected in the selected row.")
else:
    selected_unknown_df = (
        selected_unknown_df[["Frequency (MHz)", "Power (dB)"]]
        .sort_values("Frequency (MHz)")
        .reset_index(drop=True)
    )
    st.dataframe(selected_unknown_df, use_container_width=True)

st.subheader("Whole File RFI Breakdown")
if file_rfi_summary.empty:
    st.write("No known RFI names were matched in the selected channel and band.")
else:
    file_rfi_summary_display = file_rfi_summary[[
        "RFI Name(s)",
        "Total_Points",
        "Rows_Present",
        "Point_Percentage",
        "Bandwidth_Impact_Percentage",
        "Time_Presence_Percentage",
    ]].rename(
        columns={
            "Total_Points": "RFI Points",
            "Rows_Present": "Rows With RFI",
            "Point_Percentage": "Point % (Detected Only)",
            "Bandwidth_Impact_Percentage": "Bandwidth Impact %",
            "Time_Presence_Percentage": "Time Presence %",
        }
    )
    st.dataframe(file_rfi_summary_display, use_container_width=True)

st.subheader("Unknown Frequencies (Whole File)")
if file_points_df.empty:
    st.write("No RFI points were detected in the selected channel and band.")
else:
    file_unknown_df = file_points_df[file_points_df["RFI Class"] == "Unknown RFI"].copy()
    if file_unknown_df.empty:
        st.write("No unknown frequencies detected in the selected channel and band.")
    else:
        unknown_summary_df = (
            file_unknown_df.groupby("Frequency (MHz)", as_index=False)
            .agg(
                Unknown_Point_Count=("Frequency (MHz)", "size"),
                Rows_With_Unknown=("Timestamp", pd.Series.nunique),
            )
            .sort_values(["Unknown_Point_Count", "Rows_With_Unknown"], ascending=[False, False])
            .reset_index(drop=True)
        )
        st.dataframe(unknown_summary_df, use_container_width=True)

st.subheader("RFI Presence by Row")
if file_rows_df.empty:
    st.write("No RFI rows were detected in the selected channel and band.")
else:
    file_rows_display = file_rows_df.rename(
        columns={
            "Detected RFI Points": "Detected RFI Points",
            "Known Points": "Known Points",
            "Unknown Points": "Unknown Points",
            "Corrupted": "Corrupted Row",
            "Known RFI Present": "Known RFI Present",
            "Unknown RFI Present": "Unknown RFI Present",
            "Matched RFI Name(s)": "Matched RFI Name(s)",
            "Bandwidth Points": "Bandwidth Points",
            "RFI Density %": "RFI Density %",
            "Time Presence %": "Time Presence %",
        }
    )
    st.dataframe(file_rows_display, use_container_width=True)


st.subheader("Selected Row Preview")
preview = pd.DataFrame(
    {
        "date": [selected_row.iloc[0]],
        "timestamp": [analysis["timestamp"]],
        "channel": [analysis["station_info"]],
        "band": [selected_band],
        "band_start_mhz": [band_limits_mhz[0]],
        "band_stop_mhz": [band_limits_mhz[1]],
        "f_start_hz": [float(selected_row.iloc[3])],
        "f_stop_hz": [float(selected_row.iloc[4])],
        "samples": [len(analysis["power_raw"])],
    }
)
st.dataframe(preview, use_container_width=True)
