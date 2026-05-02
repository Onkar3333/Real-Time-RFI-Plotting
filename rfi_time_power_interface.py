import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Time vs Power Dashboard", layout="wide")
st.title("Time vs Power at Selected Frequency")


HEADER_COLUMNS = 11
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


def parse_spectrum_row(row: pd.Series) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    try:
        f_start = float(row.iloc[3])
        f_stop = float(row.iloc[4])
    except (TypeError, ValueError):
        return None, None

    power_values = pd.to_numeric(row.iloc[HEADER_COLUMNS:], errors="coerce").dropna().to_numpy(dtype=float)
    if len(power_values) < 2:
        return None, None

    freqs = np.linspace(f_start, f_stop, len(power_values))
    return freqs, power_values


def build_time_power_series(channel_df: pd.DataFrame, selected_freq_hz: float) -> pd.DataFrame:
    records = []

    for _, row in channel_df.iterrows():
        freqs, power_values = parse_spectrum_row(row)
        if freqs is None or power_values is None:
            continue

        if selected_freq_hz < freqs[0] or selected_freq_hz > freqs[-1]:
            continue

        interpolated_power = float(np.interp(selected_freq_hz, freqs, power_values))
        nearest_index = int(np.abs(freqs - selected_freq_hz).argmin())
        nearest_freq_hz = float(freqs[nearest_index])

        timestamp_text = f"{str(row.iloc[0]).strip()} {str(row.iloc[1]).strip()}"
        timestamp = pd.to_datetime(timestamp_text, dayfirst=True, errors="coerce")

        records.append(
            {
                "timestamp": timestamp,
                "timestamp_label": timestamp_text,
                "power_db": interpolated_power,
                "nearest_freq_mhz": nearest_freq_hz / 1e6,
            }
        )

    result = pd.DataFrame(records)
    if result.empty:
        return result

    result = result.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return result


def gaussian_curve(x: np.ndarray, amplitude: float, center: float, sigma: float, offset: float) -> np.ndarray:
    return offset + amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def estimate_baseline_and_sigma(y: np.ndarray) -> tuple[float, float]:
    baseline = float(np.median(y))
    mad_value = float(np.median(np.abs(y - baseline)))
    robust_sigma = float(1.4826 * mad_value) if mad_value > 0 else float(np.std(y))
    if robust_sigma <= 0:
        robust_sigma = 1e-12
    return baseline, robust_sigma


def compute_robust_residual_stats(
    residual: np.ndarray,
    max_iterations: int = 4,
    use_noise_floor_only: bool = False,
) -> tuple[float, float]:
    if len(residual) == 0:
        return 0.0, 1e-12

    mask = np.ones(len(residual), dtype=bool)
    center = 0.0
    robust_sigma = 1e-12

    for _ in range(max_iterations):
        clean_values = residual[mask]
        if len(clean_values) < 3:
            break

        center = float(np.median(clean_values))

        sigma_source = clean_values
        if use_noise_floor_only:
            negative_side = clean_values[clean_values <= center]
            if len(negative_side) >= 3:
                sigma_source = negative_side

        mad_value = float(np.median(np.abs(sigma_source - center)))
        robust_sigma = float(1.4826 * mad_value) if mad_value > 0 else float(np.std(sigma_source))
        if robust_sigma <= 0:
            robust_sigma = 1e-12

        upper_limit = center + 4.0 * robust_sigma
        lower_limit = center - 6.0 * robust_sigma
        new_mask = (residual <= upper_limit) & (residual >= lower_limit)
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask

    return center, robust_sigma


def rolling_median_baseline(y: np.ndarray, window_size: int) -> np.ndarray:
    baseline = pd.Series(y).rolling(window=window_size, center=True, min_periods=max(3, window_size // 3)).median().to_numpy(dtype=float)
    if np.isnan(baseline).any():
        valid_idx = np.where(~np.isnan(baseline))[0]
        if len(valid_idx) == 0:
            baseline = np.full_like(y, float(np.median(y)), dtype=float)
        elif len(valid_idx) == 1:
            baseline = np.full_like(y, float(baseline[valid_idx[0]]), dtype=float)
        else:
            baseline = np.interp(np.arange(len(y), dtype=float), valid_idx.astype(float), baseline[valid_idx])
    return baseline


def infer_baseline_window(y: np.ndarray) -> int:
    if len(y) < 9:
        return 3

    window_size = int(round(len(y) * 0.08))
    window_size = max(9, window_size)
    window_size = min(window_size, len(y) if len(y) % 2 == 1 else len(y) - 1)
    if window_size % 2 == 0:
        window_size += 1
    return max(window_size, 3)


def fit_baseline_from_power_points(
    x: np.ndarray,
    y: np.ndarray,
    poly_degree: int = 2,
    clip_sigma: float = 2.5,
    max_iterations: int = 6,
) -> np.ndarray:
    if len(y) < 4:
        return np.full_like(y, float(np.median(y)), dtype=float)

    x_fit = np.arange(len(y), dtype=float)
    degree = int(min(poly_degree, max(1, len(y) - 2)))
    fit_mask = np.ones(len(y), dtype=bool)
    baseline = np.full_like(y, float(np.median(y)), dtype=float)

    for _ in range(max_iterations):
        if np.count_nonzero(fit_mask) <= degree + 1:
            break

        coeffs = np.polyfit(x_fit[fit_mask], y[fit_mask], degree)
        baseline = np.poly1d(coeffs)(x_fit)
        residual = y - baseline
        center, robust_sigma = compute_robust_residual_stats(residual)

        upper_limit = center + clip_sigma * robust_sigma
        lower_limit = center - (clip_sigma + 1.0) * robust_sigma
        new_mask = (residual <= upper_limit) & (residual >= lower_limit)

        if np.array_equal(new_mask, fit_mask):
            break
        fit_mask = new_mask

    if not np.all(np.isfinite(baseline)):
        fallback_window = infer_baseline_window(y)
        baseline = rolling_median_baseline(y, window_size=fallback_window)

    return baseline.astype(float)


def estimate_local_gaussian_fit(x: np.ndarray, y: np.ndarray, sigma_multiplier: float) -> dict | None:
    if len(x) < 3 or len(y) < 3:
        return None

    baseline, robust_sigma = estimate_baseline_and_sigma(y)
    peak_index = int(np.argmax(y))
    if y[peak_index] < baseline + sigma_multiplier * robust_sigma:
        return None

    local_threshold = baseline + robust_sigma
    left_index = peak_index
    while left_index > 0 and y[left_index - 1] >= local_threshold:
        left_index -= 1

    right_index = peak_index
    while right_index < len(y) - 1 and y[right_index + 1] >= local_threshold:
        right_index += 1

    if right_index - left_index < 2:
        left_index = max(0, peak_index - 2)
        right_index = min(len(y) - 1, peak_index + 2)

    local_x = x[left_index : right_index + 1]
    local_y = y[left_index : right_index + 1]
    weights = np.clip(local_y - baseline, 0.0, None)
    if float(weights.sum()) <= 0:
        return None

    center = float(np.sum(local_x * weights) / np.sum(weights))
    variance = float(np.sum(weights * (local_x - center) ** 2) / np.sum(weights))
    sigma = float(np.sqrt(max(variance, 1e-12)))
    amplitude = float(np.max(local_y) - baseline)

    fit_y = np.full_like(y, np.nan, dtype=float)
    fit_y[left_index : right_index + 1] = gaussian_curve(local_x, amplitude, center, sigma, baseline)

    residual = y - fit_y
    valid_mask = ~np.isnan(fit_y)
    ss_res = float(np.sum((y[valid_mask] - fit_y[valid_mask]) ** 2))
    ss_tot = float(np.sum((y[valid_mask] - np.mean(y[valid_mask])) ** 2))
    r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "amplitude": amplitude,
        "center": center,
        "sigma": sigma,
        "offset": baseline,
        "fwhm": float(2.35482 * sigma),
        "fit_y": fit_y,
        "r_squared": r_squared,
        "peak_index": peak_index,
        "left_index": left_index,
        "right_index": right_index,
        "robust_sigma": robust_sigma,
    }


def apply_weak_temporal_persistence(
    y: np.ndarray,
    weak_indices: np.ndarray,
    weak_threshold: np.ndarray,
    min_hits: int = 2,
    half_window: int = 2,
) -> np.ndarray:
    if len(weak_indices) == 0:
        return np.array([], dtype=int)

    if min_hits <= 1:
        return np.asarray(weak_indices, dtype=int)

    accepted: list[int] = []
    for idx in np.asarray(weak_indices, dtype=int):
        left = max(0, int(idx) - half_window)
        right = min(len(y), int(idx) + half_window + 1)
        local_hits = int(np.sum(y[left:right] >= weak_threshold[left:right]))
        if local_hits >= min_hits:
            accepted.append(int(idx))

    return np.array(accepted, dtype=int)


def detect_sigma_spikes(
    y: np.ndarray,
    sigma_multiplier: float,
    x: np.ndarray | None = None,
    min_weak_persistence_hits: int = 2,
) -> dict:
    if len(y) == 0:
        return {
            "robust_sigma": 1e-12,
            "threshold": np.array([], dtype=float),
            "weak_threshold": np.array([], dtype=float),
            "spike_indices": np.array([], dtype=int),
            "strong_indices": np.array([], dtype=int),
            "weak_indices": np.array([], dtype=int),
            "sigma_multiplier": sigma_multiplier,
            "threshold_value": np.nan,
            "baseline_curve": np.array([], dtype=float),
            "min_weak_persistence_hits": int(min_weak_persistence_hits),
        }

    if x is None or len(x) != len(y):
        x = np.arange(len(y), dtype=float)

    baseline_window = infer_baseline_window(y)
    baseline_curve = rolling_median_baseline(y, window_size=baseline_window)
    residual = y - baseline_curve

    residual_center, robust_sigma = compute_robust_residual_stats(residual, use_noise_floor_only=True)
    threshold = baseline_curve + residual_center + sigma_multiplier * robust_sigma
    strong_indices = np.where(y >= threshold)[0].astype(int)

    weak_multiplier = max(1.0, sigma_multiplier * 0.5)
    weak_threshold = baseline_curve + residual_center + weak_multiplier * robust_sigma
    weak_peak_indices: list[int] = []
    for idx in range(1, len(y) - 1):
        is_local_max = y[idx] >= y[idx - 1] and y[idx] >= y[idx + 1]
        if is_local_max and y[idx] >= weak_threshold[idx] and y[idx] < threshold[idx]:
            weak_peak_indices.append(idx)

    weak_indices = np.array(weak_peak_indices, dtype=int)
    weak_indices = apply_weak_temporal_persistence(
        y=y,
        weak_indices=weak_indices,
        weak_threshold=weak_threshold,
        min_hits=int(min_weak_persistence_hits),
        half_window=2,
    )

    combined_indices = np.unique(np.concatenate([strong_indices, weak_indices])).astype(int)
    threshold_value = float(np.median(threshold)) if len(threshold) > 0 else np.nan

    return {
        "robust_sigma": robust_sigma,
        "threshold": threshold,
        "weak_threshold": weak_threshold,
        "spike_indices": combined_indices,
        "strong_indices": strong_indices,
        "weak_indices": weak_indices,
        "sigma_multiplier": sigma_multiplier,
        "threshold_value": threshold_value,
        "baseline_curve": baseline_curve,
        "min_weak_persistence_hits": int(min_weak_persistence_hits),
    }


def insert_time_gaps(series_df: pd.DataFrame, gap_factor: float = 3.0) -> pd.DataFrame:
    if len(series_df) < 2:
        return series_df.copy()

    plot_df = series_df.copy()
    time_diffs = plot_df["timestamp"].diff().dt.total_seconds()
    median_gap_seconds = float(time_diffs.dropna().median()) if not time_diffs.dropna().empty else 0.0
    if median_gap_seconds <= 0:
        return plot_df

    expanded_rows = []
    for index, row in plot_df.iterrows():
        if index > 0:
            gap_seconds = float((row["timestamp"] - plot_df.loc[index - 1, "timestamp"]).total_seconds())
            if gap_seconds > gap_factor * median_gap_seconds:
                expanded_rows.append(
                    {
                        "timestamp": plot_df.loc[index - 1, "timestamp"] + pd.to_timedelta(median_gap_seconds, unit="s"),
                        "power_db": np.nan,
                    }
                )
        expanded_rows.append(
            {
                "timestamp": row["timestamp"],
                "power_db": row["power_db"],
            }
        )

    return pd.DataFrame(expanded_rows)


def extract_channel_metadata(channel_df: pd.DataFrame, freqs: np.ndarray) -> dict:
    timestamps = pd.to_datetime(
        channel_df.iloc[:, 0].astype(str).str.strip() + " " + channel_df.iloc[:, 1].astype(str).str.strip(),
        dayfirst=True,
        errors="coerce",
    ).dropna()

    time_diffs = timestamps.sort_values().diff().dropna()
    median_gap_seconds = float(time_diffs.dt.total_seconds().median()) if not time_diffs.empty else 0.0

    return {
        "rows": int(len(channel_df)),
        "start_time": timestamps.min(),
        "end_time": timestamps.max(),
        "min_freq_mhz": float(freqs[0] / 1e6),
        "max_freq_mhz": float(freqs[-1] / 1e6),
        "samples_per_row": int(len(freqs)),
        "freq_resolution_mhz": float((freqs[1] - freqs[0]) / 1e6) if len(freqs) > 1 else 0.0,
        "median_gap_seconds": median_gap_seconds,
    }


def get_available_bands(freqs: np.ndarray) -> dict[str, tuple[float, float]]:
    file_min_mhz = float(freqs[0] / 1e6)
    file_max_mhz = float(freqs[-1] / 1e6)
    available = {}

    for band_name, (band_min, band_max) in BAND_RANGES_MHZ.items():
        if file_min_mhz <= band_min and file_max_mhz >= band_max:
            available[band_name] = (band_min, band_max)

    return available


def get_fully_covered_bands(freqs: np.ndarray) -> dict[str, tuple[float, float]]:
    file_min_mhz = float(freqs[0] / 1e6)
    file_max_mhz = float(freqs[-1] / 1e6)
    covered = {}

    for band_name, (band_min, band_max) in BAND_RANGES_MHZ.items():
        if file_min_mhz <= band_min and file_max_mhz >= band_max:
            covered[band_name] = (band_min, band_max)

    return covered


def get_dominant_band(available_bands: dict[str, tuple[float, float]]) -> str | None:
    if not available_bands:
        return None

    return max(
        available_bands,
        key=lambda band_name: (available_bands[band_name][1] - available_bands[band_name][0]),
    )


def classify_rfi_frequency(freq_mhz: float, tolerance_mhz: float = 0.75) -> list[str]:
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


def split_antenna_channel(channel_name: str) -> tuple[str, str]:
    channel_text = str(channel_name).strip()
    parts = channel_text.split()
    if len(parts) < 2:
        return channel_text, ""
    return parts[0], " ".join(parts[1:])


def summarize_rfi_for_row(row: pd.Series, sigma_multiplier: float = 3.0) -> tuple[int, int]:
    _, power_values = parse_spectrum_row(row)
    if power_values is None:
        return 0, 0

    freq_index = np.arange(len(power_values), dtype=float)
    detection = detect_sigma_spikes(power_values, sigma_multiplier=sigma_multiplier, x=freq_index)
    spike_count = int(len(detection["spike_indices"]))
    return spike_count, int(len(power_values))


def compute_channel_rfi_summary(df: pd.DataFrame, sigma_multiplier: float = 3.0) -> pd.DataFrame:
    channel_labels = df.iloc[:, 2].astype(str).str.strip()
    records = []
    total_rows_in_file = int(len(df))

    for channel_name, channel_df in df.groupby(channel_labels, sort=False):
        total_spikes = 0
        total_bins = 0
        valid_rows = 0
        rows_with_rfi = 0

        for _, row in channel_df.iterrows():
            row_spikes, row_bins = summarize_rfi_for_row(row, sigma_multiplier=sigma_multiplier)
            if row_bins <= 0:
                continue

            total_spikes += row_spikes
            total_bins += row_bins
            valid_rows += 1
            if row_spikes > 0:
                rows_with_rfi += 1

        if valid_rows == 0 or total_bins == 0:
            continue

        antenna, channel = split_antenna_channel(channel_name)
        spike_ratio = float(total_spikes / total_bins)
        records.append(
            {
                "channel_name": channel_name,
                "antenna": antenna,
                "channel": channel,
                "valid_rows": valid_rows,
                "rows_with_rfi": rows_with_rfi,
                "total_spikes": int(total_spikes),
                "total_bins": int(total_bins),
                "spike_ratio": spike_ratio,
                "spike_density_pct": float(total_spikes / total_bins * 100.0),
                "time_presence_pct": float(rows_with_rfi / total_rows_in_file * 100.0) if total_rows_in_file > 0 else 0.0,
            }
        )

    summary_df = pd.DataFrame(records)
    if summary_df.empty:
        return summary_df

    summary_df = summary_df.sort_values(
        ["total_spikes", "spike_density_pct", "time_presence_pct"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return summary_df


def build_time_plot(
    series_df: pd.DataFrame,
    plot_df: pd.DataFrame,
    selected_freq_mhz: float,
    channel_name: str,
    gaussian_fit: dict | None,
    spike_detection: dict | None,
):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(plot_df["timestamp"], plot_df["power_db"], color="#0B6E4F", lw=1.8, marker="o", ms=3, label="Observed")

    baseline_curve = None
    if spike_detection is not None:
        baseline_candidate = np.asarray(spike_detection.get("baseline_curve", []), dtype=float)
        if len(baseline_candidate) == len(series_df) and np.any(np.isfinite(baseline_candidate)):
            baseline_curve = baseline_candidate

    if baseline_curve is not None:
        ax.plot(
            series_df["timestamp"],
            baseline_curve,
            color="#1F3A93",
            lw=2.4,
            ls="-",
            alpha=0.95,
            zorder=6,
            label="Baseline",
        )
    if gaussian_fit is not None:
        ax.plot(
            series_df["timestamp"],
            gaussian_fit["fit_y"],
            color="#C0392B",
            lw=2.0,
            ls="--",
            label="Gaussian Fit",
        )
    if spike_detection is not None:
        weak_threshold = spike_detection.get("weak_threshold")
        if weak_threshold is not None and len(weak_threshold) == len(series_df):
            ax.plot(
                series_df["timestamp"],
                weak_threshold,
                color="#B9770E",
                lw=1.2,
                ls="--",
                alpha=0.85,
                label="Weak Spike Threshold",
            )
        ax.plot(
            series_df["timestamp"],
            spike_detection["threshold"],
            color="#7D3C98",
            lw=1.6,
            ls=":",
            label=f"{spike_detection['sigma_multiplier']:.1f} sigma Threshold",
        )
        spike_indices = np.array(spike_detection.get("spike_indices", []), dtype=int)
        if len(spike_indices) > 0:
            spike_classes = np.array(point_rfi_class, dtype=object)[spike_indices]
            known_mask = spike_classes == "Known RFI"
            unknown_mask = spike_classes == "Unknown RFI"
            if known_mask.any():
                ax.scatter(
                    series_df["timestamp"].iloc[spike_indices[known_mask]],
                    series_df["power_db"].iloc[spike_indices[known_mask]],
                    color="#D62728",
                    s=28,
                    zorder=5,
                    label=f"Known RFI ({int(known_mask.sum())})",
                )
            if unknown_mask.any():
                ax.scatter(
                    series_df["timestamp"].iloc[spike_indices[unknown_mask]],
                    series_df["power_db"].iloc[spike_indices[unknown_mask]],
                    color="#FF8C00",
                    s=28,
                    zorder=5,
                    label=f"Unknown RFI ({int(unknown_mask.sum())})",
                )
    ax.set_title(f"Power vs Time | {channel_name} | {selected_freq_mhz:.3f} MHz")
    ax.set_xlabel("Time (HH:MM:SS)")
    ax.set_ylabel("Power (dB)")
    ax.grid(True, linestyle=":", alpha=0.4)
    if gaussian_fit is not None or spike_detection is not None:
        ax.legend(loc="best")

    locator = mdates.AutoDateLocator(minticks=10, maxticks=18)
    formatter = mdates.DateFormatter("%H:%M:%S")
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")

    fig.tight_layout()
    return fig


st.sidebar.header("Choose Data Source")
uploaded_file = st.sidebar.file_uploader("Upload .txt file", type=["txt"])

if uploaded_file is None:
    st.info("Upload a .txt file to view power versus time for a selected frequency.")
    st.stop()


df = pd.read_csv(uploaded_file, sep="\t", header=None)

if df.empty:
    st.error("The selected file is empty.")
    st.stop()

if df.shape[1] <= HEADER_COLUMNS:
    st.error("The selected file does not contain power sample columns.")
    st.stop()


rfi_channel_summary = compute_channel_rfi_summary(df, sigma_multiplier=3.0)

channel_labels = df.iloc[:, 2].astype(str).str.strip()
channels = sorted(channel_labels.dropna().unique())
default_channel = channels[0] if channels else None
if not rfi_channel_summary.empty:
    default_channel = str(rfi_channel_summary.iloc[0]["channel_name"])

default_channel_index = channels.index(default_channel) if default_channel in channels else 0
selected_channel = st.sidebar.selectbox("Select antenna/channel", channels, index=default_channel_index)

channel_df = df[channel_labels == selected_channel].reset_index(drop=True)
if channel_df.empty:
    st.error("No rows were found for the selected antenna/channel.")
    st.stop()


first_valid_freqs = None
for _, row in channel_df.iterrows():
    row_freqs, _ = parse_spectrum_row(row)
    if row_freqs is not None:
        first_valid_freqs = row_freqs
        break

if first_valid_freqs is None:
    st.error("Could not extract frequency bins from the selected channel.")
    st.stop()


min_freq_mhz = float(first_valid_freqs[0] / 1e6)
max_freq_mhz = float(first_valid_freqs[-1] / 1e6)
freq_step_mhz = float((first_valid_freqs[1] - first_valid_freqs[0]) / 1e6)
channel_metadata = extract_channel_metadata(channel_df, first_valid_freqs)
available_bands = get_available_bands(first_valid_freqs)
fully_covered_bands = get_fully_covered_bands(first_valid_freqs)

if not available_bands:
    st.error("The selected channel does not overlap with Band-2, Band-3, Band-4, or Band-5.")
    st.stop()

if not fully_covered_bands:
    st.error("No full band is completely covered by this file range. Select a file that fully contains Band-2, Band-3, Band-4, or Band-5.")
    st.stop()

band_pool = fully_covered_bands
dominant_band = get_dominant_band(band_pool)
if dominant_band is None:
    st.error("No dominant band could be selected for this file range.")
    st.stop()

selected_band = st.sidebar.selectbox("Select band", [dominant_band], index=0)
band_min_mhz, band_max_mhz = band_pool[selected_band]

selected_freq_mhz = st.sidebar.slider(
    "Select frequency (MHz)",
    min_value=band_min_mhz,
    max_value=band_max_mhz,
    value=band_min_mhz,
    step=max(freq_step_mhz, 0.001),
)
sigma_multiplier = st.sidebar.slider(
    "Spike detection sigma",
    min_value=2.0,
    max_value=6.0,
    value=3.0,
    step=0.5,
)
min_weak_persistence_hits = st.sidebar.slider(
    "Weak persistence hits",
    min_value=1,
    max_value=4,
    value=2,
    step=1,
)

selected_freq_hz = selected_freq_mhz * 1e6
series_df = build_time_power_series(channel_df, selected_freq_hz)

if series_df.empty:
    st.error("No valid time-series points were available for the selected frequency.")
    st.stop()

plot_df = insert_time_gaps(series_df)
time_axis_seconds = (
    series_df["timestamp"] - series_df["timestamp"].min()
).dt.total_seconds().to_numpy(dtype=float)
power_axis_db = series_df["power_db"].to_numpy(dtype=float)
time_gaussian_fit = estimate_local_gaussian_fit(time_axis_seconds, power_axis_db, sigma_multiplier)
spike_detection = detect_sigma_spikes(
    power_axis_db,
    sigma_multiplier=sigma_multiplier,
    x=time_axis_seconds,
    min_weak_persistence_hits=min_weak_persistence_hits,
)

classification_tolerance_mhz = max(0.75, freq_step_mhz * 1.5)
point_rfi_matches = [classify_rfi_frequency(float(freq), tolerance_mhz=classification_tolerance_mhz) for freq in series_df["nearest_freq_mhz"].to_numpy(dtype=float)]
point_rfi_names = [format_rfi_names(matches) for matches in point_rfi_matches]
point_rfi_class = ["Known RFI" if matches else "Unknown RFI" for matches in point_rfi_matches]

detected_spike_indices = np.array(spike_detection["spike_indices"], dtype=int) if spike_detection is not None else np.array([], dtype=int)
detected_spike_count = int(len(detected_spike_indices))
known_spike_count = int(sum(point_rfi_class[idx] == "Known RFI" for idx in detected_spike_indices)) if detected_spike_count > 0 else 0
unknown_spike_count = int(detected_spike_count - known_spike_count)

known_name_set = set()
for idx in detected_spike_indices:
    for name in point_rfi_matches[idx]:
        known_name_set.add(name)

if detected_spike_count == 0:
    detected_rfi_status = "No RFI Detected"
    detected_rfi_label = "-"
elif known_spike_count > 0 and unknown_spike_count > 0:
    detected_rfi_status = "Known + Unknown"
    detected_rfi_label = ", ".join(sorted(known_name_set)) if known_name_set else "Unknown RFI"
elif known_spike_count > 0:
    detected_rfi_status = "Known RFI"
    detected_rfi_label = ", ".join(sorted(known_name_set)) if known_name_set else "Unknown RFI"
else:
    detected_rfi_status = "Unknown RFI"
    detected_rfi_label = "Unknown RFI"

known_spike_percentage = (known_spike_count / detected_spike_count * 100.0) if detected_spike_count else 0.0
unknown_spike_percentage = (unknown_spike_count / detected_spike_count * 100.0) if detected_spike_count else 0.0


st.sidebar.header("Metadata")
st.sidebar.write(f"File: {uploaded_file.name}")
st.sidebar.write(f"Total rows in file: {len(df)}")
st.sidebar.write(f"Selected channel: {selected_channel}")
if not rfi_channel_summary.empty:
    top_rfi = rfi_channel_summary.iloc[0]
    st.sidebar.write(
        f"Most RFI channel in file: {top_rfi['channel_name']} "
        f"({int(top_rfi['total_spikes'])} spikes)"
    )
st.sidebar.write(f"Selected band: {selected_band} ({band_min_mhz:.3f} to {band_max_mhz:.3f} MHz)")
st.sidebar.write("Band mode: Full-band fit only")
st.sidebar.write(f"Rows in selected channel: {channel_metadata['rows']}")
st.sidebar.write(
    f"Time range: {channel_metadata['start_time'].strftime('%d/%m/%Y %H:%M:%S')} to "
    f"{channel_metadata['end_time'].strftime('%d/%m/%Y %H:%M:%S')}"
)
st.sidebar.write(
    f"Frequency range: {channel_metadata['min_freq_mhz']:.3f} to "
    f"{channel_metadata['max_freq_mhz']:.3f} MHz"
)
st.sidebar.write(f"Samples per row: {channel_metadata['samples_per_row']}")
st.sidebar.write(f"Frequency resolution: {channel_metadata['freq_resolution_mhz']:.3f} MHz")
st.sidebar.write(f"Weak persistence hits: {min_weak_persistence_hits}")
if channel_metadata["median_gap_seconds"] > 0:
    st.sidebar.write(f"Median time gap: {channel_metadata['median_gap_seconds']:.1f} s")


info_col1, info_col2, info_col3 = st.columns(3)
with info_col1:
    st.metric("Selected Frequency", f"{selected_freq_mhz:.3f} MHz")
with info_col2:
    st.metric("Band Window", f"{band_min_mhz:.1f}-{band_max_mhz:.1f} MHz")
with info_col3:
    st.metric("Time Samples", len(series_df))

class_col1, class_col2, class_col3, class_col4 = st.columns(4)
with class_col1:
    st.metric("RFI Class", detected_rfi_status)
with class_col2:
    st.metric("RFI Name(s)", detected_rfi_label)
with class_col3:
    st.metric("Known % (Spikes)", f"{known_spike_percentage:.1f}%")
with class_col4:
    st.metric("Unknown % (Spikes)", f"{unknown_spike_percentage:.1f}%")

stats_row1_col1, stats_row1_col2, stats_row1_col3, stats_row1_col4 = st.columns(4)
stats_row1_col1.metric("Detected Spikes", detected_spike_count)
stats_row1_col2.metric("Known Spikes", known_spike_count)
stats_row1_col3.metric("Unknown Spikes", unknown_spike_count)
stats_row1_col4.metric("Time Samples", len(series_df))

stats_row2_col1, stats_row2_col2, stats_row2_col3, stats_row2_col4 = st.columns(4)
stats_row2_col1.metric("Selected Frequency", f"{selected_freq_mhz:.3f} MHz")
stats_row2_col2.metric("Band Window", f"{band_min_mhz:.1f}-{band_max_mhz:.1f} MHz")
stats_row2_col3.metric("Known % (Spikes)", f"{known_spike_percentage:.1f}%")
stats_row2_col4.metric("Unknown % (Spikes)", f"{unknown_spike_percentage:.1f}%")

if not rfi_channel_summary.empty:
    st.subheader("Whole-file RFI by Antenna/Channel")
    ranking_df = rfi_channel_summary.copy()
    ranking_df["bandwidth_impact_percent"] = ranking_df["spike_density_pct"].round(2)
    ranking_df["time_presence_percent"] = ranking_df["time_presence_pct"].round(2)
    st.dataframe(
        ranking_df[
            [
                "channel_name",
                "antenna",
                "channel",
                "valid_rows",
                "rows_with_rfi",
                "total_spikes",
                "bandwidth_impact_percent",
                "time_presence_percent",
            ]
        ].rename(
            columns={
                "channel_name": "Antenna/Channel",
                "antenna": "Antenna",
                "channel": "Channel",
                "valid_rows": "Rows",
                "rows_with_rfi": "Rows With RFI",
                "total_spikes": "RFI Spikes",
                "bandwidth_impact_percent": "Bandwidth Impact %",
                "time_presence_percent": "Time Presence %",
            }
        ),
        width="stretch",
    )

st.pyplot(build_time_plot(plot_df=plot_df, series_df=series_df, selected_freq_mhz=selected_freq_mhz, channel_name=selected_channel, gaussian_fit=time_gaussian_fit, spike_detection=spike_detection))


fit_col1, fit_col2, fit_col3 = st.columns(3)
with fit_col1:
    if time_gaussian_fit is not None:
        fit_center_time = series_df["timestamp"].min() + pd.to_timedelta(time_gaussian_fit["center"], unit="s")
        st.metric("Time Gaussian Center", fit_center_time.strftime("%H:%M:%S"))

    else:
        st.metric("Time Gaussian Center", "No strong spike")
        st.caption("No local peak crossed the selected sigma threshold for Gaussian fitting.")
with fit_col2:
    if spike_detection is not None:
        st.metric("Robust Sigma", f"{spike_detection['robust_sigma']:.3f} dB")


with fit_col3:
    if spike_detection is not None:
        st.metric("Detected Spikes", int(len(spike_detection["spike_indices"])))


st.subheader("Power Values")
display_df = series_df.copy()
display_df["timestamp"] = display_df["timestamp"].dt.strftime("%d/%m/%Y %H:%M:%S")
display_df["power_db"] = display_df["power_db"].round(3)
display_df["nearest_freq_mhz"] = display_df["nearest_freq_mhz"].round(3)
display_df["Spike Detected"] = "No"
display_df["RFI Name(s)"] = "-"
display_df["RFI Class"] = "No Spike"
display_df = display_df.rename(
    columns={
        "timestamp": "Time",
        "power_db": "Power (dB)",
        "nearest_freq_mhz": "Nearest Frequency Bin (MHz)",
    }
)
if spike_detection is not None:
    if len(detected_spike_indices) > 0:
        display_df.loc[detected_spike_indices, "Spike Detected"] = "Yes"
        display_df.loc[detected_spike_indices, "RFI Name(s)"] = [point_rfi_names[idx] for idx in detected_spike_indices]
        display_df.loc[detected_spike_indices, "RFI Class"] = [point_rfi_class[idx] for idx in detected_spike_indices]

st.dataframe(
    display_df[["Time", "Power (dB)", "Nearest Frequency Bin (MHz)", "Spike Detected", "RFI Class", "RFI Name(s)"]],
    width="stretch",
)

st.subheader("Unknown Frequencies (Selected Plot)")
if len(detected_spike_indices) == 0:
    st.write("No spikes were detected in the selected time-power plot.")
else:
    unknown_plot_df = display_df.iloc[detected_spike_indices].copy()
    unknown_plot_df = unknown_plot_df[unknown_plot_df["RFI Class"] == "Unknown RFI"]
    if unknown_plot_df.empty:
        st.write("No unknown frequencies were detected in this selected plot.")
    else:
        st.dataframe(
            unknown_plot_df[["Time", "Nearest Frequency Bin (MHz)", "Power (dB)"]].rename(
                columns={"Nearest Frequency Bin (MHz)": "Unknown Frequency (MHz)"}
            ),
            width="stretch",
        )
