from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st


st.set_page_config(page_title="Real-Time RFI Interface", layout="wide")
st.title("Real-Time RFI Read, Store, and Analysis Interface")


HEADER_COLUMNS = 11
DEFAULT_ANTENNAS = [
    "C03",
    "C12",
    "C00",
    "C09",
    "C02",
    "C01",
    "C04",
    "W01",
    "C11",
    "C14",
    "C13",
    "C10",
    "W02",
    "W03",
    "W04",
    "W05",
    "E01",
    "E02",
    "E03",
    "C05",
    "C06",
    "E04",
    "E05",
    "E06",
    "C08",
    "W06",
    "S01",
    "S02",
    "S03",
    "S04",
    "S05",
    "S06",
]
DEFAULT_CHANNELS = ["CH1", "CH2"]
FIXED_BASE_URL = "http://192.168.8.156/"
FIXED_REQUEST_TIMEOUT_SECONDS = 5.0
FIXED_AUTO_REFRESH_SECONDS = 5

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


def init_state() -> None:
    st.session_state.setdefault("captured_lines", [])
    st.session_state.setdefault("captured_records", [])
    st.session_state.setdefault("capture_log", [])
    st.session_state.setdefault("last_fetch_message", "")
    st.session_state.setdefault("auto_fetch_enabled", False)
    st.session_state.setdefault("latest_record", None)
    st.session_state.setdefault("latest_records_by_station", {})
    st.session_state.setdefault("latest_observation_by_station", {})
    st.session_state.setdefault("observation_records", {})
    st.session_state.setdefault("completed_observations", [])


def split_live_line(line: str) -> list[str]:
    cleaned = line.strip()
    if not cleaned:
        return []
    if "\t" in cleaned:
        return [part.strip() for part in cleaned.split("\t") if part.strip() != ""]
    return cleaned.split()


def extract_candidate_lines(raw_text: str) -> list[str]:
    if not raw_text:
        return []

    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not lines:
        return []

    candidates = []
    for line in lines:
        parts = split_live_line(line)
        if len(parts) >= HEADER_COLUMNS + 1:
            candidates.append(line)

    if candidates:
        return candidates

    return [raw_text.strip()]


def normalize_capture_parts(parts: list[str]) -> list[str]:
    if len(parts) <= HEADER_COLUMNS:
        return parts

    if len(parts) > HEADER_COLUMNS + 1 and parts[2].upper().startswith(("C", "E", "W", "S")) and parts[3].upper().startswith("CH"):
        normalized = parts[:2] + [f"{parts[2]} {parts[3]}"] + parts[4:]
        return normalized

    return parts


def parse_capture_line(line: str) -> dict[str, Any] | None:
    parts = normalize_capture_parts(split_live_line(line))
    if len(parts) <= HEADER_COLUMNS:
        return None

    try:
        f_start = float(parts[3])
        f_stop = float(parts[4])
        power_values = np.array([float(value) for value in parts[HEADER_COLUMNS:]], dtype=float)
    except (TypeError, ValueError):
        return None

    if power_values.size < 2:
        return None

    station_text = str(parts[2]).strip()
    station_bits = station_text.split()
    antenna = station_bits[0] if station_bits else station_text
    channel = station_bits[1] if len(station_bits) > 1 else ""

    timestamp_text = f"{str(parts[0]).strip()} {str(parts[1]).strip()}"
    timestamp = pd.to_datetime(timestamp_text, dayfirst=True, errors="coerce")
    freqs = np.linspace(f_start, f_stop, power_values.size)

    return {
        "raw_line": "\t".join(parts),
        "date_text": str(parts[0]).strip(),
        "time_text": str(parts[1]).strip(),
        "station": station_text,
        "antenna": antenna,
        "channel": channel,
        "timestamp": timestamp,
        "timestamp_text": timestamp_text,
        "fetched_timestamp": pd.NaT,
        "fetched_timestamp_text": "",
        "f_start_hz": f_start,
        "f_stop_hz": f_stop,
        "power_values": power_values,
        "freqs_hz": freqs,
        "min_power_db": float(np.min(power_values)),
        "max_power_db": float(np.max(power_values)),
        "mean_power_db": float(np.mean(power_values)),
        "samples": int(power_values.size),
    }


def fetch_live_row(file_url: str, timeout_seconds: float) -> tuple[str | None, str | None]:
    try:
        response = requests.get(file_url, timeout=timeout_seconds)
        if response.status_code != 200:
            return None, f"HTTP {response.status_code}"

        candidate_lines = extract_candidate_lines(response.text)
        if not candidate_lines:
            return None, "Empty response"

        latest_line = None
        latest_timestamp = None
        for candidate_line in candidate_lines:
            parsed = parse_capture_line(candidate_line)
            if parsed is None:
                continue

            parsed_timestamp = parsed.get("timestamp")
            if pd.notna(parsed_timestamp):
                if latest_timestamp is None or parsed_timestamp > latest_timestamp:
                    latest_timestamp = parsed_timestamp
                    latest_line = candidate_line
            else:
                # Keep fallback to the last parseable line when timestamp is unavailable.
                latest_line = candidate_line

        if latest_line is not None:
            return latest_line, None

        return None, "Response received but no parseable data row found"
    except requests.RequestException:
        return None, "Request failed"


def append_lines_to_file(lines: list[str], output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line.rstrip() + "\n")
    return len(lines)


def build_legacy_output_name(record: dict[str, Any] | None = None) -> str:
    if record is not None and pd.notna(record["timestamp"]):
        date_value = pd.Timestamp(record["timestamp"]).to_pydatetime()
        f_start_hz = int(round(record["f_start_hz"]))
        f_stop_hz = int(round(record["f_stop_hz"]))
    else:
        date_value = datetime.now()
        f_start_hz = 0
        f_stop_hz = 0

    date_label = date_value.strftime("%d %b%Y")
    return f"{date_label}_{f_start_hz:>4d}_{f_stop_hz}Hz.txt"


def mark_completed_observation(observation_name: str) -> None:
    completed = st.session_state.get("completed_observations", [])
    if observation_name and observation_name not in completed:
        completed.append(observation_name)
        st.session_state["completed_observations"] = completed


def classify_rfi_frequency(freq_mhz: float, tolerance_mhz: float) -> list[str]:
    matches: list[str] = []

    for entry in RFI_CATALOG:
        if entry["type"] == "point":
            if abs(freq_mhz - entry["min_mhz"]) <= tolerance_mhz:
                matches.append(entry["name"])
            continue

        if (entry["min_mhz"] - tolerance_mhz) <= freq_mhz <= (entry["max_mhz"] + tolerance_mhz):
            matches.append(entry["name"])

    seen = set()
    unique_matches = []
    for match in matches:
        if match in seen:
            continue
        seen.add(match)
        unique_matches.append(match)
    return unique_matches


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


def rolling_median_baseline(power_values: np.ndarray, window_size: int) -> np.ndarray:
    if len(power_values) == 0:
        return np.array([], dtype=float)

    if window_size < 3:
        return np.asarray(power_values, dtype=float)

    y = np.asarray(power_values, dtype=float)
    pad = window_size // 2

    def rolling_quantile_with_padding(values: np.ndarray, quantile: float) -> np.ndarray:
        pad_mode = "reflect" if len(values) > 1 else "edge"
        padded = np.pad(values, (pad, pad), mode=pad_mode)
        baseline_padded = (
            pd.Series(padded)
            .rolling(window=window_size, center=True, min_periods=window_size)
            .quantile(quantile)
            .to_numpy(dtype=float)
        )
        return baseline_padded[pad : pad + len(values)]

    # Iteratively suppress high outliers so broad RFI humps do not pull baseline upward.
    baseline = rolling_quantile_with_padding(y, quantile=0.35)
    working = y.copy()
    combined_spike_mask = np.zeros(len(y), dtype=bool)

    for _ in range(4):
        residual = working - baseline
        residual_center = float(np.median(residual))
        mad = float(np.median(np.abs(residual - residual_center)))
        residual_sigma = float(1.4826 * mad) if mad > 0 else float(np.std(residual))
        if residual_sigma <= 0:
            residual_sigma = 1e-12

        spike_mask = residual > (residual_center + 1.8 * residual_sigma)
        if not np.any(spike_mask):
            break

        combined_spike_mask |= spike_mask
        working = np.where(spike_mask, baseline, working)
        next_baseline = rolling_quantile_with_padding(working, quantile=0.35)
        if np.allclose(next_baseline, baseline, atol=1e-3):
            baseline = next_baseline
            break
        baseline = next_baseline

    # Expand spike zones and force baseline lower in those regions so broad bumps do not lift it.
    dilation_width = max(3, window_size // 6)
    dilated_spike_mask = (
        np.convolve(combined_spike_mask.astype(int), np.ones(dilation_width, dtype=int), mode="same") > 0
    )

    # Build strict envelope from bump-cleaned signal so wide plateaus do not bias the lower envelope upward.
    cleaned_for_strict = y.copy()
    cleaned_for_strict[dilated_spike_mask] = np.nan
    if np.isnan(cleaned_for_strict).any():
        valid = np.where(~np.isnan(cleaned_for_strict))[0]
        if len(valid) >= 2:
            cleaned_for_strict = np.interp(
                np.arange(len(cleaned_for_strict), dtype=float),
                valid.astype(float),
                cleaned_for_strict[valid],
            )
        elif len(valid) == 1:
            cleaned_for_strict = np.full_like(cleaned_for_strict, float(cleaned_for_strict[valid[0]]), dtype=float)
        else:
            cleaned_for_strict = np.full_like(cleaned_for_strict, float(np.median(y)), dtype=float)

    strict_lower_envelope = rolling_quantile_with_padding(cleaned_for_strict, quantile=0.20)
    baseline = np.where(dilated_spike_mask, strict_lower_envelope, baseline)

    # Keep baseline realistic in non-spike regions so it follows regular band-power curvature.
    median_trend = rolling_quantile_with_padding(y, quantile=0.50)
    baseline_floor = median_trend - 1.4
    baseline = np.where(~combined_spike_mask, np.maximum(baseline, baseline_floor), baseline)

    # Additional left-edge guard: prevent start-of-band underfit (commonly around 550-600 MHz).
    left_region = max(5, int(round(len(y) * 0.18)))
    baseline[:left_region] = np.maximum(baseline[:left_region], median_trend[:left_region] - 0.8)

    # Right-edge guard: avoid end-of-band baseline jumps caused by terminal spikes.
    right_region = max(5, int(round(len(y) * 0.12)))
    right_floor = median_trend[-right_region:] - 0.9
    right_ceiling = np.minimum(
        median_trend[-right_region:] + 0.3,
        strict_lower_envelope[-right_region:] + 1.0,
    )
    baseline[-right_region:] = np.clip(baseline[-right_region:], right_floor, right_ceiling)

    # Light smoothing avoids staircase artifacts without letting baseline ride large humps.
    smooth_window = max(3, window_size // 5)
    if smooth_window % 2 == 0:
        smooth_window += 1
    baseline = (
        pd.Series(baseline)
        .rolling(window=smooth_window, center=True, min_periods=1)
        .mean()
        .to_numpy(dtype=float)
    )

    # Re-apply right-edge clamp after smoothing.
    baseline[-right_region:] = np.clip(baseline[-right_region:], right_floor, right_ceiling)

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


def fit_polynomial_baseline(power_values: np.ndarray, poly_degree: int = 4) -> np.ndarray:
    """Fit a polynomial baseline to power values.
    
    Args:
        power_values: Array of power values
        poly_degree: Degree of polynomial (default 4)
    
    Returns:
        Array of baseline values (same shape as input)
    """
    if len(power_values) < 2:
        return np.asarray(power_values, dtype=float)
    
    x = np.arange(len(power_values), dtype=float)
    try:
        coeffs = np.polyfit(x, power_values, poly_degree)
        baseline = np.polyval(coeffs, x)
        return np.asarray(baseline, dtype=float)
    except Exception:
        return np.asarray(power_values, dtype=float)


def compute_robust_residual_sigma(residual: np.ndarray) -> tuple[float, float]:
    if len(residual) == 0:
        return 0.0, 1e-12

    working = np.asarray(residual, dtype=float)
    center = float(np.median(working))
    sigma = 1e-12

    # Iteratively suppress high-side outliers so strong RFI does not inflate noise sigma.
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


def get_fully_covered_band(freq_mhz: np.ndarray) -> tuple[str, tuple[float, float]] | tuple[None, None]:
    if len(freq_mhz) == 0:
        return None, None

    file_min_mhz = float(np.min(freq_mhz))
    file_max_mhz = float(np.max(freq_mhz))
    covered_bands = []

    for band_name, (band_min, band_max) in BAND_RANGES_MHZ.items():
        if file_min_mhz <= band_min and file_max_mhz >= band_max:
            covered_bands.append((band_name, (band_min, band_max)))

    if not covered_bands:
        return None, None

    covered_bands.sort(key=lambda item: (item[1][1] - item[1][0]), reverse=True)
    return covered_bands[0]


def classify_record_rfi(
    record: dict[str, Any],
    sigma_multiplier: float = 3.0,
    poly_degree: int = 4,
    temporal_history_freqs: list[np.ndarray] | None = None,
    min_weak_persistence_hits: int = 1,
) -> dict[str, Any]:
    freqs_hz = np.asarray(record["freqs_hz"], dtype=float)
    power_values = np.asarray(record["power_values"], dtype=float)
    freq_mhz_all = freqs_hz / 1e6

    band_name, band_limits = get_fully_covered_band(freq_mhz_all)
    if band_name is None or band_limits is None:
        return {
            "rfi_points": 0,
            "known_points": 0,
            "unknown_points": 0,
            "known_percentage": 0.0,
            "unknown_percentage": 0.0,
            "known_names": "Unknown RFI",
            "classification": "No Full Band Fit",
            "known_indices": np.array([], dtype=int),
            "unknown_indices": np.array([], dtype=int),
            "weak_indices": np.array([], dtype=int),
            "baseline": np.array([], dtype=float),
            "threshold": np.array([], dtype=float),
            "weak_threshold": np.array([], dtype=float),
            "sigma_multiplier": sigma_multiplier,
            "plot_freq_mhz": np.array([], dtype=float),
            "plot_power_values": np.array([], dtype=float),
            "band_name": "",
            "band_min_mhz": np.nan,
            "band_max_mhz": np.nan,
            "full_band_applied": False,
            "known_name_point_counts": {},
            "row_known_names": [],
            "known_freqs_mhz": [],
            "unknown_freqs_mhz": [],
        }

    band_min_mhz, band_max_mhz = band_limits
    band_mask = (freq_mhz_all >= band_min_mhz) & (freq_mhz_all <= band_max_mhz)
    freqs_hz = freqs_hz[band_mask]
    power_values = power_values[band_mask]

    if len(freqs_hz) < 5 or len(power_values) < 5:
        return {
            "rfi_points": 0,
            "known_points": 0,
            "unknown_points": 0,
            "known_percentage": 0.0,
            "unknown_percentage": 0.0,
            "known_names": "Unknown RFI",
            "classification": "Unknown RFI",
            "known_indices": np.array([], dtype=int),
            "unknown_indices": np.array([], dtype=int),
            "weak_indices": np.array([], dtype=int),
            "baseline": np.array([], dtype=float),
            "threshold": np.array([], dtype=float),
            "weak_threshold": np.array([], dtype=float),
            "sigma_multiplier": sigma_multiplier,
            "plot_freq_mhz": np.array([], dtype=float),
            "plot_power_values": np.array([], dtype=float),
            "band_name": band_name,
            "band_min_mhz": band_min_mhz,
            "band_max_mhz": band_max_mhz,
            "full_band_applied": True,
            "known_name_point_counts": {},
            "row_known_names": [],
            "known_freqs_mhz": [],
            "unknown_freqs_mhz": [],
        }

    freq_mhz = freqs_hz / 1e6
    freq_resolution_mhz = float(abs(freq_mhz[1] - freq_mhz[0])) if len(freq_mhz) > 1 else 1.0
    tolerance_mhz = max(0.75, freq_resolution_mhz * 1.5)

    # Use a lower-envelope baseline so large RFI peaks do not pull the fit upward.
    baseline_window = infer_baseline_window(power_values)
    baseline = rolling_median_baseline(power_values, window_size=baseline_window)
    residual = power_values - baseline
    residual_center, residual_sigma = compute_robust_residual_sigma(residual)

    # Strong threshold at sigma_multiplier.
    threshold = baseline + residual_center + sigma_multiplier * residual_sigma
    
    # Weak threshold at half sigma (1.5-sigma for 3.0 multiplier).
    weak_multiplier = max(1.0, sigma_multiplier * 0.5)
    weak_threshold = baseline + residual_center + weak_multiplier * residual_sigma
    
    # Detect every sample above the threshold so extended RFI regions are not collapsed into a single peak.
    strong_indices = np.where(power_values >= threshold)[0].astype(int)
    
    # Weak RFI is any sample above the weak threshold but below the strong threshold.
    weak_indices = np.where((power_values >= weak_threshold) & (power_values < threshold))[0].astype(int)

    # Keep weak points that persist near the same frequency in recent captures.
    weak_indices = apply_weak_temporal_persistence(
        freq_mhz=freq_mhz,
        weak_indices=weak_indices,
        temporal_history_freqs=temporal_history_freqs,
        tolerance_mhz=tolerance_mhz,
        min_hits=min_weak_persistence_hits,
    )
    
    # Combine strong and weak for classification
    all_spike_indices = np.union1d(strong_indices, weak_indices)

    known_indices = []
    unknown_indices = []
    known_name_set = set()
    known_name_point_counts: dict[str, int] = {}
    known_freqs_mhz: list[float] = []
    unknown_freqs_mhz: list[float] = []

    for idx in all_spike_indices:
        matches = classify_rfi_frequency(float(freq_mhz[idx]), tolerance_mhz=tolerance_mhz)
        if matches:
            known_indices.append(int(idx))
            known_freqs_mhz.append(float(freq_mhz[idx]))
            for name in matches:
                known_name_set.add(name)
                known_name_point_counts[name] = int(known_name_point_counts.get(name, 0) + 1)
        else:
            unknown_indices.append(int(idx))
            unknown_freqs_mhz.append(float(freq_mhz[idx]))

    rfi_points = int(len(all_spike_indices))
    known_points = int(len(known_indices))
    unknown_points = int(len(unknown_indices))
    known_percentage = float(known_points / rfi_points * 100.0) if rfi_points > 0 else 0.0
    unknown_percentage = float(unknown_points / rfi_points * 100.0) if rfi_points > 0 else 0.0

    if known_points > 0 and unknown_points > 0:
        classification = "Known + Unknown"
    elif known_points > 0:
        classification = "Known RFI"
    elif rfi_points > 0:
        classification = "Unknown RFI"
    else:
        classification = "No RFI Detected"

    known_names = ", ".join(sorted(known_name_set)) if known_name_set else "Unknown RFI"

    return {
        "rfi_points": rfi_points,
        "known_points": known_points,
        "unknown_points": unknown_points,
        "known_percentage": known_percentage,
        "unknown_percentage": unknown_percentage,
        "known_names": known_names,
        "classification": classification,
        "known_indices": np.array(known_indices, dtype=int),
        "unknown_indices": np.array(unknown_indices, dtype=int),
        "weak_indices": weak_indices,
        "baseline": np.asarray(baseline, dtype=float),
        "threshold": np.asarray(threshold, dtype=float),
        "weak_threshold": np.asarray(weak_threshold, dtype=float),
        "sigma_multiplier": sigma_multiplier,
        "plot_freq_mhz": np.asarray(freq_mhz, dtype=float),
        "plot_power_values": np.asarray(power_values, dtype=float),
        "band_name": band_name,
        "band_min_mhz": float(band_min_mhz),
        "band_max_mhz": float(band_max_mhz),
        "full_band_applied": True,
        "known_name_point_counts": known_name_point_counts,
        "row_known_names": sorted(known_name_set),
        "known_freqs_mhz": [round(value, 4) for value in known_freqs_mhz],
        "unknown_freqs_mhz": [round(value, 4) for value in unknown_freqs_mhz],
        "detected_freqs_mhz": [round(float(freq_mhz[idx]), 4) for idx in all_spike_indices],
    }


def build_observation_summary(records: list[dict[str, Any]], sigma_multiplier: float = 3.0) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not records:
        empty_summary = {
            "total_rows": 0,
            "total_bandwidth_points": 0,
            "corrupted_rows": 0,
            "corrupted_rows_percentage": 0.0,
            "corrupted_percentage": 0.0,
            "known_points": 0,
            "unknown_points": 0,
            "known_percentage": 0.0,
            "unknown_percentage": 0.0,
            "total_rfi_points": 0,
        }
        return empty_summary, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    total_rows = len(records)
    total_bandwidth_points = int(sum(int(record.get("samples", 0)) for record in records))
    corrupted_rows = 0
    known_points = 0
    unknown_points = 0
    rfi_point_counts: dict[str, int] = {}
    rfi_row_presence: dict[str, int] = {}
    unknown_freq_rows: list[dict[str, Any]] = []

    channel_totals: dict[str, int] = {}
    channel_corrupted: dict[str, int] = {}
    channel_total_points: dict[str, int] = {}
    channel_rfi_points: dict[str, int] = {}
    station_temporal_history: dict[str, list[np.ndarray]] = {}

    for record in records:
        station = str(record.get("station", "")).strip()
        channel_totals[station] = int(channel_totals.get(station, 0) + 1)
        channel_total_points[station] = int(channel_total_points.get(station, 0) + int(record.get("samples", 0)))

        temporal_history = station_temporal_history.get(station, [])
        summary = classify_record_rfi(
            record,
            sigma_multiplier=sigma_multiplier,
            temporal_history_freqs=temporal_history,
            min_weak_persistence_hits=1,
        )

        detected_freqs = np.asarray(summary.get("detected_freqs_mhz", []), dtype=float)
        updated_history = list(temporal_history)
        if len(detected_freqs) > 0:
            updated_history.append(detected_freqs)
        station_temporal_history[station] = updated_history[-3:]

        row_rfi_points = int(summary.get("rfi_points", 0))
        row_known_points = int(summary.get("known_points", 0))
        row_unknown_points = int(summary.get("unknown_points", 0))

        if row_rfi_points > 0:
            corrupted_rows += 1
            channel_corrupted[station] = int(channel_corrupted.get(station, 0) + 1)

        channel_rfi_points[station] = int(channel_rfi_points.get(station, 0) + row_rfi_points)

        known_points += row_known_points
        unknown_points += row_unknown_points

        point_counts = summary.get("known_name_point_counts", {})
        for rfi_name, count in point_counts.items():
            rfi_point_counts[rfi_name] = int(rfi_point_counts.get(rfi_name, 0) + int(count))

        row_known_names = summary.get("row_known_names", [])
        for rfi_name in row_known_names:
            rfi_row_presence[rfi_name] = int(rfi_row_presence.get(rfi_name, 0) + 1)

        for freq_mhz in summary.get("unknown_freqs_mhz", []):
            unknown_freq_rows.append(
                {
                    "Timestamp": str(record.get("timestamp_text", "")),
                    "Station": station,
                    "Unknown Frequency (MHz)": float(freq_mhz),
                }
            )

    total_rfi_points = int(known_points + unknown_points)
    summary_data = {
        "total_rows": int(total_rows),
        "total_bandwidth_points": int(total_bandwidth_points),
        "corrupted_rows": int(corrupted_rows),
        "corrupted_rows_percentage": (corrupted_rows / total_rows * 100.0) if total_rows > 0 else 0.0,
        "corrupted_percentage": (total_rfi_points / total_bandwidth_points * 100.0) if total_bandwidth_points > 0 else 0.0,
        "known_points": int(known_points),
        "unknown_points": int(unknown_points),
        "known_percentage": (known_points / total_bandwidth_points * 100.0) if total_bandwidth_points > 0 else 0.0,
        "unknown_percentage": (unknown_points / total_bandwidth_points * 100.0) if total_bandwidth_points > 0 else 0.0,
        "total_rfi_points": int(total_rfi_points),
    }

    rfi_rows = []
    for rfi_name, count in sorted(rfi_point_counts.items(), key=lambda item: item[1], reverse=True):
        rows_present = int(rfi_row_presence.get(rfi_name, 0))
        rfi_rows.append(
            {
                "RFI Name(s)": rfi_name,
                "RFI Points": int(count),
                "Rows With RFI": rows_present,
                "Bandwidth Impact %": round((count / total_bandwidth_points * 100.0), 2) if total_bandwidth_points > 0 else 0.0,
                "Time Presence %": round((rows_present / total_rows * 100.0), 2) if total_rows > 0 else 0.0,
            }
        )
    rfi_breakdown_df = pd.DataFrame(rfi_rows)

    channel_rows = []
    for station, total in sorted(channel_totals.items()):
        corrupted = int(channel_corrupted.get(station, 0))
        total_points = int(channel_total_points.get(station, 0))
        rfi_points = int(channel_rfi_points.get(station, 0))
        channel_rows.append(
            {
                "Channel": station,
                "Rows": int(total),
                "Corrupted Rows": int(corrupted),
                "Total Bandwidth Points": total_points,
                "RFI Points": rfi_points,
                "Channel Corrupted % (Points)": round((rfi_points / total_points * 100.0), 2) if total_points > 0 else 0.0,
            }
        )
    channel_corruption_df = pd.DataFrame(channel_rows)

    unknown_freq_df = pd.DataFrame(unknown_freq_rows)

    return summary_data, rfi_breakdown_df, channel_corruption_df, unknown_freq_df


def plot_live_spectrum(record: dict[str, Any], rfi_summary: dict[str, Any] | None = None):
    fig, ax = plt.subplots(figsize=(12, 5))
    if rfi_summary is not None and len(np.asarray(rfi_summary.get("plot_freq_mhz", []), dtype=float)) > 0:
        freq_mhz = np.asarray(rfi_summary.get("plot_freq_mhz", []), dtype=float)
        power_values = np.asarray(rfi_summary.get("plot_power_values", []), dtype=float)
    else:
        freq_mhz = record["freqs_hz"] / 1e6
        power_values = record["power_values"]

    ax.plot(freq_mhz, power_values, color="#0B6E4F", lw=1.5)

    if rfi_summary is not None:
        baseline = np.asarray(rfi_summary.get("baseline", np.array([], dtype=float)), dtype=float)
        threshold = np.asarray(rfi_summary.get("threshold", np.array([], dtype=float)), dtype=float)
        weak_threshold = np.asarray(rfi_summary.get("weak_threshold", np.array([], dtype=float)), dtype=float)
        sigma_multiplier = float(rfi_summary.get("sigma_multiplier", 3.0))

        if len(baseline) == len(freq_mhz):
            ax.plot(freq_mhz, baseline, color="#1F3A93", lw=1.8, ls="-", label="Baseline")
        # if len(weak_threshold) == len(freq_mhz):
        #     ax.plot(
        #         freq_mhz,
        #         weak_threshold,
        #         color="#FFA500",
        #         lw=1.5,
        #         ls="--",
        #         label="Weak Spike Threshold",
        #     )
        # if len(threshold) == len(freq_mhz):
        #     ax.plot(
        #         freq_mhz,
        #         threshold,
        #         color="#7D3C98",
        #         lw=1.5,
        #         ls=":",
        #         label=f"{sigma_multiplier:.1f} sigma Threshold",
        #     )

        known_indices = np.asarray(rfi_summary.get("known_indices", np.array([], dtype=int)), dtype=int)
        unknown_indices = np.asarray(rfi_summary.get("unknown_indices", np.array([], dtype=int)), dtype=int)

        if len(known_indices) > 0:
            ax.scatter(
                freq_mhz[known_indices],
                power_values[known_indices],
                color="#D62728",
                s=18,
                marker="x",
                label=f"Known RFI ({len(known_indices)})",
            )
        if len(unknown_indices) > 0:
            ax.scatter(
                freq_mhz[unknown_indices],
                power_values[unknown_indices],
                color="#FF8C00",
                s=18,
                marker="x",
                label=f"Unknown RFI ({len(unknown_indices)})",
            )

    display_time = record.get("fetched_timestamp_text") or record.get("timestamp_text", "")
    band_text = ""
    if rfi_summary is not None and bool(rfi_summary.get("full_band_applied", False)):
        band_text = (
            f" | {rfi_summary.get('band_name', '')} "
            f"({float(rfi_summary.get('band_min_mhz', np.nan)):.1f}-{float(rfi_summary.get('band_max_mhz', np.nan)):.1f} MHz)"
        )
    ax.set_title(f"Latest Spectrum | {record['station']} | {display_time}{band_text}")
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Power (dB)")
    ax.grid(True, linestyle=":", alpha=0.4)
    if rfi_summary is not None and (len(rfi_summary.get("known_indices", [])) > 0 or len(rfi_summary.get("unknown_indices", [])) > 0):
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def get_latest_records_for_selection(
    records: list[dict[str, Any]],
    selected_antennas: list[str],
    selected_channels: list[str],
) -> list[dict[str, Any]]:
    if not records:
        return []

    selected_antenna_set = set(selected_antennas)
    selected_channel_set = set(selected_channels)
    latest_by_station: dict[str, dict[str, Any]] = {}

    for record in records:
        antenna = str(record.get("antenna", ""))
        channel = str(record.get("channel", ""))
        station = str(record.get("station", "")).strip()

        if selected_antenna_set and antenna not in selected_antenna_set:
            continue
        if selected_channel_set and channel not in selected_channel_set:
            continue
        if not station:
            continue

        latest_by_station[station] = record

    latest_records = list(latest_by_station.values())
    latest_records.sort(key=lambda item: item.get("station", ""))
    return latest_records


init_state()
if st.session_state["latest_record"] is not None:

    output_file_name = build_legacy_output_name(st.session_state["latest_record"])
else:
    output_file_name = build_legacy_output_name()


st.sidebar.header("Live Source")
base_url = FIXED_BASE_URL
timeout_seconds = FIXED_REQUEST_TIMEOUT_SECONDS
refresh_seconds = FIXED_AUTO_REFRESH_SECONDS
st.sidebar.write(f"Base URL: {base_url}")
st.sidebar.write(f"Request timeout (s): {timeout_seconds:.2f}")
st.sidebar.write(f"Auto-refresh interval (s): {refresh_seconds}")

selected_antennas = st.sidebar.multiselect("Antennas", DEFAULT_ANTENNAS, default=DEFAULT_ANTENNAS)
selected_channels = st.sidebar.multiselect("Channels", DEFAULT_CHANNELS, default=DEFAULT_CHANNELS)

st.sidebar.header("Storage")
save_each_fetch = st.sidebar.checkbox("Append fetched rows to text file", value=True)
st.sidebar.write(f"Saving file format: {output_file_name}")

st.sidebar.header("Detection")
live_sigma_multiplier = st.sidebar.slider(
    "Live detection sigma",
    min_value=2.0,
    max_value=6.0,
    value=3.0,
    step=0.5,
)
full_band_only = st.sidebar.checkbox("Full-band fit only for plotting", value=True)

controls_col1, controls_col2, controls_col3 = st.columns(3)
fetch_once = controls_col1.button("Fetch Live Data Now", width="stretch")
clear_session = controls_col2.button("Clear Captured Session", width="stretch")
toggle_auto = controls_col3.button(
    "Stop Auto Fetch" if st.session_state["auto_fetch_enabled"] else "Start Auto Fetch",
    width="stretch",
)

if toggle_auto:
    st.session_state["auto_fetch_enabled"] = not st.session_state["auto_fetch_enabled"]

if clear_session:
    st.session_state["captured_lines"] = []
    st.session_state["captured_records"] = []
    st.session_state["capture_log"] = []
    st.session_state["latest_record"] = None
    st.session_state["latest_records_by_station"] = {}
    st.session_state["latest_observation_by_station"] = {}
    st.session_state["observation_records"] = {}
    st.session_state["completed_observations"] = []
    st.session_state["last_fetch_message"] = "Captured session cleared."


should_fetch = fetch_once or st.session_state["auto_fetch_enabled"]
new_records: list[dict[str, Any]] = []

if should_fetch:
    fetched_lines: list[str] = []
    lines_by_output_file: dict[str, list[str]] = {}
    fetch_errors: list[str] = []
    current_cycle_latest_by_station: dict[str, dict[str, Any]] = {}

    for antenna in selected_antennas:
        for channel in selected_channels:
            file_url = f"{base_url.rstrip('/')}/{antenna}_{channel}.txt"
            line, error_text = fetch_live_row(file_url, timeout_seconds)
            if not line:
                if error_text is not None and len(fetch_errors) < 8:
                    fetch_errors.append(f"{antenna}_{channel}: {error_text}")
                continue

            record = parse_capture_line(line)
            if record is None:
                if len(fetch_errors) < 8:
                    fetch_errors.append(f"{antenna}_{channel}: parsing failed after fetch")
                continue

            fetch_now = datetime.now()
            record["fetched_timestamp"] = pd.Timestamp(fetch_now)
            record["fetched_timestamp_text"] = fetch_now.strftime("%d/%m/%Y %H:%M:%S")

            st.session_state["captured_lines"].append(record["raw_line"])
            st.session_state["captured_records"].append(record)
            st.session_state["capture_log"].append(
                {
                    "timestamp": record["fetched_timestamp_text"],
                    "source_url": file_url,
                    "station": record["station"],
                }
            )
            st.session_state["latest_record"] = record
            current_cycle_latest_by_station[record["station"]] = record
            output_file_name = build_legacy_output_name(record)
            record["observation_name"] = output_file_name

            previous_observation = st.session_state["latest_observation_by_station"].get(record["station"])
            if previous_observation and previous_observation != output_file_name:
                mark_completed_observation(previous_observation)
            st.session_state["latest_observation_by_station"][record["station"]] = output_file_name

            observation_records = st.session_state["observation_records"]
            observation_records.setdefault(output_file_name, []).append(record)
            st.session_state["observation_records"] = observation_records

            fetched_lines.append(record["raw_line"])
            lines_by_output_file.setdefault(output_file_name, []).append(record["raw_line"])
            new_records.append(record)

    st.session_state["latest_records_by_station"] = current_cycle_latest_by_station

    if fetched_lines and save_each_fetch:
        total_written = 0
        for observation_name, observation_lines in lines_by_output_file.items():
            output_path = Path(observation_name)
            total_written += append_lines_to_file(observation_lines, output_path)

        st.session_state["last_fetch_message"] = (
            f"Fetched {len(fetched_lines)} rows and appended {total_written} rows across {len(lines_by_output_file)} observation file(s)."
        )
    elif fetched_lines:
        st.session_state["last_fetch_message"] = f"Fetched {len(fetched_lines)} rows into the in-memory session."
    else:
        if fetch_errors:
            st.session_state["last_fetch_message"] = (
                "No valid live rows were fetched from the selected URLs. "
                + " | ".join(fetch_errors)
            )
        else:
            st.session_state["last_fetch_message"] = "No valid live rows were fetched from the selected URLs."


if st.session_state["last_fetch_message"]:
    st.info(st.session_state["last_fetch_message"])


parsed_records = list(st.session_state.get("captured_records", []))
latest_record = st.session_state["latest_record"]
cycle_records = list(st.session_state.get("latest_records_by_station", {}).values())
latest_selected_records = get_latest_records_for_selection(cycle_records, selected_antennas, selected_channels)


summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
summary_col1.metric("Captured Rows", len(parsed_records))
summary_col2.metric("Unique Stations", len({record["station"] for record in parsed_records}))
summary_col3.metric("Latest Fetch Rows", len(new_records))
summary_col4.metric("Auto Fetch", "ON" if st.session_state["auto_fetch_enabled"] else "OFF")

if latest_record is None and parsed_records:
    latest_record = parsed_records[-1]

if not latest_selected_records:
    st.warning("No captured live rows are available yet. Use the fetch button or start auto fetch.")
else:
    if latest_record is None:
        latest_record = latest_selected_records[-1]

    classified_records = []
    captured_records_all = list(st.session_state.get("captured_records", []))
    for record in latest_selected_records:
        station_name = str(record.get("station", "")).strip()
        station_history_records = [
            history_record
            for history_record in captured_records_all
            if str(history_record.get("station", "")).strip() == station_name and history_record is not record
        ]
        station_history_records = station_history_records[-3:]

        temporal_history_freqs: list[np.ndarray] = []
        for history_record in station_history_records:
            history_summary = classify_record_rfi(
                history_record,
                sigma_multiplier=live_sigma_multiplier,
                temporal_history_freqs=None,
            )
            history_detected = np.asarray(history_summary.get("detected_freqs_mhz", []), dtype=float)
            if len(history_detected) > 0:
                temporal_history_freqs.append(history_detected)

        summary = classify_record_rfi(
            record,
            sigma_multiplier=live_sigma_multiplier,
            temporal_history_freqs=temporal_history_freqs,
            min_weak_persistence_hits=1,
        )
        classified_records.append({"record": record, "summary": summary})

    if full_band_only:
        plotted_records = [item for item in classified_records if bool(item["summary"].get("full_band_applied", False))]
    else:
        plotted_records = classified_records

    if not plotted_records:
        st.warning("No selected live records are available for the current plotting mode.")
        plotted_records = []

    aggregate_rfi_points = int(sum(item["summary"]["rfi_points"] for item in plotted_records))
    aggregate_known_points = int(sum(item["summary"]["known_points"] for item in plotted_records))
    aggregate_unknown_points = int(sum(item["summary"]["unknown_points"] for item in plotted_records))
    aggregate_total_bandwidth_points = int(sum(len(np.asarray(item["summary"].get("plot_power_values", []), dtype=float)) for item in plotted_records))
    aggregate_rfi_density_pct = (aggregate_rfi_points / aggregate_total_bandwidth_points * 100.0) if aggregate_total_bandwidth_points > 0 else 0.0
    aggregate_known_bw_pct = (aggregate_known_points / aggregate_total_bandwidth_points * 100.0) if aggregate_total_bandwidth_points > 0 else 0.0
    aggregate_unknown_bw_pct = (aggregate_unknown_points / aggregate_total_bandwidth_points * 100.0) if aggregate_total_bandwidth_points > 0 else 0.0

    live_col1, live_col2, live_col3, live_col4 = st.columns(4)
    live_col1.metric("Displayed Stations", len(plotted_records))
    live_col2.metric("Latest Station", latest_record["station"])
    live_col3.metric("Latest Min Power", f"{latest_record['min_power_db']:.2f} dB")
    live_col4.metric("Latest Max Power", f"{latest_record['max_power_db']:.2f} dB")

    class_col1, class_col2, class_col3, class_col4, class_col5 = st.columns(5)
    class_col1.metric("Bandwidth Points", aggregate_total_bandwidth_points)
    class_col2.metric("Detected RFI Points", aggregate_rfi_points)
    class_col3.metric("RFI Density %", f"{aggregate_rfi_density_pct:.2f}%")
    class_col4.metric("Known % (Bandwidth)", f"{aggregate_known_bw_pct:.2f}%")
    class_col5.metric("Unknown % (Bandwidth)", f"{aggregate_unknown_bw_pct:.2f}%")
    st.caption(
        f"Detected points summary -> Known: {aggregate_known_points} | Unknown: {aggregate_unknown_points} "
        f"across {aggregate_total_bandwidth_points} total bandwidth points."
    )

    section_title = "Latest Spectrum per Selected Antenna/Channel"
    if full_band_only:
        section_title += " (Full-band fit only)"
    st.subheader(section_title)

    if full_band_only and len(plotted_records) != len(classified_records):
        skipped = len(classified_records) - len(plotted_records)
        st.caption(f"Skipped {skipped} station(s) that do not fully cover Band-2, Band-3, Band-4, or Band-5.")

    plot_cols = st.columns(2)
    for idx, item in enumerate(plotted_records):
        record = item["record"]
        summary = item["summary"]
        with plot_cols[idx % 2]:
            st.pyplot(plot_live_spectrum(record, rfi_summary=summary), width="stretch")
            station_bandwidth_points = int(len(np.asarray(summary.get("plot_power_values", []), dtype=float)))
            station_known_bw_pct = (summary["known_points"] / station_bandwidth_points * 100.0) if station_bandwidth_points > 0 else 0.0
            station_unknown_bw_pct = (summary["unknown_points"] / station_bandwidth_points * 100.0) if station_bandwidth_points > 0 else 0.0
            st.caption(
                f"{record['station']} -> {summary['classification']} | Names: {summary['known_names']} | "
                f"Known {station_known_bw_pct:.2f}% (bandwidth) | Unknown {station_unknown_bw_pct:.2f}% (bandwidth)"
            )

    details_rows: list[dict[str, Any]] = []
    for item in plotted_records:
        row_record = item["record"]
        row_summary = item["summary"]
        row_bandwidth_points = int(len(np.asarray(row_summary.get("plot_power_values", []), dtype=float)))
        row_rfi_points = int(row_summary.get("rfi_points", 0))
        row_known_points = int(row_summary.get("known_points", 0))
        row_unknown_points = int(row_summary.get("unknown_points", 0))
        row_rfi_density_pct = (row_rfi_points / row_bandwidth_points * 100.0) if row_bandwidth_points > 0 else 0.0
        row_known_bw_pct = (row_known_points / row_bandwidth_points * 100.0) if row_bandwidth_points > 0 else 0.0
        row_unknown_bw_pct = (row_unknown_points / row_bandwidth_points * 100.0) if row_bandwidth_points > 0 else 0.0

        details_rows.append(
            {
                "Station": row_record["station"],
                "Fetch Time": row_record.get("fetched_timestamp_text", ""),
                "Source Time": row_record["timestamp_text"],
                "Band": row_summary.get("band_name", ""),
                "Bandwidth Start (MHz)": round(float(row_summary.get("band_min_mhz", np.nan)), 3),
                "Bandwidth Stop (MHz)": round(float(row_summary.get("band_max_mhz", np.nan)), 3),
                "Bandwidth Points": row_bandwidth_points,
                "Detected RFI Points": row_rfi_points,
                "RFI Density %": round(row_rfi_density_pct, 2),
                "Known Points": row_known_points,
                "Known % (Bandwidth)": round(row_known_bw_pct, 2),
                "Unknown Points": row_unknown_points,
                "Unknown % (Bandwidth)": round(row_unknown_bw_pct, 2),
                "RFI Class": row_summary["classification"],
                "RFI Name(s)": row_summary["known_names"],
                "Unknown Frequencies (MHz)": ", ".join(str(freq) for freq in row_summary.get("unknown_freqs_mhz", [])) or "-",
            }
        )
    details_df = pd.DataFrame(details_rows)
    st.dataframe(details_df, width="stretch")


all_observation_names = sorted(st.session_state.get("observation_records", {}).keys())
current_observation_name = latest_record.get("observation_name") if latest_record is not None else None
default_observation_index = (
    all_observation_names.index(current_observation_name)
    if current_observation_name in all_observation_names
    else (len(all_observation_names) - 1 if all_observation_names else 0)
)

if all_observation_names:
    st.subheader("Whole Observation Statistics")
    selected_observation = st.selectbox(
        "Select observation file",
        all_observation_names,
        index=default_observation_index,
    )

    selected_observation_records = st.session_state["observation_records"].get(selected_observation, [])
    obs_summary, obs_rfi_breakdown_df, obs_channel_corruption_df, obs_unknown_freq_df = build_observation_summary(
        selected_observation_records,
        sigma_multiplier=live_sigma_multiplier,
    )

    obs_col1, obs_col2, obs_col3, obs_col4, obs_col5 = st.columns(5)
    obs_col1.metric("Observation Rows", obs_summary["total_rows"])
    obs_col2.metric("Corrupted % (Points)", f"{obs_summary['corrupted_percentage']:.2f}%")
    obs_col3.metric("Rows With RFI %", f"{obs_summary['corrupted_rows_percentage']:.2f}%")
    obs_col4.metric("Known RFI %", f"{obs_summary['known_percentage']:.2f}%")
    obs_col5.metric("Unknown RFI %", f"{obs_summary['unknown_percentage']:.2f}%")

    st.caption(
        f"Observation: {selected_observation} | Total bandwidth points: {obs_summary.get('total_bandwidth_points', 0)} | "
        f"Detected RFI points: {obs_summary['total_rfi_points']} "
        f"(Known: {obs_summary['known_points']}, Unknown: {obs_summary['unknown_points']})"
    )

    st.subheader("Per-RFI Impact in Observation (Bandwidth + Time)")
    if obs_rfi_breakdown_df.empty:
        st.write("No known RFI names detected for this observation.")
    else:
        st.dataframe(obs_rfi_breakdown_df, width="stretch")

    st.subheader("Channel Corruption in Observation (Bandwidth Based)")
    if obs_channel_corruption_df.empty:
        st.write("No channel corruption statistics are available for this observation.")
    else:
        st.dataframe(obs_channel_corruption_df, width="stretch")

    st.subheader("Unknown Frequencies in Observation")
    if obs_unknown_freq_df.empty:
        st.write("No unknown RFI frequencies were detected in this observation.")
    else:
        st.dataframe(obs_unknown_freq_df, width="stretch")


if st.session_state["auto_fetch_enabled"]:
    time.sleep(refresh_seconds)
    st.rerun()
