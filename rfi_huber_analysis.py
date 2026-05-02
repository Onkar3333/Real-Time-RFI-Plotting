from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from sklearn.linear_model import HuberRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "scikit-learn is required for Huber regression. Install with: pip install scikit-learn"
    ) from exc


HEADER_COLUMNS = 11

BAND_RANGES_MHZ: dict[str, tuple[float, float]] = {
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
    {
        "name": "Private Land Mobile Radio Services",
        "type": "point",
        "min_mhz": 470.0,
        "max_mhz": 470.0,
    },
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
    return pd.to_numeric(row.iloc[HEADER_COLUMNS:], errors="coerce").dropna().to_numpy(dtype=float)


def parse_row_spectrum(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    f_start = float(row.iloc[3])
    f_stop = float(row.iloc[4])
    power = get_power_values(row)
    if power.size < 2:
        raise ValueError("Row has insufficient power samples.")
    freqs_hz = np.linspace(f_start, f_stop, power.size)
    return freqs_hz / 1e6, power


def get_fully_covered_bands(freq_mhz: np.ndarray) -> dict[str, tuple[float, float]]:
    file_min = float(np.min(freq_mhz))
    file_max = float(np.max(freq_mhz))
    covered: dict[str, tuple[float, float]] = {}
    for name, (bmin, bmax) in BAND_RANGES_MHZ.items():
        if file_min <= bmin and file_max >= bmax:
            covered[name] = (bmin, bmax)
    return covered


def select_band(freq_mhz: np.ndarray, band_name: str | None) -> tuple[str, tuple[float, float]]:
    covered = get_fully_covered_bands(freq_mhz)
    if not covered:
        raise ValueError("No fully covered analysis band found for this row.")

    if band_name is None or band_name.lower() == "auto":
        selected = max(covered.items(), key=lambda item: item[1][1] - item[1][0])
        return selected[0], selected[1]

    if band_name not in covered:
        names = ", ".join(sorted(covered.keys()))
        raise ValueError(f"Band '{band_name}' is not fully covered. Available: {names}")

    return band_name, covered[band_name]


def compute_robust_center_sigma(residual: np.ndarray) -> tuple[float, float]:
    center = float(np.median(residual))
    noise_side = residual[residual <= center]
    sigma_source = noise_side if noise_side.size >= 5 else residual
    mad = float(np.median(np.abs(sigma_source - center)))
    sigma = float(1.4826 * mad) if mad > 0 else float(np.std(sigma_source))
    return center, max(sigma, 1e-12)


def fit_huber_baseline(
    freq_mhz: np.ndarray,
    power_db: np.ndarray,
    degree: int,
    epsilon: float,
    alpha: float,
    max_iter: int,
) -> np.ndarray:
    model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(),
        HuberRegressor(epsilon=epsilon, alpha=alpha, max_iter=max_iter),
    )
    x = freq_mhz.reshape(-1, 1)
    model.fit(x, power_db)
    baseline = model.predict(x)
    return np.asarray(baseline, dtype=float)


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
    unique = []
    for m in matches:
        if m in seen:
            continue
        seen.add(m)
        unique.append(m)
    return unique


def analyze_row(
    row: pd.Series,
    band_name: str | None,
    sigma_multiplier: float,
    degree: int,
    epsilon: float,
    alpha: float,
    max_iter: int,
) -> dict[str, Any]:
    freq_mhz, power_db = parse_row_spectrum(row)
    selected_band_name, (band_min, band_max) = select_band(freq_mhz, band_name)

    band_mask = (freq_mhz >= band_min) & (freq_mhz <= band_max)
    freq_mhz = freq_mhz[band_mask]
    power_db = power_db[band_mask]

    if freq_mhz.size < 5:
        raise ValueError("Not enough samples in selected band.")

    baseline = fit_huber_baseline(
        freq_mhz=freq_mhz,
        power_db=power_db,
        degree=degree,
        epsilon=epsilon,
        alpha=alpha,
        max_iter=max_iter,
    )

    residual = power_db - baseline
    center, sigma = compute_robust_center_sigma(residual)
    threshold = baseline + center + sigma_multiplier * sigma

    rfi_idx = np.where(power_db >= threshold)[0].astype(int)

    freq_resolution = float(abs(freq_mhz[1] - freq_mhz[0])) if freq_mhz.size > 1 else 1.0
    tolerance = max(0.75, freq_resolution * 1.5)

    point_rows: list[dict[str, Any]] = []
    known_count = 0
    unknown_count = 0
    known_names = set()

    for idx in rfi_idx:
        f = float(freq_mhz[idx])
        matches = classify_rfi_frequency(f, tolerance)
        is_known = bool(matches)
        if is_known:
            known_count += 1
            for name in matches:
                known_names.add(name)
        else:
            unknown_count += 1

        point_rows.append(
            {
                "Frequency (MHz)": round(f, 4),
                "Power (dB)": round(float(power_db[idx]), 4),
                "RFI Class": "Known RFI" if is_known else "Unknown RFI",
                "RFI Name(s)": ", ".join(matches) if matches else "Unknown RFI",
            }
        )

    total_bw_points = int(freq_mhz.size)
    detected_points = int(rfi_idx.size)

    return {
        "timestamp": f"{str(row.iloc[0]).strip()} {str(row.iloc[1]).strip()}",
        "station": str(row.iloc[2]).strip(),
        "band_name": selected_band_name,
        "band_min": band_min,
        "band_max": band_max,
        "freq_mhz": freq_mhz,
        "power_db": power_db,
        "baseline": baseline,
        "threshold": threshold,
        "rfi_idx": rfi_idx,
        "points_df": pd.DataFrame(point_rows),
        "total_bw_points": total_bw_points,
        "detected_points": detected_points,
        "known_points": known_count,
        "unknown_points": unknown_count,
        "known_pct_bw": (known_count / total_bw_points * 100.0) if total_bw_points > 0 else 0.0,
        "unknown_pct_bw": (unknown_count / total_bw_points * 100.0) if total_bw_points > 0 else 0.0,
        "corrupted_pct_bw": (detected_points / total_bw_points * 100.0) if total_bw_points > 0 else 0.0,
        "known_names": ", ".join(sorted(known_names)) if known_names else "Unknown RFI",
        "sigma": sigma,
    }


def plot_analysis(result: dict[str, Any], show_threshold: bool = True) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 5))
    freq = np.asarray(result["freq_mhz"], dtype=float)
    power = np.asarray(result["power_db"], dtype=float)
    baseline = np.asarray(result["baseline"], dtype=float)
    threshold = np.asarray(result["threshold"], dtype=float)
    rfi_idx = np.asarray(result["rfi_idx"], dtype=int)

    ax.plot(freq, power, color="#0B6E4F", lw=1.5, label="Observed Signal")
    ax.plot(freq, baseline, color="#1F3A93", lw=1.9, label="Baseline (Huber Regression)")

    if show_threshold and threshold.size == freq.size:
        ax.plot(freq, threshold, color="#7D3C98", lw=1.5, ls=":", label="Strong Threshold")

    if rfi_idx.size > 0:
        points_df = result["points_df"]
        known_mask = points_df["RFI Class"].to_numpy() == "Known RFI"
        unknown_mask = ~known_mask
        idx = rfi_idx

        if np.any(known_mask):
            ax.scatter(
                freq[idx[known_mask]],
                power[idx[known_mask]],
                color="#D62728",
                s=20,
                marker="x",
                label=f"Known RFI ({int(np.sum(known_mask))})",
            )
        if np.any(unknown_mask):
            ax.scatter(
                freq[idx[unknown_mask]],
                power[idx[unknown_mask]],
                color="#FF8C00",
                s=20,
                marker="x",
                label=f"Unknown RFI ({int(np.sum(unknown_mask))})",
            )

    ax.set_title(
        f"Huber RFI Analysis | {result['station']} | {result['timestamp']} | "
        f"{result['band_name']} ({result['band_min']:.1f}-{result['band_max']:.1f} MHz)"
    )
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Power (dB)")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="RFI analysis on txt capture using Huber regression baseline")
    parser.add_argument("input_file", type=Path, nargs="?", default=None, help="Path to tab-separated txt file")
    parser.add_argument("--row-index", type=int, default=-1, help="Row index to analyze (default: last row)")
    parser.add_argument("--band", type=str, default="auto", help="Band name (Band-2/Band-3/Band-4/Band-5) or auto")
    parser.add_argument("--sigma", type=float, default=3.0, help="Strong threshold sigma multiplier")
    parser.add_argument("--degree", type=int, default=4, help="Polynomial degree for Huber regression features")
    parser.add_argument("--epsilon", type=float, default=1.35, help="Huber epsilon")
    parser.add_argument("--alpha", type=float, default=0.0001, help="Huber alpha regularization")
    parser.add_argument("--max-iter", type=int, default=800, help="Huber max iterations")
    parser.add_argument("--no-threshold", action="store_true", help="Hide threshold line in plot")
    parser.add_argument("--save-plot", type=Path, default=None, help="Save plot image path (png/jpg)")
    parser.add_argument("--save-points", type=Path, default=None, help="Save detected RFI points as CSV")
    args = parser.parse_args()

    input_file = args.input_file
    if input_file is None:
        txt_files = sorted(Path.cwd().glob("*.txt"))
        if not txt_files:
            raise FileNotFoundError("No .txt files found in current directory. Pass input_file explicitly.")

        print("Select input file:")
        for idx, path in enumerate(txt_files, start=1):
            print(f"  {idx}. {path.name}")

        choice_text = input("Enter file number: ").strip()
        if not choice_text.isdigit():
            raise ValueError("Invalid selection. Please enter a numeric file index.")

        choice = int(choice_text)
        if choice < 1 or choice > len(txt_files):
            raise ValueError(f"Selection out of range. Choose 1 to {len(txt_files)}.")
        input_file = txt_files[choice - 1]

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    df = pd.read_csv(input_file, sep="\t", header=None)
    if df.empty:
        raise ValueError("Input file is empty.")

    row_index = args.row_index
    if row_index < 0:
        row_index = len(df) + row_index
    if row_index < 0 or row_index >= len(df):
        raise IndexError(f"row-index out of range. Valid range: 0 to {len(df)-1}")

    row = df.iloc[row_index]

    result = analyze_row(
        row=row,
        band_name=args.band,
        sigma_multiplier=float(args.sigma),
        degree=int(args.degree),
        epsilon=float(args.epsilon),
        alpha=float(args.alpha),
        max_iter=int(args.max_iter),
    )

    print("---- Huber RFI Summary ----")
    print(f"Input file: {input_file.name}")
    print(f"Station: {result['station']}")
    print(f"Timestamp: {result['timestamp']}")
    print(f"Band: {result['band_name']} ({result['band_min']:.1f}-{result['band_max']:.1f} MHz)")
    print(f"Bandwidth points: {result['total_bw_points']}")
    print(f"Detected RFI points: {result['detected_points']}")
    print(f"Known points: {result['known_points']} ({result['known_pct_bw']:.2f}% of bandwidth)")
    print(f"Unknown points: {result['unknown_points']} ({result['unknown_pct_bw']:.2f}% of bandwidth)")
    print(f"Corrupted % (points): {result['corrupted_pct_bw']:.2f}%")
    print(f"Robust sigma: {result['sigma']:.5f}")
    print(f"Known names: {result['known_names']}")

    if args.save_points is not None:
        result["points_df"].to_csv(args.save_points, index=False)
        print(f"Saved points CSV: {args.save_points}")

    fig = plot_analysis(result, show_threshold=not args.no_threshold)

    if args.save_plot is not None:
        fig.savefig(args.save_plot, dpi=150)
        print(f"Saved plot: {args.save_plot}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
