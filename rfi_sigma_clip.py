import numpy as np
import matplotlib.pyplot as plt


def iterative_sigma_clip(power_raw, clip_sigma=3.0, max_iterations=5, convergence_tol=1e-3):
    mask = np.ones_like(power_raw, dtype=bool)
    previous_sigma = None

    for iteration in range(max_iterations):
        clean_data = power_raw[mask]
        if clean_data.size < 2:
            break

        mean_val = float(np.mean(clean_data))
        sigma_val = float(np.std(clean_data))
        if sigma_val == 0:
            break

        new_mask = power_raw <= (mean_val + clip_sigma * sigma_val)

        if previous_sigma is not None and abs(sigma_val - previous_sigma) < convergence_tol:
            mask = new_mask
            break

        if np.array_equal(new_mask, mask):
            mask = new_mask
            break

        mask = new_mask
        previous_sigma = sigma_val

    clean_data = power_raw[mask]
    if clean_data.size < 2:
        final_mean = float(np.mean(power_raw))
        final_sigma = float(np.std(power_raw))
    else:
        final_mean = float(np.mean(clean_data))
        final_sigma = float(np.std(clean_data))

    return {
        "clean_mask": mask,
        "robust_mean": final_mean,
        "robust_sigma": final_sigma,
    }


def process_sigma_clipped_rfi_analysis(
    file_path,
    clip_sigma=3.0,
    detection_sigma=3.0,
    max_iterations=5,
    poly_degree=4,
):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        print(f"File Load Successful. Processing {len(lines)} data entries...")

        for line in lines:
            data_line = line.strip().split("\t")
            if len(data_line) < 12:
                continue

            timestamp = data_line[1]
            station_info = data_line[2]
            f_start = float(data_line[3])
            f_stop = float(data_line[4])

            power_raw = np.array([float(val) for val in data_line[11:]], dtype=float)
            freqs = np.linspace(f_start, f_stop, len(power_raw))

            sigma_clip_result = iterative_sigma_clip(
                power_raw,
                clip_sigma=clip_sigma,
                max_iterations=max_iterations,
            )

            clean_mask = sigma_clip_result["clean_mask"]
            robust_mean = sigma_clip_result["robust_mean"]
            robust_sigma = sigma_clip_result["robust_sigma"]

            if np.count_nonzero(clean_mask) <= poly_degree:
                clean_mask = np.ones_like(power_raw, dtype=bool)

            poly_coeffs = np.polyfit(freqs[clean_mask], power_raw[clean_mask], poly_degree)
            baseline = np.poly1d(poly_coeffs)(freqs)

            residuals = power_raw - baseline
            rms_value = float(np.sqrt(np.mean(residuals**2)))

            detection_threshold = baseline + (detection_sigma * robust_sigma)
            rfi_indices = np.where(power_raw >= detection_threshold)[0]

            plt.figure(figsize=(12, 6))
            plt.plot(freqs / 1e6, power_raw, color="black", alpha=0.55, label="Observed Signal")
            plt.plot(freqs / 1e6, baseline, color="blue", lw=1.5, label="Modeled Baseline")
            plt.plot(
                freqs / 1e6,
                detection_threshold,
                color="green",
                ls="--",
                lw=1.1,
                label=f"{detection_sigma:.1f} sigma Detection Limit",
            )

            if len(rfi_indices) > 0:
                plt.scatter(
                    freqs[rfi_indices] / 1e6,
                    power_raw[rfi_indices],
                    color="red",
                    s=14,
                    marker="x",
                    label=f"Identified RFI ({len(rfi_indices)} pts)",
                )

            plt.title(f"Sigma-Clipped RFI Analysis: {station_info} | {timestamp}")
            plt.xlabel("Frequency (MHz)")
            plt.ylabel("Power Spectral Density (dB)")
            plt.grid(True, linestyle=":", alpha=0.4)
            plt.legend(loc="upper right")
            plt.ylim(np.min(power_raw) - 5, np.max(power_raw) + 10)
            plt.tight_layout()
            plt.show()
            plt.close()

            print(f"\n[STATISTICS REPORT: {station_info} | {timestamp}]")
            print(f"Sigma-Clip Mean:                 {robust_mean:.4f} dB")
            print(f"Robust Sigma (Clipped):          {robust_sigma:.4f} dB")
            print(f"Root Mean Square (RMS) Residual: {rms_value:.4f} dB")
            print(f"Clip Sigma Used:                 {clip_sigma:.1f}")
            print(f"Detection Sigma Used:            {detection_sigma:.1f}")
            print(f"Total RFI Points Flagged:        {len(rfi_indices)}")
            print("-" * 50)

        return True

    except Exception as e:
        print(f"System Error: {e}")
        return False


if __name__ == "__main__":
    process_sigma_clipped_rfi_analysis("01 Jul2025_800000000_1700000000Hz.txt")
