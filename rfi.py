import numpy as np
import matplotlib.pyplot as plt

def process_dynamic_rfi(file_path):
    try:
        # 1. DYNAMIC DATA LOADING
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # We process the first line of the file
        data_line = lines[0].strip().split('\t')
        
        # Metadata extraction
        station_info = data_line[2]
        timestamp = data_line[1]
        f_start = float(data_line[3])
        f_stop = float(data_line[4])
        
        # Power values start from index 11
        power_raw = np.array([float(val) for val in data_line[11:]])
        freqs = np.linspace(f_start, f_stop, len(power_raw))
        
        # 2. ROBUST SIGMA CALCULATION (Using MAD)
        # Median Absolute Deviation is far more resistant to RFI spikes than standard deviation
        median_p = np.median(power_raw)
        mad = np.median(np.abs(power_raw - median_p))
        # 1.4826 is the scaling factor to make MAD equivalent to Standard Deviation
        sigma_robust = 1.4826 * mad 
        
        # 3. MASKING FOR BASELINE FIT
        # We only use "clean" data (below a conservative 2-sigma limit) to calculate the floor
        fit_mask = power_raw < (median_p + 2 * sigma_robust)
        clean_freqs = freqs[fit_mask]
        clean_power = power_raw[fit_mask]
        
        # 4. DYNAMIC BASELINE FITTING
        # Degree 4 is used to follow the broad instrument curve without over-fitting to RFI humps
        poly_coeffs = np.polyfit(clean_freqs, clean_power, 4)
        baseline_model = np.poly1d(poly_coeffs)
        fitted_baseline = baseline_model(freqs)
        
        # 5. DYNAMIC THRESHOLD CALCULATION
        # The threshold now CURVES with the baseline rather than being a flat line
        dynamic_threshold = fitted_baseline + (3 * sigma_robust)
        
        # 6. FINAL RFI IDENTIFICATION
        rfi_indices = np.where(power_raw >= dynamic_threshold)[0]
        
        # 7. DYNAMIC PLOTTING
        plt.figure(figsize=(12, 6))
        # Plot raw data in a light color
        plt.plot(freqs/1e6, power_raw, color='black', alpha=0.7, label='Raw Signal', zorder=1)
        
        # Plot the Dynamic Baseline (Blue)
        plt.plot(freqs/1e6, fitted_baseline, color='blue', lw=2, label='Baseline', zorder=3)
        
        # Plot the Dynamic 3-Sigma Threshold (Green - now a curve!)
        plt.plot(freqs/1e6, dynamic_threshold, color='green', linestyle='--', label='3-Sigma Limit', zorder=3)
        
        # Highlight Detected RFI (Red)
        if len(rfi_indices) > 0:
            plt.scatter(freqs[rfi_indices]/1e6, power_raw[rfi_indices], 
                        color='red', s=15, label=f'Detected RFI ({len(rfi_indices)} pts)', zorder=4)
        
        plt.title(f"RFI Detection: {station_info} at {timestamp}")
        plt.xlabel("Frequency (MHz)")
        plt.ylabel("Power (dB)")
        plt.legend(loc='upper right')
        plt.grid(True, alpha=0.2)
        
        # Adjust Y-axis to focus on the noise floor and spikes
        plt.ylim(np.min(power_raw)-5, np.max(power_raw)+5)
        
        plt.tight_layout()
        plt.show()
        
        print(f"Processing Complete for {timestamp}")
        print(f"Robust Sigma: {sigma_robust:.4f} dB")
        print(f"RFI Points Found: {len(rfi_indices)}")

        return True

    except Exception as e:
        print(f"Error processing file: {e}")
        return False

# Replace with your actual filename
process_dynamic_rfi('01 Jul2025_800000000_1700000000Hz.txt')