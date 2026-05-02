# ORBIT-RFI: Real-Time Radio Frequency Interference Detection & Analysis System

## 📋 Overview

**ORBIT-RFI** is a comprehensive real-time RFI (Radio Frequency Interference) detection, classification, and analysis system for radio astronomy observatories. The system detects interference patterns across multiple frequency bands and antenna stations, classifies them as known or unknown sources, applies advanced signal processing algorithms for robustness, and provides visualization dashboards for operational decision support.

**System Version**: 0.1  
**Python Version**: 3.12+  
**Last Updated**: May 2026

---

## 📁 Project Structure

```
Real Time RFI Plotting/
│
├── fetch_live6.py                      ⭐ Live real-time RFI monitoring & fetching
├── rfi_dashboard_interface.py          ⭐ File-based RFI analysis with visualizations
├── rfi_time_power_interface.py         ⭐ Time-series power analysis at specific frequencies
├── rfi_huber_analysis.py               ⭐ Huber regression baseline analyzer (CLI)
├── rfi_huber_ui.py                     ⭐ Huber analyzer with Streamlit UI
│
├── fetch_live.py                       Legacy live fetch interface
├── rfi.py                              Legacy RFI analysis script
├── rfi_sigma_clip.py                   Sigma-clipping baseline method
├── rf_dashboard.py                     Legacy dashboard script
│
├── rfi.ipynb                           Jupyter notebook for RFI analysis exploration
├── txt_plots.ipynb                     Notebook for text file plotting
│
├── *.txt                               Captured RFI data files (various dates & bands)
├── live_capture_20260326.txt           Sample live capture data
│
├── antenna_plots/                      Directory for saved antenna plot visualizations
├── .streamlit/config.toml              Streamlit server configuration
├── .venv/                              Python virtual environment
│
└── README.md                           This file

```

---

## 🎯 Quick Start

### 1. Environment Setup
```bash
cd "d:\Real Time RFI Plotting"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Live RFI Monitoring
```bash
streamlit run fetch_live6.py
```
- Real-time spectrum streaming from antenna array
- Live RFI detection and classification
- Per-station and whole-observation statistics

### 3. Analyze Uploaded Files
```bash
streamlit run rfi_dashboard_interface.py
```
- Upload `.txt` spectrum files
- Per-row and whole-file RFI analysis
- Frequency-domain visualization

### 4. Time-Series Power Analysis
```bash
streamlit run rfi_time_power_interface.py
```
- Analyze power variation over time at a specific frequency
- Detect transient RFI bursts
- Gaussian curve fitting for spike analysis

### 5. Huber Regression Analysis
```bash
# Interactive CLI version
python rfi_huber_analysis.py

# Direct file analysis
python rfi_huber_analysis.py "data.txt" --sigma 3.5 --save-plot plot.png

# Streamlit UI version
streamlit run rfi_huber_ui.py
```

---

## 📄 File Descriptions & Methods

### ⭐ **fetch_live6.py** — Live Real-Time RFI Monitor
**Purpose**: Stream live spectrum data from antenna array, detect RFI in real-time, and store observations.

**Key Methods**:

| Method | Description |
|--------|-------------|
| `init_state()` | Initialize Streamlit session state variables |
| `split_live_line(line)` | Parse tab-delimited spectrum row into fields |
| `parse_capture_line(line)` | Convert raw line into structured observation record |
| `get_power_values(row)` | Extract power samples from row starting at column 11 |
| `rolling_median_baseline(power_values, window_size)` | Compute lower-envelope baseline using rolling quantile |
| `rolling_lower_envelope_baseline()` | Iterative baseline fitting with outlier masking |
| `compute_robust_residual_sigma(residual)` | Noise estimation using Median Absolute Deviation (MAD) |
| `classify_record_rfi(power_values, sigma_multiplier, ...)` | Per-spectrum RFI detection returning known/unknown percentages |
| `classify_rfi_frequency(freq_mhz, tolerance_mhz)` | Match detected frequency against RFI catalog |
| `build_observation_summary(records, band_info)` | Aggregate statistics across observation |
| `plot_live_spectrum(freqs, power, baseline, thresholds, ...)` | Render spectrum plot with detections |
| `fetch_live_data()` | HTTP GET request to remote antenna endpoint |
| `save_observation_file(records, band_info)` | Save observation as timestamped CSV/TXT file |

**Key Features**:
- 🔴 **Live streaming** from remote antenna array
- 🎛️ **Adjustable sigma multiplier** (2.0–6.0) for detection sensitivity
- 📊 **Per-station statistics** with known/unknown RFI breakdown
- 🔍 **Unknown frequency discovery** and tracking
- 💾 **Session persistence** across browser refreshes
- 📈 **Multi-channel support** with per-channel metrics
- ⏱️ **Observation grouping** by date and frequency range

**Configuration Parameters**:
```python
HEADER_COLUMNS = 11                    # First 11 columns are metadata
DEFAULT_ANTENNAS = ["C03", "C12", ...]  # 26 antenna array
DEFAULT_CHANNELS = ["CH1", "CH2"]
BAND_RANGES_MHZ = {
    "Band-2": (120.0, 250.0),
    "Band-3": (250.0, 500.0),
    "Band-4": (550.0, 850.0),
    "Band-5": (1000.0, 1460.0),
}
```

---

### ⭐ **rfi_dashboard_interface.py** — File-Based RFI Analysis Dashboard
**Purpose**: Upload and analyze `.txt` spectrum files with detailed per-band and per-row statistics.

**Key Methods**:

| Method | Description |
|--------|-------------|
| `get_power_values(row)` | Extract power array from row data |
| `get_available_bands(f_start_hz, f_stop_hz)` | Find bands with full coverage in file |
| `classify_rfi_frequency(freq_mhz, tolerance_mhz)` | RFI catalog matching with adaptive tolerance |
| `format_rfi_names(matches)` | Format RFI labels for display |
| `infer_baseline_window(power_values)` | Auto-compute rolling window size (~8% of spectrum) |
| `rolling_lower_envelope_baseline(power_values, window_size)` | Lower-quantile baseline with iterative refinement |
| `compute_robust_residual_sigma(residual)` | MAD-based noise floor estimation |
| `compute_rfi_analysis(power_values, sigma_multiplier, poly_degree)` | Single-row detection and classification |
| `analyze_file_rfi_summary(df, band_info, sigma_multiplier)` | Whole-file aggregation |
| `build_rfi_point_records(detection_results, freqs, timestamps)` | Per-spike classification records |
| `build_plot(freqs, power, baseline, thresholds, rfi_points, ...)` | Matplotlib visualization |
| `build_observation_summary(records, band_info)` | Aggregate metrics for observation |

**Key Features**:
- 📤 **File upload widget** for `.txt` spectrum data
- 📊 **Per-row analysis** with detection tables
- 📈 **Whole-file statistics** and RFI breakdowns
- 🔍 **Known vs Unknown classification** with tolerance matching
- 💡 **Flexible baseline methods** (lower-envelope, polynomial, Huber)
- 🎨 **Interactive visualizations** with customizable parameters
- 📋 **Per-RFI presence tracking** across rows

**Configuration**:
- `sigma_multiplier` slider: 2.0–6.0 (default 3.0)
- `poly_degree` slider: 1–6 (default 4)
- Band selection: Automatic or manual
- Detection mode: Residual or Robust Sigma

---

### ⭐ **rfi_time_power_interface.py** — Time-Series Power Analysis
**Purpose**: Visualize and analyze power variation over time at a selected frequency.

**Key Methods**:

| Method | Description |
|--------|-------------|
| `load_and_parse_file(file)` | Read spectrum rows and extract power at target frequency |
| `build_time_power_series(df, target_freq_mhz, band_info)` | Interpolate power values across all timestamps |
| `rolling_median_baseline(power_values, window_size)` | Time-domain baseline for power series |
| `compute_robust_residual_sigma(residual)` | MAD-based noise estimation on time series |
| `detect_sigma_spikes(power, baseline, sigma, strong_k, weak_k)` | Dual-threshold spike detection |
| `estimate_local_gaussian_fit(power, idx, window)` | Fit Gaussian to spike region |
| `apply_weak_temporal_persistence(weak_indices, history_rows, tolerance)` | Filter weak spikes by recurrence |
| `compute_channel_rfi_summary(detection_records, band_info)` | Rank channels/antennas by RFI density |

**Key Features**:
- 📊 **Time vs Power plot** at selected frequency
- 🔴 **Strong and weak spike detection** with dual thresholds
- 📈 **Gaussian curve fitting** for transient characterization
- ⏱️ **Temporal persistence filtering** to reject one-off noise
- 📋 **Detection table** with timestamps, power, and RFI classification
- 🔍 **Unknown frequency discovery** across time
- 📊 **Per-antenna RFI ranking** by density

**Parameters**:
- `sigma_multiplier`: Spike sensitivity (2.0–6.0)
- `weak_persistence_hits`: Min recurrence threshold (1–4)
- Frequency selection within band

---

### ⭐ **rfi_huber_analysis.py** — Huber Regression Baseline (CLI)
**Purpose**: Robust RFI analysis using Huber regression, resistant to large outliers.

**Key Methods**:

| Method | Description |
|--------|-------------|
| `get_power_values(row)` | Extract power samples |
| `parse_row_spectrum(row)` | Parse frequency and power from row |
| `get_fully_covered_bands(freq_mhz)` | Find fully-covered analysis bands |
| `select_band(freq_mhz, band_name)` | Choose band (auto or manual) |
| `compute_robust_center_sigma(residual)` | MAD-based noise and center |
| `fit_huber_baseline(freq_mhz, power_values, ...)` | Fit Huber regression polynomial baseline |
| `detect_rfi_from_residuals(residual, center, sigma, strong_k, weak_k)` | Threshold detection on residuals |
| `classify_detection_points(detections, freq_mhz)` | Assign RFI labels to detections |
| `main()` | CLI entry point with argument parsing |

**Key Features**:
- 💪 **Huber regression** for robust baseline fitting (outlier-resistant)
- 🔬 **Scikit-learn pipeline** with polynomial features and standardization
- 📊 **Customizable parameters** via CLI arguments
- 📁 **Optional CSV/PNG export**
- 🎯 **Precise RFI detection** with classification

**Usage**:
```bash
# Interactive mode
python rfi_huber_analysis.py

# Direct analysis
python rfi_huber_analysis.py "file.txt" --sigma 3.0 --huber-alpha 0.0001

# With exports
python rfi_huber_analysis.py "file.txt" --save-plot plot.png --save-points points.csv
```

**CLI Arguments**:
- `filename`: Path to `.txt` file (optional, interactive if omitted)
- `--sigma`: Detection sigma multiplier (default 3.0)
- `--huber-alpha`: Huber loss transition (default 0.0001)
- `--huber-epsilon`: Robustness parameter (default 1.35)
- `--poly-degree`: Polynomial degree (default 2)
- `--save-plot`: Export plot to PNG
- `--save-points`: Export detections to CSV

---

### ⭐ **rfi_huber_ui.py** — Huber Analyzer with Streamlit UI
**Purpose**: User-friendly Streamlit interface for Huber-based RFI analysis.

**Key Features**:
- 📤 **File upload widget**
- 🎛️ **Interactive parameter controls** for all Huber settings
- 📊 **Real-time plot rendering**
- 📥 **CSV download** for results
- 📈 **Metrics display** (detection count, RFI percentages)
- 🎨 **Professional visualization**

**Usage**:
```bash
streamlit run rfi_huber_ui.py
```

---

### Other Files

| File | Purpose |
|------|---------|
| `fetch_live.py` | Legacy live fetch (see `fetch_live6.py` for current version) |
| `rfi.py` | Legacy RFI analysis script |
| `rfi_sigma_clip.py` | Alternative baseline using sigma clipping |
| `rf_dashboard.py` | Legacy dashboard implementation |
| `rfi.ipynb` | Jupyter notebook for exploratory analysis |
| `txt_plots.ipynb` | Notebook for plotting `.txt` data files |

---

## 🔬 Core Detection Algorithms & Methods

### 1. **Baseline Estimation: Lower-Envelope Robust Fit**

**Problem**: Must represent typical non-RFI power without following large RFI humps.

**Solution**: Rolling lower-quantile baseline with iterative outlier suppression.

**Algorithm**:
```
1. Initial baseline = rolling quantile at q=0.35 over window W
   B(i) = Q_0.35({P_j: j in [i-W/2, i+W/2]})

2. Compute residuals: R(i) = P(i) - B(i)

3. Detect high-residual outliers (RFI spikes)
   Spikes = {i: R(i) > threshold}

4. Mask/replace spikes and refit baseline

5. Repeat steps 2-4 until convergence or max iterations

6. Apply edge guards:
   - Left edge floor: baseline cannot drop below left-region average
   - Right edge ceiling: baseline capped at right-region average
```

**Why it works**:
- Lower quantile naturally stays **below** RFI humps (not affected by high peaks)
- Iterative masking **progressively removes** hump influence
- Edge guards prevent **undershooting/overshoot** at boundaries
- Adaptive window size (~8% spectrum length) balances detail and smoothness

**Mathematical Foundation**:
$$B_i^{(q)} = Q_q\left(\{P_j: j \in \mathcal{W}_i\}\right)$$
where $q = 0.35$, $\mathcal{W}_i$ is rolling window centered at $i$

---

### 2. **Robust Residual Sigma: Noise Floor Estimation**

**Problem**: Standard deviation inflated by large RFI spikes when estimating noise floor.

**Solution**: Median Absolute Deviation (MAD) with iterative high-side clipping.

**Algorithm**:
```
1. Compute center (median): c = median(Residuals)

2. Extract noise floor side: noise = {r: r ≤ c}

3. Compute MAD:
   MAD = median(|noise - c|)

4. Robust sigma:
   σ_robust = 1.4826 × MAD
   (1.4826 scaling factor normalizes to standard deviation)

5. Iteratively clip high outliers and recompute until stable
```

**Why it works**:
- **Median is robust**: Not affected by large RFI spikes
- **MAD equally robust**: Quartile-based deviation measure
- **Noise-side only**: Uses only negative residuals (below baseline)
- **Scaling factor**: 1.4826 converts to standard deviation equivalent for normal distribution

**Mathematical Foundation**:
$$\sigma_r = 1.4826 \times \text{MAD}(r_{noise})$$
where $r_{noise} = \{r_i: r_i \leq c_r\}$, $c_r = \text{median}(r)$

---

### 3. **Dual-Threshold Detection: Strong + Weak Spikes**

**Problem**: Single threshold cannot balance sensitivity to weak RFI and false alarm rate.

**Solution**: Two thresholds with weak-spike persistence filtering.

**Algorithm**:
```
Strong Threshold:
   T_strong = Baseline + Center + k_strong × σ_robust
   where k_strong = 3.0 (high confidence, always kept)

Weak Threshold:
   T_weak = Baseline + Center + k_weak × σ_robust
   where k_weak = 1.5 (lower confidence, filtered)

Detection Rules:
   IF Power ≥ T_strong → Strong RFI (always accepted)
   ELIF T_weak ≤ Power < T_strong → Weak RFI candidate
        (checked against persistence filter)
```

**Weak Persistence Filter**:
```
For each weak candidate at frequency f_target and time t:
   - Look back N recent timestamps
   - Search for any detection within Δf_tolerance of f_target
   - IF found in ≥ min_hits recent rows → ACCEPT weak spike
   ELSE → REJECT as noise
```

**Why it works**:
- **Strong detections**: High SNR, kept unconditionally
- **Weak detections**: Near noise floor, verified by **repetition**
- **Adaptive thresholds**: Scale with local noise (residual sigma)
- **Temporal filtering**: Real RFI recurs; one-off noise does not

**Mathematical Foundation**:
$$T_i^{(s)} = B_i + c_r + k_s \sigma_r, \quad k_s = 3.0$$
$$T_i^{(w)} = B_i + c_r + k_w \sigma_r, \quad k_w = 1.5$$

---

### 4. **RFI Classification: Known vs Unknown**

**Problem**: How to distinguish known services (e.g., GPS, GSM, ATC) from novel/unknown interference?

**Solution**: Frequency-tolerance matching against RFI catalog.

**Algorithm**:
```
For each detected bin at frequency f_detected:

1. Compute adaptive tolerance:
   Δf_tolerance = max(0.75 MHz, 1.5 × δf_bin)
   (finer resolution → tighter tolerance)

2. Check all RFI_CATALOG entries:
   FOR each catalog entry (name, type, min_mhz, max_mhz):
       IF type == "point":
           IF |f_detected - entry.min_mhz| ≤ Δf_tolerance:
               → MATCH (Known RFI)
       ELIF type == "range":
           IF (entry.min_mhz - Δf_tolerance) ≤ f_detected ≤ (entry.max_mhz + Δf_tolerance):
               → MATCH (Known RFI)

3. IF no matches found → Unknown RFI
```

**RFI Catalog (Example)**:
```python
[
    {"name": "Police Wireless", "type": "point", "min_mhz": 163.0, "max_mhz": 163.0},
    {"name": "ATC", "type": "range", "min_mhz": 118.0, "max_mhz": 136.0},
    {"name": "GPS Satellite", "type": "range", "min_mhz": 1190.0, "max_mhz": 1320.0},
    {"name": "900 MHz GSM", "type": "range", "min_mhz": 890.0, "max_mhz": 960.0},
    ...
]
```

**Why adaptive tolerance**:
- **Coarse bins** (low resolution): Need loose tolerance to match same service
- **Fine bins** (high resolution): Can afford tight tolerance
- **Prevents false positives** from quantization/rounding artifacts

**Mathematical Foundation**:
$$\Delta f_{tol} = \max(0.75,\, 1.5 \times \delta f_{bin}) \text{ MHz}$$

---

### 5. **Temporal Persistence Filtering for Weak RFI**

**Problem**: Weak spikes near noise floor might be random noise, not real interference.

**Solution**: Accept weak spike only if repeated in recent time window.

**Algorithm**:
```
For each weak candidate at frequency f and time t:

   1. Query recent history (last 3 timestamps, ~15 seconds)
   
   2. Search for RFI at same frequency f ± Δf_tolerance
   
   3. Count hits in history
   
   4. Decision:
      IF hits ≥ min_persistence_hits → ACCEPT weak spike
      ELSE → REJECT as noise

Example (min_hits = 2):
   Row 1 (t=-10s): 824.5 MHz → detected (history start)
   Row 2 (t=-5s):  824.3 MHz → detected ✓ match (count=2)
   Row 3 (t=0s):   824.5 MHz → weak candidate ✓ persistence OK → KEEP
   
   vs
   
   Row 1: 824.5 MHz → detected
   Row 2: 825.0 MHz → no match
   Row 3: 824.5 MHz → weak candidate (count=1) → REJECT
```

**Why it helps**:
- **Real interference** recurs on seconds timescale
- **One-off noise** does not repeat in consecutive rows
- **Massively reduces false positives** in weak detection tier
- **Adaptive to observation conditions** (recurrence is local property)

---

### 6. **Spectral Statistics: Bandwidth-Based Metrics**

**Problem**: Percentages inflate if denominator only includes detected points (misses quiet spectrum).

**Solution**: Use total bandwidth points as denominator.

**Formulas**:
```
Corrupted % (Spectral Occupancy):
   = (Number of detected RFI points / Total bandwidth points) × 100

Known % (Bandwidth):
   = (Number of Known RFI points / Total bandwidth points) × 100

Unknown % (Bandwidth):
   = (Number of Unknown RFI points / Total bandwidth points) × 100

Time Presence % (Temporal):
   = (Number of rows with RFI / Total rows) × 100
```

**Why this matters**:
- **Spectral occupancy** quantifies spectrum corruption severity
- **Temporal presence** shows persistence across observation
- **Per-RFI breakdown** identifies dominant culprits
- **Not inflated** by detection count (reflects true impact)

**Mathematical Foundation**:
$$\text{Corrupted} = 100 \times \frac{N_{det}}{N_{bw}}$$
$$\text{Known} = 100 \times \frac{N_K}{N_{bw}}, \quad \text{Unknown} = 100 \times \frac{N_U}{N_{bw}}$$
$$\text{Presence} = 100 \times \frac{\#\text{rows\_w\_RFI}}{\#\text{total\_rows}}$$

---

## 📊 Data Formats & Schema

### Input: `.txt` Spectrum File Format
Tab-separated rows with header columns + power values:

```
Date        Time     Station  F_Start_Hz   F_Stop_Hz   Pol  CH  TSys  Gain  TInt  Status  Power_Bin_1  Power_Bin_2  ...  Power_Bin_N
26/03/2026  14:30:00 C03      175000000   575000000   X    1   25    32    1.0  OK      10.2        11.5        ...  9.8
26/03/2026  14:30:01 C03      175000000   575000000   X    1   25    32    1.0  OK      10.1        11.4        ...  9.9
...
```

### Unified Event Record (Internal Schema)

| Field | Type | Example | Description |
|-------|------|---------|-------------|
| `event_id` | UUID | `abc-123-def` | Unique identifier per detection |
| `timestamp_utc` | datetime | `2026-03-26 14:30:00` | UTC time of measurement |
| `station_id` | str | `C03` | Antenna station ID |
| `channel_id` | str | `CH1` | Channel name |
| `band_name` | str | `Band-3` | Frequency band label |
| `freq_mhz` | float | `245.5` | Detected frequency in MHz |
| `power_db` | float | `25.3` | Measured power in dB |
| `baseline_db` | float | `18.2` | Fitted baseline in dB |
| `strong_threshold_db` | float | `21.5` | Strong RFI threshold |
| `weak_threshold_db` | float | `19.8` | Weak RFI threshold |
| `residual_db` | float | `7.1` | Power - Baseline |
| `robust_sigma_db` | float | `2.1` | Noise floor sigma |
| `is_rfi` | bool | `True` | Detected as RFI |
| `spike_strength_class` | str | `Strong` | Strong/Weak/None |
| `known_unknown_class` | str | `Known` | Known/Unknown |
| `known_labels` | list | `["GPS", "Jio 5G"]` | Matched RFI names |
| `detection_probability` | float | `0.95` | Confidence 0–1 |
| `uncertainty_score` | float | `0.08` | Confidence margin |
| `source_mode` | str | `file` | live/file origin |
| `model_version` | str | `v0.1-huber` | Pipeline version |

---

## 🛠️ Configuration & Setup

### 1. Python Environment
```bash
# Create virtual environment
python -m venv .venv

# Activate
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Required Packages
```
streamlit>=1.30.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
scipy>=1.10.0
scikit-learn>=1.3.0
requests>=2.31.0
```

### 3. Streamlit Configuration
Edit `.streamlit/config.toml`:
```toml
[server]
maxUploadSize = 2048  # Max upload 2 GB
headless = true       # Server mode
port = 8501           # Web port

[logger]
level = "info"

[client]
showErrorDetails = true
```

### 4. Antenna Array Configuration
Edit antenna list in `fetch_live6.py`:
```python
DEFAULT_ANTENNAS = [
    # Central Square (14 antennas)
    "C00", "C01", "C02", "C03", "C04", "C05", "C06", 
    "C08", "C09", "C10", "C11", "C12", "C13", "C14",
    # East Arm (6)
    "E01", "E02", "E03", "E04", "E05", "E06",
    # West Arm (6)
    "W01", "W02", "W03", "W04", "W05", "W06",
    # South Arm (6)
    "S01", "S02", "S03", "S04", "S05", "S06",
]

DEFAULT_CHANNELS = ["CH1", "CH2"]  # Dual-channel setup
```

### 5. Frequency Bands
Pre-configured bands in all files:
```python
BAND_RANGES_MHZ = {
    "Band-2": (120.0, 250.0),      # VHF
    "Band-3": (250.0, 500.0),      # UHF
    "Band-4": (550.0, 850.0),      # L-band lower
    "Band-5": (1000.0, 1460.0),    # L-band upper
}
```

### 6. RFI Catalog
Editable catalog in all files:
```python
RFI_CATALOG = [
    {"name": "Police Wireless", "type": "point", "min_mhz": 163.0, "max_mhz": 163.0},
    {"name": "ATC", "type": "range", "min_mhz": 118.0, "max_mhz": 136.0},
    {"name": "GPS Satellite", "type": "range", "min_mhz": 1190.0, "max_mhz": 1320.0},
    {"name": "900 MHz GSM", "type": "range", "min_mhz": 890.0, "max_mhz": 960.0},
    # ... add more as needed
]
```

---

## 📈 Usage Examples

### Example 1: Real-Time Monitoring
```bash
$ streamlit run fetch_live6.py
```
- Opens at `localhost:8501`
- Select antennas: C03, C12, E01
- Select channels: CH1
- Set sigma multiplier: 3.5
- Enable auto-fetch
- Watch real-time RFI detections

### Example 2: File Analysis
```bash
$ streamlit run rfi_dashboard_interface.py
```
- Upload file: `26 Mar2026_175000000_575000000Hz.txt`
- Band: Auto-select or Band-3
- Select antenna: C03, Channel: CH1
- Row: First row
- Sigma: 3.0, Poly degree: 4
- View RFI breakdown

### Example 3: Time-Series Analysis
```bash
$ streamlit run rfi_time_power_interface.py
```
- Upload: `26 Mar2026_175000000_575000000Hz.txt`
- Select antenna: C03, Channel: CH1
- Frequency: 245.5 MHz
- Sigma: 3.0, Weak hits: 2
- View power vs time with spike markers

### Example 4: Huber Regression (CLI)
```bash
$ python rfi_huber_analysis.py "26 Mar2026_175000000_575000000Hz.txt" \
    --sigma 3.5 --poly-degree 2 \
    --save-plot huber_baseline.png \
    --save-points detections.csv
```

### Example 5: Huber UI
```bash
$ streamlit run rfi_huber_ui.py
```
- Upload file
- Adjust Huber parameters
- Download CSV results

---

## 🔍 Troubleshooting

| Issue | Cause | Solution |
|-------|-------|----------|
| Baseline too high on RFI bumps | Quantile too high | Reduce q to 0.25, increase iterations |
| Baseline undershoots at band edge | Edge padding insufficient | Adjust edge floor/ceiling offset |
| Too many false weak detections | Threshold too low | Increase `min_weak_persistence_hits` |
| Known RFI not matching | Tolerance too tight | Increase tolerance, check catalog |
| Streamlit upload frozen | File too large | Increase `maxUploadSize` in config |
| Slow processing | Inefficient baseline | Optimize rolling window calculation |
| Import errors | Missing packages | Run `pip install -r requirements.txt` |

---

## 🚀 Future Roadmap (ORBIT-RFI Full System)

### Phase 1: Multi-Station Fusion
- Combine detections from multiple antenna stations
- Compute spatial consensus scores
- Reduce false positives via agreement

### Phase 2: Uncertainty Quantification
- Bootstrap confidence intervals
- Bayesian posterior variance
- High/Medium/Low confidence tiers

### Phase 3: Unknown RFI Clustering
- Extract detection features (bandwidth, duration, shape)
- Cluster into Unknown Type-A, B, C families
- Track recurrence per cluster type

### Phase 4: RFI Forecasting
- Time-series models (ARIMA, LSTM)
- Predict 5–30 minute RFI risk
- Recommend safe observing windows

### Phase 5: Science Impact Scoring
- Convert occupancy → usable bandwidth
- Frequency-weighted impact metrics
- Operational scheduling recommendations

### Phase 6: Benchmark Dataset & Publication
- Freeze dataset across multiple days
- Ablation studies (with/without persistence, fusion, etc.)
- Precision/Recall/F1 tables per method

### Phase 7: Full Demo System
- 3D heatmap (time × frequency × station)
- Live risk forecast panel
- Unknown-type tracker
- Replay mode and PDF/CSV exports

---

## 💡 Development Guidelines

### Adding a New Baseline Method
1. Define function: `def new_baseline(power_values, **kwargs) -> np.ndarray`
2. Return array same shape as input
3. Integrate into `classify_record_rfi()` as conditional
4. Add UI parameter (slider/radio)

### Extending RFI Catalog
Edit `RFI_CATALOG` in file:
```python
{"name": "New Service", "type": "range|point", "min_mhz": 123.0, "max_mhz": 456.0}
```

### Adding New Detection Mode
1. Create function matching `classify_record_rfi()` signature
2. Use same output dictionary schema
3. Add to Streamlit radio/selectbox
4. Validate outputs against unified schema

### Debugging Baseline
- Print intermediate rolling window values
- Check edge regions (first/last 5%)
- Test against small spectra (~100 bins)
- Visualize with matplotlib

---

## 📚 Mathematical Reference

### Frequency Binning
$$f_i = f_{start} + \frac{i}{N-1}(f_{stop} - f_{start}), \quad i = 0, \ldots, N-1$$

### Rolling Quantile Baseline
$$B_i = Q_{0.35}\left(\{P_j: j \in [i - W/2, i + W/2]\}\right)$$

### Robust Sigma (MAD-based)
$$\sigma_r = 1.4826 \times \text{median}(|r_{noise} - c_r|)$$
where $c_r = \text{median}(r)$, $r_{noise} = \{r_j: r_j \leq c_r\}$

### Thresholds
$$T^{(s)} = B + c_r + 3.0 \cdot \sigma_r$$
$$T^{(w)} = B + c_r + 1.5 \cdot \sigma_r$$

### RFI Classification Tolerance
$$\Delta f_{tol} = \max(0.75, 1.5 \times \delta f_{bin}) \text{ MHz}$$

### Occupancy Metrics
$$\text{Corrupted \%} = 100 \times \frac{N_{det}}{N_{bw}}, \quad \text{Known \%} = 100 \times \frac{N_K}{N_{bw}}$$

---

## 📝 Citation & Attribution

This RFI detection system combines techniques from:
- **Robust Statistics**: MAD, quantile-based fitting
- **Signal Processing**: Rolling windows, frequency binning
- **Machine Learning**: Classification, Huber regression
- **Real-Time Systems**: Streaming, persistence, state management

---

## 📧 Support & Questions

For issues, feature requests, or clarifications:
1. Check **Troubleshooting** section above
2. Review method documentation for specific algorithms
3. Test with sample data in `antenna_plots/`
4. Examine `.ipynb` notebooks for exploratory analysis

---

## 📄 License & Notes

- **Python Version**: 3.12+
- **System Version**: ORBIT-RFI v0.1
- **Last Updated**: May 2026
- **Status**: Active Development

**Key Collaborators**: Radio Astronomy Team

---

## 🎓 Quick Reference: Which Tool to Use?

| Task | Tool | Command |
|------|------|---------|
| Live real-time RFI monitoring | `fetch_live6.py` | `streamlit run fetch_live6.py` |
| Analyze uploaded spectrum file | `rfi_dashboard_interface.py` | `streamlit run rfi_dashboard_interface.py` |
| Time-series power analysis | `rfi_time_power_interface.py` | `streamlit run rfi_time_power_interface.py` |
| Huber regression CLI | `rfi_huber_analysis.py` | `python rfi_huber_analysis.py` |
| Huber regression UI | `rfi_huber_ui.py` | `streamlit run rfi_huber_ui.py` |
| Exploratory analysis | `rfi.ipynb` | `jupyter notebook rfi.ipynb` |
| Plot .txt files | `txt_plots.ipynb` | `jupyter notebook txt_plots.ipynb` |

---

**END OF README**

✅ Complete documentation for new users to understand entire system, all methods, theories, and implementations.
