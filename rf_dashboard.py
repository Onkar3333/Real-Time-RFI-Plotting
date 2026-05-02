import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Professional Page Setup
st.set_page_config(page_title="GMRT RFI Analysis System", layout="wide")
st.title("📡 GMRT Radio Frequency Interference Analyzer")
st.markdown("---")

uploaded_file = st.sidebar.file_uploader("Upload GMRT Data File (.txt)", type=['txt'])

if uploaded_file:
    with st.spinner('Parsing Data...'):
        # Load the full file
        df = pd.read_csv(uploaded_file, sep='\t', header=None)
        
        # Metadata Extraction
        date = df.iloc[0, 0]
        start_f_mhz = df.iloc[0, 3] / 1e6
        end_f_mhz = df.iloc[0, 4] / 1e6
        unique_ants = sorted(df[2].unique())
    
    # Sidebar Metadata Display
    st.sidebar.header("Observation Summary")
    st.sidebar.write(f"**Observation Date:** {date}")
    st.sidebar.write(f"**Frequency Range:** {start_f_mhz} - {end_f_mhz} MHz")
    st.sidebar.write(f"**Detected Channels:** {len(unique_ants)}")

    # Formal Tab Naming
    tab_single, tab_gallery = st.tabs(["Individual Channel Analysis", "Integrated Array Overview"])

    def render_analysis_plot(ant_name, ax):
        ant_df = df[df[2] == ant_name].sort_values(by=1)
        # Dynamic signal extraction
        signals = ant_df.iloc[:, 13:413].values 
        timestamps = ant_df[1].astype(str).values
        freq_axis = np.linspace(start_f_mhz, end_f_mhz, signals.shape[1])
        
        # DYNAMIC COLOR RANGE: Removed vmin/vmax to let it scale automatically
        im = ax.pcolormesh(freq_axis, np.arange(len(timestamps)), signals, 
                          cmap='jet', shading='auto')
        
        ax.set_title(f"Channel ID: {ant_name}", fontweight='bold', fontsize=12)
        ax.set_ylabel("Timestamp (UTC)", fontsize=10)
        ax.set_xlabel("Frequency (MHz)", fontsize=10)
        
        # High Density X-Axis (20 frequency labels)
        x_ticks = np.linspace(start_f_mhz, end_f_mhz, 20)
        ax.set_xticks(x_ticks)
        ax.tick_params(axis='x', rotation=45, labelsize=8)
        
        # High Density Y-Axis (20 timestamps)
        y_ticks = np.linspace(0, len(timestamps) - 1, 20, dtype=int)
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(timestamps[y_ticks], fontsize=8)
        
        return im

    with tab_single:
        st.subheader("Detailed Spectral Inspection")
        selected = st.selectbox("Select Antenna/Channel:", unique_ants)
        
        fig, ax = plt.subplots(figsize=(15, 8))
        im = render_analysis_plot(selected, ax)
        
        # Colorbar with automatic scaling range
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label('Power Spectral Density (dBm)', rotation=270, labelpad=20)
        st.pyplot(fig)
        plt.close(fig)

    with tab_gallery:
        st.subheader("Multi-Antenna Comparative Analysis")
        cols = st.columns(2)
        for idx, ant in enumerate(unique_ants):
            fig, ax = plt.subplots(figsize=(10, 6))
            im = render_analysis_plot(ant, ax)
            fig.colorbar(im, ax=ax, label='dBm')
            
            with cols[idx % 2]:
                st.pyplot(fig)
            plt.close(fig)

else:
    st.info("Please upload a valid .txt file to initiate analysis.")