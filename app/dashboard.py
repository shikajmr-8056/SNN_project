# dashboard.py
# Purpose: Interactive web dashboard for real-time audio monitoring and visualization.
# Can be built using Streamlit, Dash, or Flask.

import streamlit as st
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    """
    Main Streamlit dashboard for the acoustic detection system.
    """
    st.title("🎧 Neuromorphic Acoustic Detection System")
    st.markdown("Real-time sound detection and localization using Spiking Neural Networks")

    st.sidebar.header("Controls")

    # Upload audio file
    uploaded_file = st.sidebar.file_uploader("Upload an audio file", type=["wav", "mp3", "flac"])

    if uploaded_file is not None:
        st.audio(uploaded_file, format="audio/wav")
        st.success("Audio file uploaded successfully!")

        # TODO: Process audio and display results
        st.info("Audio processing pipeline to be implemented.")

        # Placeholder for results
        st.subheader("Detection Results")
        st.write("Detected Sound Class: **[To be implemented]**")
        st.write("Estimated Direction: **[To be implemented]**")

        st.subheader("Visualizations")
        st.write("Waveform, Spectrogram, and Spike Raster plots will appear here.")

    else:
        st.info("Please upload an audio file to begin analysis.")


if __name__ == "__main__":
    # Run with: streamlit run app/dashboard.py
    main()
