# scripts/development/streamlit_dashboard.py
# Legacy Streamlit prototype dashboard for the acoustic detection system.
# Primary dashboard is now the React/Three.js app in frontend/.
#
# Run from the project root:
#   streamlit run scripts/development/streamlit_dashboard.py
#
# STATUS: The upload and audio-player widgets work.
#         The processing pipeline is not yet connected (marked TODO).

import streamlit as st


def main():
    st.set_page_config(page_title="SNN Acoustic Detection", layout="wide")

    st.title("🎧 Neuromorphic Acoustic Detection System")
    st.markdown(
        "Upload a sound file to detect its category "
        "(alarm / siren / machinery / impact) "
        "and estimate the direction it came from."
    )

    st.sidebar.header("Controls")
    uploaded = st.sidebar.file_uploader(
        "Upload an audio file", type=["wav", "mp3", "flac"]
    )

    if uploaded is not None:
        st.audio(uploaded, format="audio/wav")
        st.success(f"Loaded: {uploaded.name}")

        st.subheader("Detection result")
        st.info(
            "⚠️  The classification pipeline is not yet connected.  "
            "It will be wired up once model training is complete."
        )

        st.subheader("Localization result")
        st.info(
            "⚠️  Direction estimation requires a stereo recording and a "
            "trained model.  Not yet available."
        )

        # TODO: wire up after training is done
        # from acoustic_snn.audio.loader import load_stereo
        # from acoustic_snn.networks.lif_model import LIFClassifier
        # from acoustic_snn.training.train import load_model
        # from acoustic_snn.localization.direction import estimate_direction, describe_direction
    else:
        st.info("👆 Upload a WAV, MP3 or FLAC file using the sidebar to begin.")


if __name__ == "__main__":
    main()
