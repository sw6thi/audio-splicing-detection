import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tempfile
import librosa.display

from analysis import load_audio, compute_stft, detect_splice, confidence_by_format

st.set_page_config(
    page_title="Audio Splicing Detection",
    layout="wide"
)

st.title("Audio Splicing Detection (WAV / MP3 / M4A)")

uploaded = st.file_uploader(
    "Upload audio file (WAV / MP3 / M4A)",
    type=["wav", "mp3", "m4a"]
)

if uploaded:
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded.name) as tmp:
        tmp.write(uploaded.read())
        path = tmp.name

    # Run analysis
    audio, sr, ext = load_audio(path)
    splice_times, rms = detect_splice(audio, sr)
    confidence = confidence_by_format(ext)

    st.audio(uploaded)
    st.caption(f"Format: {ext.upper()} | Sample rate: {sr} Hz")

    col1, col2 = st.columns(2)

    # -------- Waveform --------
    with col1:
        st.subheader("Waveform")
        fig, ax = plt.subplots()
        t = np.linspace(0, len(audio) / sr, len(audio))
        ax.plot(t, audio)

        for s in splice_times:
            ax.axvline(s, color="red", linestyle="--")

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        st.pyplot(fig)

    # -------- Spectrogram --------
    with col2:
        st.subheader("Spectrogram (STFT)")
        stft_mag = compute_stft(audio)

        fig, ax = plt.subplots()
        img = librosa.display.specshow(
            librosa.amplitude_to_db(stft_mag, ref=np.max),
            sr=sr,
            hop_length=512,
            x_axis="time",
            y_axis="hz",
            ax=ax
        )
        fig.colorbar(img, ax=ax, format="%+2.0f dB")

        for s in splice_times:
            ax.axvline(s, color="red", linestyle="--")

        st.pyplot(fig)

    # -------- Result --------
    st.subheader("Detection Result")

    if len(splice_times) > 0:
        st.error("⚠️ Splicing Detected")
        st.write("Suspected splice times (seconds):")
        st.write(np.round(splice_times, 2))
        st.write(f"Confidence: **{confidence}**")
    else:
        st.success("✅ No splicing detected")
        st.write(f"Confidence: **{confidence}**")

    if ext in [".mp3", ".m4a"]:
        st.warning(
            "Lossy format detected. Results are probabilistic due to compression artifacts."
        )