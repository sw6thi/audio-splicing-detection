import numpy as np
import librosa
import soundfile as sf
import os


def load_audio(path):
    ext = os.path.splitext(path)[1].lower()

    # WAV → read directly (lossless)
    if ext == ".wav":
        audio, sr = sf.read(path)
    else:
        # MP3 / M4A → decode using librosa
        audio, sr = librosa.load(path, sr=None)

    # Convert stereo → mono
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    return audio, sr, ext


# STFT = Short Time Fourier Transform
def compute_stft(audio):
    stft = librosa.stft(audio, n_fft=2048, hop_length=512)
    return np.abs(stft)


# Core splicing detection
def detect_splice(audio, sr):
    frame_len = 2048
    hop = 512

    # RMS energy per frame
    rms = librosa.feature.rms(
        y=audio,
        frame_length=frame_len,
        hop_length=hop
    )[0]

    # sudden changes in energy
    diff = np.abs(np.diff(rms))

    threshold = np.mean(diff) + 2.5 * np.std(diff)

    splice_frames = np.where(diff > threshold)[0]

    splice_times = librosa.frames_to_time(
        splice_frames,
        sr=sr,
        hop_length=hop
    )

    return splice_times, rms


# Forensic reliability based on format
def confidence_by_format(ext):
    if ext == ".wav":
        return "HIGH"
    elif ext == ".mp3":
        return "MEDIUM"
    elif ext == ".m4a":
        return "LOW–MEDIUM"
    else:
        return "UNKNOWN"