

import streamlit as st
import numpy as np
import librosa
import librosa.display
import tensorflow as tf
import tensorflow_hub as hub
import matplotlib.pyplot as plt
import joblib
import io   # ✅ IMPORTANT

st.title("🐾 Animal Sound Identifier AI (Custom Model Demo)")

# -------------------------------
# Load models
# -------------------------------
@st.cache_resource
def load_models():
    yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
    model = tf.keras.models.load_model("hybrid_model_backup.keras")
    encoder = joblib.load("label_backup.pkl")
    return yamnet, model, encoder

yamnet, model, encoder = load_models()

# -------------------------------
# Feature extraction (same as training)
# -------------------------------
def extract_windows(audio, sr, win=2.0, hop=1.0):
    win_len = int(win * sr)
    hop_len = int(hop * sr)
    return [audio[i:i+win_len] for i in range(0, len(audio)-win_len+1, hop_len)]

def mel(audio, sr):
    m = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    m = librosa.power_to_db(m)
    m = librosa.util.fix_length(m, size=100, axis=1)
    return m

def extract_features(file_bytes):
    audio, sr = librosa.load(io.BytesIO(file_bytes), sr=16000)

    windows = extract_windows(audio, sr)

    # ✅ FIX: handle short audio
    if len(windows) == 0:
        windows = [audio]

    yam_feats, mel_feats = [], []

    for w in windows:
        # Pad if too short
        if len(w) < sr:
            w = np.pad(w, (0, sr - len(w)))

        scores, embeddings, _ = yamnet(w)

        # ✅ embeddings shape = (frames, 1024)
        emb = embeddings.numpy()

        if emb.shape[0] > 0:
            yam_feats.append(np.mean(emb, axis=0))

        m = mel(w, sr)
        mel_feats.append(m)

    # ✅ FINAL SAFETY
    if len(yam_feats) == 0:
        yam_feats = [np.zeros(1024)]

    if len(mel_feats) == 0:
        mel_feats = [np.zeros((128, 100))]

    yam_final = np.mean(yam_feats, axis=0)
    mel_final = np.mean(mel_feats, axis=0)

    return yam_final, mel_final

# -------------------------------
# UI
# -------------------------------
uploaded_file = st.file_uploader("Upload animal sound", type=["wav", "mp3"])

if uploaded_file:
    st.audio(uploaded_file)

    # ✅ Read file once
    file_bytes = uploaded_file.read()
    uploaded_file.seek(0)

    # Load audio
    y, sr = librosa.load(io.BytesIO(file_bytes), sr=16000)

    # -------------------------------
    # Spectrogram
    # -------------------------------
    st.subheader("📊 Spectrogram")
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)

    fig, ax = plt.subplots()
    librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log', ax=ax)
    ax.set_title("Spectrogram")
    st.pyplot(fig)

    # -------------------------------
    # Prediction
    # -------------------------------
    y_feat, m_feat = extract_features(file_bytes)

    y_feat = np.expand_dims(y_feat, 0)
    m_feat = np.expand_dims(m_feat, (0, -1))

    # ✅ Debug AFTER computing
    st.write("YAM shape:", y_feat.shape)
    st.write("Mel shape:", m_feat.shape)

    pred = model.predict([y_feat, m_feat])[0]

    top_idx = np.argmax(pred)
    label = encoder.inverse_transform([top_idx])[0]
    confidence = float(pred[top_idx])

    st.subheader("🔍 Prediction")
    st.success(f"🐾 Detected: {label}")
    st.info(f"Confidence: {confidence:.2f}")

    # -------------------------------
    # Top 3 predictions
    # -------------------------------
    st.subheader("🔥 Top Predictions")

    top3 = np.argsort(pred)[-3:][::-1]

    for i in top3:
        st.write(f"{encoder.classes_[i]} → {pred[i]*100:.2f}%")