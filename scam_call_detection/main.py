import streamlit as st
from predict import predict_audio
import tempfile
import os

st.set_page_config(page_title="Scam Call Detector", page_icon="📞")

st.title("📞 Scam Call Detection App")
st.markdown("Upload a `.mp3` or `.wav` file to find out if it's a **Scam** or **Legit** call.")

uploaded_file = st.file_uploader("Upload your call audio", type=["mp3", "wav"])

if uploaded_file is not None:
    st.audio(uploaded_file, format="audio/wav")

    # Save temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    with st.spinner("Analyzing the call..."):
        result = predict_audio(tmp_path)
        os.remove(tmp_path)

        if result == 1:
            st.error("🚨 This is a SCAM call!")
        elif result == 0:
            st.success("✅ This is a LEGITIMATE call.")
        else:
            st.warning(f"⚠️ {result}")
