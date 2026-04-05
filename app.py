import streamlit as st
from transformers import pipeline

# Page config
st.set_page_config(
    page_title="AI Notes Summarizer",
    page_icon="🧠",
    layout="wide"
)

# Load summarization model (only once)
@st.cache_resource
def load_model():
    return pipeline("summarization", model="facebook/bart-large-cnn")

summarizer = load_model()

# UI
st.title("🧠 AI Notes Summarizer")
st.markdown("Paste your notes and get a short summary instantly!")

# Input text
text = st.text_area("📄 Enter your notes here:", height=300)

# Summary length control
col1, col2 = st.columns(2)
with col1:
    min_len = st.slider("Minimum Summary Length", 20, 200, 50)
with col2:
    max_len = st.slider("Maximum Summary Length", 50, 500, 150)

# Button
if st.button("✨ Generate Summary"):
    if text.strip() == "":
        st.warning("Please enter some text!")
    else:
        with st.spinner("Generating summary..."):
            try:
                summary = summarizer(
                    text,
                    max_length=max_len,
                    min_length=min_len,
                    do_sample=False
                )

                st.subheader("📌 Summary")
                st.success(summary[0]['summary_text'])

            except Exception as e:
                st.error(f"Error: {e}")

# Footer
st.markdown("---")
st.markdown("<center>Made with ❤️ using Streamlit</center>", unsafe_allow_html=True)