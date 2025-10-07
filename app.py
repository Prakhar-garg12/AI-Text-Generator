import streamlit as st
from transformers import pipeline

# -----------------------------
# Load your models
# -----------------------------
sentiment_analyzer = pipeline("sentiment-analysis")
text_generator = pipeline("text-generation", model="gpt2")

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="AI Sentiment-Based Text Generator", page_icon="🧠", layout="centered")

st.title("🧠 AI Text Generator Based on Sentiment")
st.write("Enter a prompt, and this app will detect its sentiment and generate text that matches the mood!")

# User input
prompt = st.text_area("✍️ Enter your prompt here:", height=150)

# Optional settings
max_len = st.slider("Select paragraph length", 50, 300, 120)
sentiment_override = st.selectbox("Sentiment mode", ["Auto Detect", "Positive", "Negative", "Neutral"])

# Button
if st.button("Generate Text"):
    if not prompt.strip():
        st.warning("⚠️ Please enter a prompt first.")
    else:
        # Step 1: Sentiment detection
        if sentiment_override == "Auto Detect":
            sentiment = sentiment_analyzer(prompt)[0]['label']
        else:
            sentiment = sentiment_override.upper()

        st.subheader(f"🪞 Detected Sentiment: {sentiment}")

        # Step 2: Build generation prompt
        if sentiment == "POSITIVE":
            gen_prompt = f"Write a happy, inspiring paragraph about: {prompt}"
        elif sentiment == "NEGATIVE":
            gen_prompt = f"Write a sad or emotional paragraph about: {prompt}"
        else:
            gen_prompt = f"Write a neutral and factual paragraph about: {prompt}"

        # Step 3: Generate text
        with st.spinner("✨ Generating text..."):
            result = text_generator(gen_prompt, max_length=max_len, num_return_sequences=1)
            output = result[0]['generated_text']

        st.success("✅ Text Generated Successfully!")
        st.subheader("📝 Output Paragraph:")
        st.write(output)
