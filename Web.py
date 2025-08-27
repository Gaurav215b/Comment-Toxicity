import streamlit as st
import numpy as np
import pickle
from keras.models import load_model
from keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt
import re

# ----------------------------
# Load model and tokenizer
# ----------------------------
model = load_model("toxic_model.h5")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

maxlen = 200  # same as used during training

# ----------------------------
# Profanity / Abuse / Sexual Keywords
# ----------------------------
abuse_keywords = [
    "bitch", "ass", "fuck", "shit", "mofucka", "dick", "pussy",
    "slap", "hate", "suck", "boobs", "hips", "breasts", "naked", "porn"
]

# ----------------------------
# Streamlit App UI
# ----------------------------
st.title("🧠 Comment Toxicity Detection")
st.write("Enter a comment below to check if it's toxic.")

user_input = st.text_area("💬 Enter a comment to analyze:", "")

if st.button("Analyze Comment") and user_input.strip():
    # ----------------------------
    # 1. Model Prediction
    # ----------------------------
    seq = tokenizer.texts_to_sequences([user_input])
    seq = pad_sequences(seq, maxlen=maxlen)
    preds = model.predict(seq)[0]  # array of 6 probabilities

    labels = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    predictions = dict(zip(labels, preds))

    # ----------------------------
    # 2. Thresholds
    # ----------------------------
    category_threshold = 0.5
    general_threshold = 0.15  # for borderline toxic comments

    # Detect toxic categories
    toxic_flags = [label for label, prob in predictions.items() if prob >= category_threshold]

    # General toxicity fallback
    max_label = max(predictions, key=predictions.get)
    max_prob = predictions[max_label]
    if not toxic_flags and max_prob >= general_threshold:
        toxic_flags.append("general_toxicity")

    # ----------------------------
    # 3. Keyword-based detection
    # ----------------------------
    comment_lower = user_input.lower()
    keyword_flags = [kw for kw in abuse_keywords if re.search(r"\b" + re.escape(kw) + r"\b", comment_lower)]
    if keyword_flags:
        toxic_flags.append("general_toxicity")

    # ----------------------------
    # 4. Display Result
    # ----------------------------
    if toxic_flags:
        st.error(f"🚨 This comment is TOXIC. Categories: {', '.join(toxic_flags)}")
    else:
        st.success("✅ This comment is NOT toxic.")

    # Show prediction probabilities
    st.subheader("📊 Prediction Probabilities")
    for label, prob in predictions.items():
        st.write(f"**{label}**: {prob:.3f}")

    # ----------------------------
    # 5. Visualization: Bar Chart
    # ----------------------------
    st.subheader("🔎 Probability Distribution")
    fig, ax = plt.subplots()
    ax.bar(predictions.keys(), predictions.values(), color="skyblue")
    ax.set_ylabel("Probability")
    ax.set_ylim([0, 1])
    ax.set_title("Toxicity Category Scores")
    st.pyplot(fig)

else:
    st.info("👆 Enter a comment above and click *Analyze Comment* to begin.")
