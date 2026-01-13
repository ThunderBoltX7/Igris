import streamlit as st
import pickle

# Load trained model and vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Page config
st.set_page_config(
    page_title="SpamGuard-ML",
    page_icon="🛡️",
    layout="centered"
)

# UI
st.title("🛡️ SpamGuard-ML")
st.subheader("AI-powered Spam Email Detector")
st.write("Paste an email or message below to check if it's spam.")

email_text = st.text_area("📩 Enter email/message here", height=150)

if st.button("Check Spam"):
    if email_text.strip() == "":
        st.warning("⚠️ Please enter some text first.")
    else:
        # Vectorize input
        vec_text = vectorizer.transform([email_text])

        # Prediction
        prediction = model.predict(vec_text)[0]
        probabilities = model.predict_proba(vec_text)[0]

        # Get class indices safely
        classes = model.classes_.tolist()
        spam_index = classes.index("spam")
        ham_index = classes.index("ham")

        spam_prob = probabilities[spam_index] * 100
        ham_prob = probabilities[ham_index] * 100

        # Display result
        if prediction == "spam":
            st.error(f"🚨 SPAM DETECTED — {spam_prob:.2f}% confidence")
        else:
            st.success(f"✅ HAM (Not Spam) — {ham_prob:.2f}% confidence")

        # Confidence bar (spam probability)
        st.write("Spam Confidence Level:")
        st.progress(int(spam_prob))
