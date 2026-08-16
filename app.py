import streamlit as st
import joblib
import re

# --------------------------------------------------
# Load trained model
# --------------------------------------------------

model = joblib.load("emotion_pipeline.pkl")


# --------------------------------------------------
# Emotion mapping
# IMPORTANT: Make sure this mapping matches
# your LabelEncoder mapping.
# --------------------------------------------------

emotion_labels = {
    0: "anger",
    1: "fear",
    2: "joy",
    3: "love",
    4: "sadness",
    5: "surprise"
}


# --------------------------------------------------
# Text preprocessing
# --------------------------------------------------

def preprocess_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove numbers, punctuation, emojis
    # and special characters
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# --------------------------------------------------
# Streamlit page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Emotion Detection",
    page_icon="😊",
    layout="centered"
)


# --------------------------------------------------
# Frontend
# --------------------------------------------------

st.title("Emotion Detection")

st.write(
    "Enter a sentence below and the model will "
    "predict the emotion."
)


# Text input
text = st.text_area(
    "Enter your text:",
    placeholder="Example: I am very happy today!"
)


# Prediction button
if st.button("Predict Emotion"):

    if text.strip() == "":
        st.warning("Please enter some text.")

    else:

        # Preprocess input
        cleaned_text = preprocess_text(text)

        # Make prediction
        prediction = model.predict([cleaned_text])[0]

        # Convert number to emotion
        emotion = emotion_labels[int(prediction)]

        # Display result
        st.success(f"Predicted Emotion: {emotion}")