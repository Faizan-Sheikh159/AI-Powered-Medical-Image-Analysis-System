import streamlit as st
from PIL import Image
from src.predict import predict_image

st.set_page_config(page_title="Medical Image Analysis", layout="centered")

st.title("AI-Powered Medical Image Analysis System")
st.write("Upload a chest X-ray image and get an AI-based prediction.")

uploaded_file = st.file_uploader(
    "Upload X-ray Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Analyze Image"):
        predicted_class, confidence = predict_image(image)

        st.subheader("Prediction Result")
        st.write(f"**Predicted Class:** {predicted_class}")
        st.write(f"**Confidence:** {confidence:.2%}")

        if predicted_class == "PNEUMONIA":
            st.error("Potential pneumonia detected. This is an AI-assisted result, not a medical diagnosis.")
        else:
            st.success("The image appears normal according to the model.")