
import streamlit as st
import torch
import pandas as pd

from PIL import Image
from torchvision import transforms

from src.predict import load_model, predict_image, DEVICE


# Page configuration
st.set_page_config(
    page_title="AI Scene Classifier",
    page_icon="🌄",
    layout="centered"
)


# Custom styling
st.title("🌄 AI Scene Classifier")

st.markdown(
    """
    Upload an image and let a deep learning model
    identify its scene.

    **Supported categories:** Buildings, Forest, Glacier,
    Mountain, Sea and Street.
    """
)

st.divider()


# Load model
@st.cache_resource
def get_model():
    return load_model()


try:
    model, classes = get_model()
except Exception as error:
    st.error(f"Could not load model: {error}")
    st.stop()


# Image upload
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded image",
        use_container_width=True
    )

    if st.button("Classify Image", type="primary"):

        with st.spinner("Analyzing image..."):

            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

            image_tensor = transform(image).unsqueeze(0)
            image_tensor = image_tensor.to(DEVICE)

            model.eval()

            with torch.inference_mode():

                outputs = model(image_tensor)

                probabilities = torch.softmax(
                    outputs,
                    dim=1
                )[0]

            confidence, predicted_index = probabilities.max(dim=0)

            predicted_class = classes[predicted_index.item()]
            confidence_score = confidence.item() * 100

        st.success("Classification completed!")

        st.subheader("Prediction")

        st.metric(
            "Predicted Scene",
            predicted_class.title(),
            f"{confidence_score:.2f}% confidence"
        )

        st.subheader("Class Probability Breakdown")

        probability_data = pd.DataFrame({
            "Scene": [name.title() for name in classes],
            "Probability": probabilities.cpu().numpy()
        })

        probability_data = probability_data.sort_values(
            by="Probability",
            ascending=False
        )

        st.bar_chart(
            probability_data.set_index("Scene")
        )

        st.caption(
            "Probabilities represent the model's estimated "
            "confidence for each category."
        )


st.divider()

st.caption(
    "Powered by PyTorch, ResNet18 and Transfer Learning."
)
