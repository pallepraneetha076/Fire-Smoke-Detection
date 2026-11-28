
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import urllib.request

from PIL import Image
from pathlib import Path

# --------------------------------
# APPLICATION CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Fire and Smoke Detection",
    page_icon="🔥",
    layout="wide"
)

CLASS_NAMES = ["Fire", "Neutral", "Smoke"]
IMG_SIZE = (224, 224)

MODEL_PATH = Path(__file__).parent / "fire_smoke_detection_model.keras"

MODEL_URL = (
    "https://github.com/pallepraneetha076/"
    "Fire-Smoke-Detection/releases/download/"
    "v1.0.0/fire_smoke_detection_model.keras"
)


# --------------------------------
# DOWNLOAD TRAINED MODEL
# --------------------------------

def download_model():

    if MODEL_PATH.exists():
        return

    try:
        with st.spinner("Downloading trained AI model..."):

            urllib.request.urlretrieve(
                MODEL_URL,
                MODEL_PATH
            )

    except Exception as e:

        st.error(
            "Unable to download the trained model. "
            "Please check the GitHub Release and model filename."
        )

        st.exception(e)
        st.stop()


# --------------------------------
# LOAD TRAINED MODEL
# --------------------------------

@st.cache_resource
def load_model():

    download_model()

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


model = load_model()


# --------------------------------
# GRAD-CAM IMPLEMENTATION
# --------------------------------

def generate_gradcam(image_array, class_index):

    base_model = model.get_layer("vgg16")

    feature_extractor = tf.keras.Model(
        inputs=base_model.input,
        outputs=base_model.get_layer("block5_conv3").output
    )

    preprocessed = tf.keras.applications.vgg16.preprocess_input(
        image_array
    )

    with tf.GradientTape() as tape:

        conv_outputs = feature_extractor(
            preprocessed,
            training=False
        )

        tape.watch(conv_outputs)

        x = base_model.get_layer("block5_pool")(
            conv_outputs
        )

        x = model.get_layer("global_average_pooling2d")(x)

        x = model.get_layer("dropout")(
            x,
            training=False
        )

        predictions = model.get_layer("dense")(x)

        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    weights = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()


# --------------------------------
# APPLICATION INTERFACE
# --------------------------------

st.title("🔥 Fire and Smoke Detection System")

st.write(
    "An AI-powered image classification system "
    "using VGG16 Transfer Learning and Grad-CAM."
)

st.divider()

st.subheader("Upload an Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        image,
        caption="Input Image",
        width=400
    )

    resized_image = image.resize(IMG_SIZE)

    image_array = np.array(
        resized_image,
        dtype=np.float32
    )

    image_batch = np.expand_dims(
        image_array,
        axis=0
    )

    # --------------------------------
    # PREDICTION
    # --------------------------------

    if st.button("Analyze Image", type="primary"):

        with st.spinner("Analyzing image..."):

            predictions = model.predict(
                image_batch,
                verbose=0
            )[0]

            predicted_class = int(
                np.argmax(predictions)
            )

            confidence = float(
                predictions[predicted_class] * 100
            )

            predicted_label = CLASS_NAMES[predicted_class]

            # --------------------------------
            # DISPLAY PREDICTION
            # --------------------------------

            st.divider()

            st.subheader("Prediction Result")

            st.success(
                f"Detected Category: {predicted_label}"
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.subheader("Class Probabilities")

            for index, class_name in enumerate(CLASS_NAMES):

                probability = float(predictions[index])

                st.write(
                    f"{class_name}: {probability * 100:.2f}%"
                )

                st.progress(probability)

            # --------------------------------
            # GRAD-CAM
            # --------------------------------

            st.divider()

            st.subheader("Grad-CAM Visualization")

            heatmap = generate_gradcam(
                image_batch,
                predicted_class
            )

            heatmap = cv2.resize(
                heatmap,
                IMG_SIZE
            )

            heatmap_uint8 = np.uint8(
                255 * heatmap
            )

            colored_heatmap = cv2.applyColorMap(
                heatmap_uint8,
                cv2.COLORMAP_JET
            )

            colored_heatmap = cv2.cvtColor(
                colored_heatmap,
                cv2.COLOR_BGR2RGB
            )

            overlay = cv2.addWeighted(
                image_array.astype(np.uint8),
                0.6,
                colored_heatmap,
                0.4,
                0
            )

            col1, col2, col3 = st.columns(3)

            with col1:

                st.image(
                    resized_image,
                    caption="Original Image",
                    use_container_width=True
                )

            with col2:

                st.image(
                    heatmap_uint8,
                    caption="Grad-CAM Heatmap",
                    clamp=True,
                    use_container_width=True
                )

            with col3:

                st.image(
                    overlay,
                    caption="Grad-CAM Overlay",
                    use_container_width=True
                )

            st.info(
                "Grad-CAM highlights image regions "
                "that contributed to the model's prediction. "
                "It does not guarantee that the prediction is correct."
            )

st.divider()

st.caption(
    "Fire and Smoke Detection | VGG16 | TensorFlow | Grad-CAM"
)
