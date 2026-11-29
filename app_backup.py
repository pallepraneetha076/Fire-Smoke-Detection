import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import urllib.request
import hashlib
import zipfile
import shutil
import tempfile

from pathlib import Path
from PIL import Image, UnidentifiedImageError


# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Fire and Smoke Detection",
    page_icon="🔥",
    layout="wide"
)

CLASS_NAMES = ["Fire", "Neutral", "Smoke"]
IMG_SIZE = (224, 224)

MODEL_URL = (
    "https://github.com/pallepraneetha076/"
    "Fire-Smoke-Detection/releases/download/"
    "v1.0.0/fire_smoke_detection_model.keras"
)

EXPECTED_SHA256 = (
    "8f96af84d8ac65bf9adeafee9deaf3a5"
    "a1137cfbc0b0396d541752a20959d7ae"
)

# Use temporary storage instead of the GitHub source directory.

MODEL_DIRECTORY = Path(tempfile.gettempdir()) / "fire_smoke_detection"

MODEL_PATH = MODEL_DIRECTORY / "fire_smoke_detection_model.keras"
TEMP_MODEL_PATH = MODEL_DIRECTORY / "fire_smoke_detection_model.download"


# ==================================================
# 2. MODEL VALIDATION
# ==================================================

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def validate_model_file(file_path):

    if not file_path.exists():
        return False

    if file_path.stat().st_size == 0:
        return False

    if not zipfile.is_zipfile(file_path):
        return False

    actual_hash = calculate_sha256(file_path)

    return actual_hash == EXPECTED_SHA256


def validate_model(model):

    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError(
            "Model output does not match the three expected classes."
        )

    return model


# ==================================================
# 3. DOWNLOAD AND LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():

    MODEL_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    # Check whether a valid model already exists.

    if MODEL_PATH.exists():

        if not validate_model_file(MODEL_PATH):
            MODEL_PATH.unlink(missing_ok=True)

    # Download only when a valid local model is unavailable.

    if not MODEL_PATH.exists():

        TEMP_MODEL_PATH.unlink(missing_ok=True)

        try:

            with st.spinner("Downloading trained AI model..."):

                with urllib.request.urlopen(
                    MODEL_URL,
                    timeout=180
                ) as response:

                    if response.status != 200:
                        raise RuntimeError(
                            f"Download failed: HTTP {response.status}"
                        )

                    expected_size = response.headers.get(
                        "Content-Length"
                    )

                    with open(TEMP_MODEL_PATH, "wb") as file:
                        shutil.copyfileobj(response, file)

                # Verify downloaded file size.

                if not TEMP_MODEL_PATH.exists():
                    raise RuntimeError("Model download failed.")

                actual_size = TEMP_MODEL_PATH.stat().st_size

                if actual_size == 0:
                    raise RuntimeError("Downloaded model is empty.")

                if expected_size and actual_size != int(expected_size):
                    raise RuntimeError("Downloaded model is incomplete.")

                # Verify model archive and SHA-256 checksum.

                if not validate_model_file(TEMP_MODEL_PATH):
                    raise RuntimeError(
                        "Model verification failed. "
                        "The downloaded file does not match the GitHub Release."
                    )

                # Rename BEFORE loading with Keras.

                TEMP_MODEL_PATH.replace(MODEL_PATH)

        except Exception as error:

            TEMP_MODEL_PATH.unlink(missing_ok=True)
            MODEL_PATH.unlink(missing_ok=True)

            raise RuntimeError(
                f"Unable to download or verify the model: {error}"
            ) from error

    # Load the verified .keras model.

    try:

        model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        return validate_model(model)

    except Exception as error:

        MODEL_PATH.unlink(missing_ok=True)

        raise RuntimeError(
            f"Unable to load the trained Keras model: {error}"
        ) from error


# Initialize the model.

try:

    model = load_model()

except Exception as error:

    st.error("The application could not initialize the AI model.")
    st.exception(error)
    st.stop()


# ==================================================
# 4. GRAD-CAM IMPLEMENTATION
# ==================================================

def generate_gradcam(image_array, class_index):

    try:

        base_model = model.get_layer("vgg16")

        feature_extractor = tf.keras.Model(
            inputs=base_model.input,
            outputs=base_model.get_layer(
                "block5_conv3"
            ).output
        )

        # Apply the same preprocessing used during training.

        preprocessed = tf.keras.applications.vgg16.preprocess_input(
            image_array
        )

        with tf.GradientTape() as tape:

            conv_outputs = feature_extractor(
                preprocessed,
                training=False
            )

            tape.watch(conv_outputs)

            # Continue through the VGG16 classification head.

            x = base_model.get_layer("block5_pool")(
                conv_outputs
            )

            x = model.get_layer(
                "global_average_pooling2d"
            )(x)

            x = model.get_layer("dropout")(
                x,
                training=False
            )

            predictions = model.get_layer("dense")(x)

            class_score = predictions[:, class_index]

        # Calculate gradients.

        gradients = tape.gradient(
            class_score,
            conv_outputs
        )

        if gradients is None:
            raise RuntimeError(
                "Grad-CAM gradients could not be calculated."
            )

        # Calculate channel importance weights.

        weights = tf.reduce_mean(
            gradients,
            axis=(0, 1, 2)
        )

        conv_outputs = conv_outputs[0]

        # Generate the heatmap.

        heatmap = tf.reduce_sum(
            conv_outputs * weights,
            axis=-1
        )

        heatmap = tf.maximum(heatmap, 0)

        max_value = float(tf.reduce_max(heatmap).numpy())

        if max_value <= 1e-8:
            raise RuntimeError("Grad-CAM generated an empty heatmap.")

        heatmap = heatmap / max_value

        heatmap = heatmap.numpy()

        if not np.all(np.isfinite(heatmap)):
            raise RuntimeError("Grad-CAM generated invalid values.")

        return heatmap

    except Exception as error:

        raise RuntimeError(
            f"Grad-CAM generation failed: {error}"
        ) from error


# ==================================================
# 5. APPLICATION INTERFACE
# ==================================================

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


# ==================================================
# 6. IMAGE PROCESSING
# ==================================================

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)

        image.load()

        image = image.convert("RGB")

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

    except (UnidentifiedImageError, OSError, ValueError):

        st.error(
            "Invalid image file. Please upload a valid JPG, JPEG or PNG image."
        )

        st.stop()

    except Exception as error:

        st.error("An unexpected image-processing error occurred.")
        st.exception(error)
        st.stop()


    # ==================================================
    # 7. IMAGE PREDICTION
    # ==================================================

    if st.button("Analyze Image", type="primary"):

        try:

            with st.spinner("Analyzing image..."):

                predictions = model.predict(
                    image_batch,
                    verbose=0
                )[0]

                if len(predictions) != len(CLASS_NAMES):
                    raise ValueError(
                        "Unexpected prediction output."
                    )

                if not np.all(np.isfinite(predictions)):
                    raise ValueError(
                        "Model returned invalid predictions."
                    )

                predicted_class = int(
                    np.argmax(predictions)
                )

                confidence = float(
                    predictions[predicted_class] * 100
                )

                predicted_label = CLASS_NAMES[predicted_class]


            # ==================================================
            # 8. DISPLAY PREDICTION RESULTS
            # ==================================================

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


            # ==================================================
            # 9. GRAD-CAM VISUALIZATION
            # ==================================================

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
                "Grad-CAM highlights image regions that contributed "
                "to the model's prediction. It does not guarantee "
                "that the prediction is correct."
            )

        except Exception as error:

            st.error(
                "An error occurred while analyzing the image."
            )

            st.exception(error)


# ==================================================
# 10. FOOTER
# ==================================================

st.divider()

st.caption(
    "Fire and Smoke Detection | VGG16 | TensorFlow | Grad-CAM"
)