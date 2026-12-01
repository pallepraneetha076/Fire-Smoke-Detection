import os
import hashlib
import urllib.request
from collections import deque

import streamlit as st
import tensorflow as tf
import numpy as np
import cv2

from PIL import Image
from tensorflow.keras.models import Model
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Fire & Smoke AI Detection",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# BLUE DASHBOARD THEME
# =========================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #061326, #0B1E35, #071629);
    color: #F3F7FF;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1320px;
    padding: 2rem 2.5rem 3rem;
}

h1, h2, h3, h4, p, label {
    color: #F3F7FF !important;
}

h1 {
    font-weight: 900 !important;
}

h2, h3 {
    font-weight: 800 !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #142F50, #0D2039);
    border: 1px solid #28517A;
    border-radius: 17px;
    padding: 20px;
}

[data-testid="stMetricLabel"] {
    color: #AFC4DE !important;
}

[data-testid="stMetricValue"] {
    color: #60C9FF !important;
    font-weight: 900 !important;
}

.stRadio > div {
    background: #102641;
    border: 1px solid #2B5278;
    border-radius: 14px;
    padding: 15px;
}

.stRadio label {
    color: #EAF4FF !important;
}

[data-testid="stFileUploader"] {
    background: #102641;
    border: 2px dashed #397EBA;
    border-radius: 15px;
    padding: 18px;
}

[data-testid="stFileUploader"] section {
    background: transparent !important;
}

[data-testid="stFileUploader"] button {
    background: #1C4E7B !important;
    color: white !important;
}

.stButton > button {
    background: linear-gradient(105deg, #2477E8, #168FCB);
    color: white !important;
    border: 1px solid #3A83BD;
    border-radius: 12px;
    padding: 12px 20px;
    font-weight: 800;
}

.stButton > button:hover {
    background: #1764D0;
    border-color: #69DFFF;
}

[data-testid="stAlert"] {
    background: #142B49 !important;
    border: 1px solid #31577D !important;
    border-radius: 13px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #EAF4FF !important;
}

[data-testid="stImage"] img,
video {
    border-radius: 14px;
    border: 1px solid #315779;
}

.stProgress > div > div {
    background: #1B3553;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg, #2477E8, #42DDF5);
}

hr {
    border-color: #294967 !important;
    margin: 30px 0;
}

.stCaption {
    color: #A8BCD5 !important;
}

@media (max-width: 768px) {
    .block-container {
        padding: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL CONFIGURATION
# =========================================================

MODEL_URL = (
    "https://github.com/pallepraneetha076/Fire-Smoke-Detection/"
    "releases/download/v1.0.0/fire_smoke_detection_model.keras"
)

MODEL_PATH = "fire_smoke_detection_model.keras"

EXPECTED_SHA256 = (
    "8f96af84d8ac65bf9adeafee9deaf3a5a1137cfbc0b0396d541752a20959d7ae"
)

CLASS_NAMES = ["Fire", "Neutral", "Smoke"]

IMG_SIZE = (224, 224)


# =========================================================
# MODEL DOWNLOAD AND VERIFICATION
# =========================================================

def verify_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):

        with st.spinner("Downloading VGG16 model..."):

            urllib.request.urlretrieve(
                MODEL_URL,
                MODEL_PATH
            )

    actual_hash = verify_sha256(MODEL_PATH)

    if actual_hash != EXPECTED_SHA256:

        raise ValueError(
            "Model verification failed. "
            "The downloaded model does not match the expected SHA256."
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


try:

    model = load_model()

except Exception as error:

    st.error(f"Unable to load model: {error}")
    st.stop()


# =========================================================
# GRAD-CAM INITIALIZATION
# =========================================================

try:

    base_model = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
    )

    base_index = model.layers.index(base_model)

    classifier_layers = model.layers[base_index + 1:]

    conv_layer = base_model.get_layer("block5_conv3")

    feature_extractor = Model(
        inputs=base_model.input,
        outputs=conv_layer.output
    )

    tail_model = Model(
        inputs=conv_layer.output,
        outputs=base_model.output
    )

except Exception as error:

    st.error(f"Unable to initialize Grad-CAM: {error}")
    st.stop()


# =========================================================
# IMAGE PREPROCESSING
# =========================================================

def prepare_image(image):

    image = image.convert("RGB").resize(IMG_SIZE)

    array = np.array(
        image,
        dtype=np.float32
    )

    return np.expand_dims(array, axis=0)


# =========================================================
# PREDICTION
# =========================================================

def predict_image(image):

    processed = prepare_image(image)

    predictions = model.predict(
        processed,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(predictions))

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(predictions[predicted_index]) * 100

    return predicted_class, confidence, predictions


# =========================================================
# UPDATED GRAD-CAM GENERATION
# =========================================================

def generate_gradcam(image, class_index):

    raw_image = prepare_image(image)

    with tf.GradientTape() as tape:

        conv_outputs = feature_extractor(
            raw_image,
            training=False
        )

        tape.watch(conv_outputs)

        x = tail_model(
            conv_outputs,
            training=False
        )

        for layer in classifier_layers:

            x = layer(
                x,
                training=False
            )

        class_score = x[:, class_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:

        raise ValueError(
            "Grad-CAM gradients are unavailable."
        )

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2),
        keepdims=True
    )

    heatmap = tf.reduce_sum(
        weights * conv_outputs,
        axis=-1
    )[0]

    heatmap = tf.maximum(
        heatmap,
        0
    )

    max_value = tf.reduce_max(heatmap)

    if float(max_value.numpy()) <= 1e-10:

        raise ValueError(
            "Grad-CAM heatmap is empty. "
            "Further model-gradient inspection is required."
        )

    heatmap = heatmap / max_value

    heatmap = heatmap.numpy()

    heatmap = cv2.resize(
        heatmap,
        (image.width, image.height)
    )

    heatmap = np.uint8(
        255 * heatmap
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    original = np.array(
        image.convert("RGB")
    )

    overlay = cv2.addWeighted(
        original,
        0.6,
        colored_heatmap,
        0.4,
        0
    )

    return colored_heatmap, overlay


# =========================================================
# DISPLAY RESULTS
# =========================================================

def display_result(
    predicted_class,
    confidence,
    predictions
):

    if predicted_class == "Fire":

        st.error(
            f"🔥 FIRE DETECTED — {confidence:.2f}% model score"
        )

    elif predicted_class == "Smoke":

        st.warning(
            f"💨 SMOKE DETECTED — {confidence:.2f}% model score"
        )

    else:

        st.success(
            f"✓ NORMAL / NEUTRAL — {confidence:.2f}% model score"
        )

    st.subheader("Class Confidence")

    for name, score in zip(
        CLASS_NAMES,
        predictions
    ):

        percentage = float(score) * 100

        st.write(
            f"**{name}: {percentage:.2f}%**"
        )

        st.progress(float(score))

    st.caption(
        "Model scores are not guaranteed real-world probabilities."
    )


# =========================================================
# GRAD-CAM DISPLAY
# =========================================================

def display_gradcam(image, class_index):

    st.subheader("Grad-CAM Explainability")

    try:

        heatmap, overlay = generate_gradcam(
            image,
            class_index
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.image(
                image,
                caption="Original Image",
                use_container_width=True
            )

        with col2:

            st.image(
                heatmap,
                caption="Grad-CAM Heatmap",
                use_container_width=True
            )

        with col3:

            st.image(
                overlay,
                caption="Grad-CAM Overlay",
                use_container_width=True
            )

        st.caption(
            "Grad-CAM highlights image regions that influenced "
            "the model's prediction. It does not prove that "
            "the prediction is correct."
        )

    except Exception as error:

        st.error(
            f"Grad-CAM could not be generated: {error}"
        )


# =========================================================
# WEBCAM PROCESSOR
# =========================================================

class FireSmokeVideoProcessor(VideoTransformerBase):

    def __init__(self):

        self.history = deque(maxlen=5)

        self.last_prediction = "Waiting..."

        self.last_confidence = 0.0

        self.frame_count = 0

    def transform(self, frame):

        img = frame.to_ndarray(
            format="bgr24"
        )

        self.frame_count += 1

        if self.frame_count % 10 == 0:

            try:

                rgb = cv2.cvtColor(
                    img,
                    cv2.COLOR_BGR2RGB
                )

                pil_image = Image.fromarray(rgb)

                predicted_class, confidence, _ = predict_image(
                    pil_image
                )

                self.history.append(
                    (predicted_class, confidence)
                )

                recent = list(self.history)[-3:]

                if len(recent) == 3:

                    same_class = all(
                        item[0] == predicted_class
                        for item in recent
                    )

                    confident = all(
                        item[1] >= 65
                        for item in recent
                    )

                    if same_class and confident:

                        self.last_prediction = predicted_class

                        self.last_confidence = confidence

                else:

                    self.last_prediction = predicted_class

                    self.last_confidence = confidence

            except Exception:

                pass

        if self.last_prediction == "Fire":

            label = "FIRE DETECTED"

            color = (0, 0, 255)

        elif self.last_prediction == "Smoke":

            label = "SMOKE DETECTED"

            color = (0, 165, 255)

        elif self.last_prediction == "Neutral":

            label = "NORMAL"

            color = (0, 200, 100)

        else:

            label = "ANALYZING..."

            color = (255, 255, 255)

        cv2.rectangle(
            img,
            (10, 10),
            (440, 65),
            (15, 30, 50),
            -1
        )

        cv2.putText(
            img,
            f"{label} | {self.last_confidence:.1f}%",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        return img


# =========================================================
# APPLICATION HEADER
# =========================================================

st.title(
    "🔥 Fire & Smoke Detection System"
)

st.write(
    "An AI-based fire and smoke classification application "
    "using VGG16 Transfer Learning, TensorFlow and Grad-CAM."
)

st.caption(
    "Deep Learning | Image Classification | Explainable AI"
)


# =========================================================
# MODEL INFORMATION
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "AI Architecture",
        "VGG16"
    )

with col2:

    st.metric(
        "Framework",
        "TensorFlow"
    )

with col3:

    st.metric(
        "Explainability",
        "Grad-CAM"
    )


st.divider()


# =========================================================
# DETECTION MODE
# =========================================================

st.header("Detection Mode")

mode = st.radio(
    "Select Detection Mode",
    [
        "Image Upload",
        "Live Webcam Detection"
    ],
    horizontal=True
)


# =========================================================
# IMAGE UPLOAD
# =========================================================

if mode == "Image Upload":

    st.header("Image Analysis")

    st.write(
        "Upload an image to classify it as Fire, Smoke or Neutral."
    )

    uploaded_file = st.file_uploader(
        "Upload your image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        col1, col2 = st.columns([1.2, 1])

        with col1:

            st.subheader("Uploaded Image")

            st.image(
                image,
                use_container_width=True
            )

        with col2:

            st.subheader("Image Information")

            st.write(
                f"**Width:** {image.width} pixels"
            )

            st.write(
                f"**Height:** {image.height} pixels"
            )

            st.write(
                f"**Format:** {uploaded_file.type}"
            )

            if st.button(
                "🔍 Analyze Image",
                use_container_width=True
            ):

                with st.spinner("Analyzing image..."):

                    predicted_class, confidence, predictions = predict_image(
                        image
                    )

                st.session_state["prediction"] = (
                    predicted_class,
                    confidence,
                    predictions
                )

                st.session_state["analyzed_image"] = image

        if (
            "prediction" in st.session_state
            and "analyzed_image" in st.session_state
        ):

            predicted_class, confidence, predictions = (
                st.session_state["prediction"]
            )

            analyzed_image = st.session_state["analyzed_image"]

            st.divider()

            st.header("Detection Results")

            display_result(
                predicted_class,
                confidence,
                predictions
            )

            st.divider()

            display_gradcam(
                analyzed_image,
                CLASS_NAMES.index(predicted_class)
            )


# =========================================================
# WEBCAM
# =========================================================

elif mode == "Live Webcam Detection":

    st.header("Live Webcam Detection")

    webrtc_streamer(
        key="fire-smoke-webcam",
        video_processor_factory=FireSmokeVideoProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    st.caption(
        "The model analyzes selected frames and displays "
        "the latest classification."
    )


# =========================================================
# SAFETY INFORMATION
# =========================================================

st.divider()

st.header("🛡️ Fire Safety Tips")

st.subheader(
    "What to do during a fire emergency"
)

st.markdown("""
1. **Call Fire Services:** Dial **101** or the national emergency number **112** in India.

2. **Evacuate immediately:** Leave the building using the nearest safe exit.

3. **Avoid elevators:** Use the stairs during a fire emergency.

4. **Stay low:** If there is heavy smoke, get close to the floor while moving towards an exit.

5. **Cover your nose and mouth:** Use a cloth to reduce smoke inhalation while escaping.

6. **Close doors behind you:** If safe to do so, close doors as you leave to help slow the spread of smoke and fire.

7. **Do not re-enter:** Never go back into a burning building to collect belongings.

8. **Warn others:** Alert people nearby while moving to safety.

9. **Avoid electrical hazards:** Never pour water on electrical equipment that may still be live.

10. **Wait for firefighters:** Follow instructions from emergency personnel.

11. **Do not fight a large fire:** Use a fire extinguisher only if you are trained, the fire is small, and you have a clear escape route.
""")

st.subheader(
    "Emergency Contact Numbers"
)

st.markdown("""
- 🚒 **Fire Services:** 101
- 🚨 **National Emergency Response:** 112
""")


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Fire & Smoke Detection System | VGG16 Transfer Learning | "
    "TensorFlow | Grad-CAM | Streamlit"
)