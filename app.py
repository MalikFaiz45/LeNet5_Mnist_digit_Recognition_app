from pathlib import Path
import io
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "lenet5_mnist.keras"

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_IMAGE_SIDE = 4096
ALLOWED_FORMATS = {"PNG", "JPEG", "BMP", "TIFF"}

st.set_page_config(
    page_title="LeNet-5 MNIST Digit Recognizer",
    page_icon="🔢",
    layout="centered",
)

st.title("🔢 LeNet-5 MNIST Digit Recognizer")
st.write(
    "Upload a **grayscale** image of one handwritten digit (0–9). "
    "This demo uses a LeNet-5-style CNN trained on MNIST."
)

@st.cache_resource
def load_trained_model():
    # Load only a trusted model file created by this project's training script.
    return tf.keras.models.load_model(MODEL_PATH, compile=False, safe_mode=True)

if not MODEL_PATH.is_file():
    st.error("The trained model file is missing.")
    st.markdown(
        """
        **Train the model first:**
        1. Open CMD in this project folder.
        2. Activate your virtual environment if you created one.
        3. Run `python train.py`.
        4. When training finishes, this file should exist:
           `lenet5_mnist.keras`
        """
    )
    st.stop()

try:
    model = load_trained_model()
except Exception as exc:
    st.error("Could not load the model. Check that `lenet5_mnist.keras` is valid.")
    st.caption(f"Technical detail: {type(exc).__name__}")
    st.stop()

uploaded_file = st.file_uploader(
    "Choose a grayscale image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    help="Maximum 5 MB. RGB/RGBA images are intentionally rejected.",
)

def preprocess_grayscale_image(file_bytes):
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("File is larger than the 5 MB limit.")

    try:
        with Image.open(io.BytesIO(file_bytes)) as image:
            actual_format = (image.format or "").upper()
            if actual_format not in ALLOWED_FORMATS:
                raise ValueError("Unsupported image format.")
            image.verify()

        # Reopen after verify() and inspect actual decoded mode and dimensions.
        with Image.open(io.BytesIO(file_bytes)) as image:
            if image.mode not in ("L", "1"):
                raise ValueError(
                    f"This image is {image.mode}. Please upload a grayscale (L-mode) image; "
                    "RGB and RGBA are not accepted."
                )

            width, height = image.size
            if width < 1 or height < 1:
                raise ValueError("Image has invalid dimensions.")
            if width > MAX_IMAGE_SIDE or height > MAX_IMAGE_SIDE:
                raise ValueError("Image dimensions exceed the 4096-pixel limit.")
            if width * height > 16_000_000:
                raise ValueError("Image contains too many pixels.")

            image = image.convert("L")
            image = image.resize((28, 28), Image.Resampling.LANCZOS)
            pixels = np.asarray(image, dtype=np.float32) / 255.0

    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is not a valid readable image.") from exc

    # MNIST convention: dark background, bright digit. If border is mostly
    # bright (typical white background), invert as a simple convenience.
    border = np.concatenate([
        pixels[0, :], pixels[-1, :], pixels[:, 0], pixels[:, -1]
    ])
    if float(np.mean(border)) > 0.5:
        pixels = 1.0 - pixels

    padded = np.pad(pixels, ((2, 2), (2, 2)), mode="constant")
    input_tensor = padded[np.newaxis, ..., np.newaxis]

    if input_tensor.shape != (1, 32, 32, 1):
        raise ValueError("Preprocessing produced an unexpected input shape.")
    if not np.isfinite(input_tensor).all():
        raise ValueError("Image contains invalid numeric values.")

    return input_tensor, pixels

if uploaded_file is not None:
    raw = uploaded_file.getvalue()
    try:
        input_tensor, preview = preprocess_grayscale_image(raw)
        st.image(preview, caption="Processed 28×28 grayscale image", width=180)

        if st.button("Predict digit", type="primary"):
            probabilities = model.predict(input_tensor, verbose=0)
            if probabilities.shape != (1, 10) or not np.isfinite(probabilities).all():
                st.error("Model returned an invalid prediction.")
                st.stop()

            predicted_digit = int(np.argmax(probabilities[0]))
            confidence = float(probabilities[0, predicted_digit])

            st.subheader(f"Predicted digit: {predicted_digit}")
            st.metric("Model probability for this class", f"{confidence:.1%}")
            st.bar_chart(
                {str(i): float(probabilities[0, i]) for i in range(10)}
            )
            st.warning(
                "The probability is not guaranteed to be calibrated confidence. "
                "This educational MNIST model may perform poorly on unusual handwriting "
                "or images unlike MNIST."
            )
    except ValueError as exc:
        st.error(str(exc))
