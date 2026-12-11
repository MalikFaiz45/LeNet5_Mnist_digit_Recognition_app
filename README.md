# LeNet-5 MNIST Digit Recognition
<a href="https://digit-recognition-cv.streamlit.app/" target="_blank" rel="noopener noreferrer">Open Live Demo</a>
A learning project based on the uploaded Colab notebook. It trains a LeNet-5-style CNN on MNIST and provides a Streamlit interface for grayscale digit-image inference.

## Project contents

- `LeNet5_MNIST_Digit_Recognition.ipynb` — original full notebook, kept for learning.
- `train.py` — standalone Python training and evaluation script.
- `app.py` — Streamlit frontend.
- `requirements.txt` — Python dependencies.
- `Dockerfile` — optional container deployment.
- `.streamlit/config.toml` — Streamlit configuration.

## Important: the trained model is created by training

The project ZIP does **not** include `lenet5_mnist.keras` because the model must be trained first.

After training, the model file is created in this folder:

```text
lenet5_mnist.keras
```

The Streamlit app expects that exact filename.

## Run on Windows (CMD)

Open CMD in this folder and run:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
```

Training downloads MNIST, preprocesses the data, builds and trains the CNN, evaluates it, plots results, and saves:

- `best_lenet5.keras` — best checkpoint based on validation loss.
- `lenet5_mnist.keras` — final model saved after EarlyStopping restores the best weights.

Then start the frontend:

```cmd
python -m streamlit run app.py
```

Open the local URL shown in CMD, normally `http://localhost:8501`.

Stop Streamlit with `Ctrl+C`.

## Run training in Google Colab

1. Upload `train.py` to Colab.
2. Run `!pip install -r requirements.txt` if you uploaded the requirements file, or install the required packages.
3. Run `!python train.py`.
4. Download `lenet5_mnist.keras` from the Colab file panel.
5. Put it beside `app.py` on your computer.

The original notebook also includes a Colab download cell for its own model path.

## Model input pipeline

MNIST input:
- 28×28 grayscale
- Pixel values 0–255

Training preprocessing:
- Zero-pad 2 pixels on every side -> 32×32
- Convert to float32 and divide by 255 -> [0, 1]
- Add channel dimension -> `(N, 32, 32, 1)`

The frontend accepts grayscale image modes only and rejects RGB/RGBA. It resizes the uploaded grayscale image to 28×28, applies a simple background inversion heuristic if the border is bright, pads to 32×32, normalizes, and adds batch/channel dimensions.

This is a demonstration preprocessing method; arbitrary handwritten images may differ from MNIST and prediction quality is not guaranteed.

## Architecture

LeNet-5-style variant:
1. Input 32×32×1
2. Conv2D: 6 filters, 5×5, tanh
3. Average pooling 2×2
4. Conv2D: 16 filters, 5×5, tanh
5. Average pooling 2×2
6. Conv2D: 120 filters, 5×5, tanh
7. Flatten
8. Dense 84, tanh
9. Dense 10, softmax

This is a modern Keras LeNet-5-style architecture, not a bit-for-bit reproduction of every detail of the original 1998 network.

## Security notes

- The frontend limits uploads to 5 MB and checks decoded image format, grayscale mode, dimensions, and pixel count.
- RGB/RGBA uploads are intentionally rejected.
- Only load a model artifact that you trained or obtained from a trusted source.
- Do not expose secrets in code or repository.
- Softmax probability is not proof that a prediction is correct.
- This is an educational digit classifier, not a safety-critical system.

## GitHub

Do not commit:
- `.venv/`
- `__pycache__/`
- model checkpoints unless you intentionally want to publish the model
- private data or secrets

See `.gitignore`.
