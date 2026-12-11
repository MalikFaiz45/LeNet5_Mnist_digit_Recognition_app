# LeNet-5 MNIST Digit Recognition
# Extracted and cleaned from the uploaded Colab notebook.
# Run: python train.py
# This script trains the model, evaluates it, creates plots, and saves the model.

from pathlib import Path

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# 0. Environment information
print("TensorFlow:", tf.__version__)
print("Devices:", tf.config.list_physical_devices())

# Use the folder containing this script for output files.
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "lenet5_mnist.keras"
BEST_MODEL_PATH = PROJECT_DIR / "best_lenet5.keras"

# 1. Load the full MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

print("Train:", x_train.shape, y_train.shape)
print("Test:", x_test.shape, y_test.shape)

# Visualize sample images
plt.figure(figsize=(12, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")
plt.tight_layout()
plt.show()

# 2. Preprocessing: pad 28x28 to 32x32, normalize, add channel
# Padding adds 2 zero pixels to each side.
x_train = np.pad(
    x_train,
    ((0, 0), (2, 2), (2, 2)),
    mode="constant",
    constant_values=0
)
x_test = np.pad(
    x_test,
    ((0, 0), (2, 2), (2, 2)),
    mode="constant",
    constant_values=0
)

# Convert pixel values from 0..255 to 0..1
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Add grayscale channel: (N, 32, 32, 1)
x_train = x_train[..., np.newaxis]
x_test = x_test[..., np.newaxis]

print("Train input:", x_train.shape)
print("Test input:", x_test.shape)

# 3. Build LeNet-5-style CNN
model = models.Sequential([
    layers.Input(shape=(32, 32, 1)),

    # C1: 6 filters, 5x5
    layers.Conv2D(6, kernel_size=5, activation="tanh", padding="valid"),

    # S2: 2x2 average pooling
    layers.AveragePooling2D(pool_size=2, strides=2),

    # C3: 16 filters, 5x5
    layers.Conv2D(16, kernel_size=5, activation="tanh", padding="valid"),

    # S4: 2x2 average pooling
    layers.AveragePooling2D(pool_size=2, strides=2),

    # C5: 120 filters, 5x5 -> 1x1x120
    layers.Conv2D(120, kernel_size=5, activation="tanh", padding="valid"),

    layers.Flatten(),
    layers.Dense(84, activation="tanh"),
    layers.Dense(10, activation="softmax")
])

model.summary()

# 4. Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 5. Train
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    filepath=str(BEST_MODEL_PATH),
    monitor="val_loss",
    save_best_only=True
)

history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=128,
    validation_split=0.1,
    shuffle=True,
    callbacks=[early_stop, checkpoint]
)

# 6. Plot accuracy and loss
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

# 7. Evaluate on the held-out 10,000 test images
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=1)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")

# 8. Confusion matrix and classification report
probabilities = model.predict(x_test, batch_size=256, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("MNIST Confusion Matrix")
plt.show()

print(classification_report(y_test, y_pred, digits=4))

# 9. Show a single prediction
index = 25
pred = model.predict(x_test[index:index + 1], verbose=0)[0]
digit = int(np.argmax(pred))

plt.imshow(x_test[index].squeeze(), cmap="gray")
plt.title(f"Actual: {y_test[index]} | Predicted: {digit}")
plt.axis("off")
plt.show()

print("Predicted digit:", digit)
print("Probability:", float(pred[digit]))

# 10. Save the trained model beside this script
model.save(str(MODEL_PATH))
print(f"Saved model to: {MODEL_PATH}")
print(f"Best checkpoint saved to: {BEST_MODEL_PATH}")
