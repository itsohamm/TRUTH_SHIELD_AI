from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models

FOLDER = Path(__file__).parent

def load(subset):
    return tf.keras.utils.image_dataset_from_directory(
        FOLDER / "data" / "train", image_size=(224, 224),
        batch_size=32, label_mode="binary",
        validation_split=0.2, subset=subset, seed=42)

train_data = load("training").take(250)   # 8000 images
val_data = load("validation").take(50)    # 1600 images

base = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base.trainable = False

model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    layers.Rescaling(1 / 127.5, offset=-1),
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy",
              metrics=["accuracy"])
model.fit(train_data, validation_data=val_data, epochs=3)
model.save(FOLDER / "mobilenet_model.keras")
print("Model saved!")