from pathlib import Path
import numpy as np
import tensorflow as tf

FOLDER = Path(__file__).parent
MODEL_PATH = FOLDER / "mobilenet_model.keras"
IMAGE_PATH = FOLDER / "test.jpg"

if not IMAGE_PATH.exists():
    print("Image not found!")
    raise SystemExit

model = tf.keras.models.load_model(MODEL_PATH)

img = tf.keras.utils.load_img(IMAGE_PATH, target_size=(224, 224))
img_array = tf.keras.utils.img_to_array(img)
# 255 se divide nahi karna, model khud karta hai
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array, verbose=0)[0][0]

if prediction >= 0.5:
    print("REAL IMAGE")
    print(f"Confidence: {prediction * 100:.2f}%")
else:
    print("AI-GENERATED IMAGE")
    print(f"Confidence: {(1 - prediction) * 100:.2f}%")
