import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2, preprocess_input, decode_predictions)

# Pretrained model load karo
model = MobileNetV2(weights="imagenet")

# Image kholo aur model ke size mein badlo
img = Image.open("test.jpg").convert("RGB").resize((224, 224))
x = preprocess_input(np.expand_dims(np.array(img, dtype="float32"), 0))

# Top 3 guesses dikhao
for _, label, score in decode_predictions(model.predict(x), top=3)[0]:
    print(f"{label}: {score * 100:.1f}%")