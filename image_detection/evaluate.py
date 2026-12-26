from pathlib import Path
import tensorflow as tf

FOLDER = Path(__file__).parent

model = tf.keras.models.load_model(FOLDER / "image_detection_model.keras")
test_data = tf.keras.utils.image_dataset_from_directory(
    FOLDER / "data" / "test",
    image_size=(224, 224),
    batch_size=32,
    label_mode="binary",
)

loss, accuracy = model.evaluate(test_data)
print(f"Test accuracy: {accuracy * 100:.2f}%")