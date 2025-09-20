import tensorflow as tf
from tensorflow.keras import layers, models

# -------------------------
# Load dataset and resize all images
# -------------------------
train_ds = tf.keras.utils.image_dataset_from_directory(
    "data",                  # path to your dataset folder
    image_size=(224,224),   # resize all images to 128x128
    batch_size=32,
    shuffle=True
)

# Save class names BEFORE mapping
class_names = train_ds.class_names
print("Classes found:", class_names)

# Normalize pixel values
normalization_layer = layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))

# -------------------------
# Build CNN model
# -------------------------
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(224, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(224, activation='relu'),
    layers.Dense(len(class_names), activation='softmax')  # use saved class_names
])

# -------------------------
# Compile model
# -------------------------
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------
# Train model
# -------------------------
model.fit(train_ds, epochs=10)

# -------------------------
# Save the model
# -------------------------
model.save("smart_scrap_model.h5")
print("Model training complete and saved as smart_scrap_model.h5")
