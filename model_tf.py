import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

BATCH_SIZE = 32
IMG_SIZE = (224, 224)
TRAIN_DIR = r"C:\Users\karol\Desktop\data3a\training"
VAL_DIR = r"C:\Users\karol\Desktop\data3a\validation"

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, shuffle=True, batch_size=BATCH_SIZE, image_size=IMG_SIZE,
    label_mode='categorical', crop_to_aspect_ratio=True
)
val_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR, shuffle=False, batch_size=BATCH_SIZE, image_size=IMG_SIZE,
    label_mode='categorical', crop_to_aspect_ratio=True
)

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().prefetch(buffer_size=AUTOTUNE)
val_dataset = val_dataset.cache().prefetch(buffer_size=AUTOTUNE)
data_augmentation = tf.keras.Sequential([
  layers.RandomFlip('horizontal'),
  layers.RandomRotation(0.1),
  layers.RandomZoom(0.1),
])

base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False
inputs = tf.keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(3, activation='softmax')(x)
model = tf.keras.Model(inputs, outputs)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss='categorical_crossentropy', metrics=['accuracy'])

early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

print("\n--- FAZA 1: Trening początkowy ---")
model.fit(train_dataset, validation_data=val_dataset, epochs=10, callbacks=[early_stopping])
print("\n--- FAZA 2: Fine-Tuning ---")
base_model.trainable = True

for layer in base_model.layers[:100]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
              loss='categorical_crossentropy', metrics=['accuracy'])

early_stopping_fine = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
history_fine = model.fit(train_dataset, validation_data=val_dataset, epochs=15, callbacks=[early_stopping_fine])
model.save("car_damage_model_v2.keras")
print("\nModel po Fine-Tuningu zapisany pomyślnie!")