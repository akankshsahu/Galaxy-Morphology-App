import tensorflow as tf, os
from tensorflow.keras import layers, models

DATA='data/prepared'
BATCH=16; IMG=128; EPOCHS=3

train = tf.keras.utils.image_dataset_from_directory(DATA, image_size=(IMG,IMG), batch_size=BATCH, validation_split=0.2, subset='training', seed=42)
val   = tf.keras.utils.image_dataset_from_directory(DATA, image_size=(IMG,IMG), batch_size=BATCH, validation_split=0.2, subset='validation', seed=42)

base = tf.keras.applications.MobileNetV2(input_shape=(IMG,IMG,3), include_top=False, weights='imagenet')
base.trainable = False

model = models.Sequential([
    layers.Rescaling(1./255),
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dense(64, activation='relu'),
    layers.Dense(len(train.class_names), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(train, validation_data=val, epochs=EPOCHS)
os.makedirs('models', exist_ok=True)
model.save('models/transfer.keras')
print('Saved models/transfer.keras')
