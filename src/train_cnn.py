# train_cnn.py
import tensorflow as tf, os
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.utils import plot_model
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ---- Config ----
DATA = 'data/prepared'
BATCH = 16
IMG = 64
EPOCHS = 30  # increased for better learning
TEST_IMG_PATH = 'data/prepared/spiral/100813.jpg'  # change to your test image

# ---- Load datasets ----
train = tf.keras.utils.image_dataset_from_directory(
    DATA, image_size=(IMG, IMG), batch_size=BATCH,
    validation_split=0.2, subset='training', seed=42
)
val = tf.keras.utils.image_dataset_from_directory(
    DATA, image_size=(IMG, IMG), batch_size=BATCH,
    validation_split=0.2, subset='validation', seed=42
)
num_classes = len(train.class_names)

# ---- Compute class weights ----
train_labels = np.concatenate([y.numpy() for _, y in train])
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
class_weight_dict = dict(enumerate(class_weights))

# ---- Data augmentation ----
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip('horizontal'),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1)
])

# ---- Build CNN ----
model = models.Sequential([
    data_augmentation,
    layers.Rescaling(1./255, input_shape=(IMG, IMG, 3)),

    layers.Conv2D(32,3,padding='same'), layers.BatchNormalization(), layers.Activation('relu'),
    layers.MaxPooling2D(), layers.Dropout(0.2),

    layers.Conv2D(64,3,padding='same'), layers.BatchNormalization(), layers.Activation('relu'),
    layers.MaxPooling2D(), layers.Dropout(0.2),

    layers.Conv2D(128,3,padding='same'), layers.BatchNormalization(), layers.Activation('relu'),
    layers.MaxPooling2D(), layers.Dropout(0.2),

    layers.Conv2D(256,3,padding='same'), layers.BatchNormalization(), layers.Activation('relu'),
    layers.MaxPooling2D(), layers.Dropout(0.3),

    layers.Flatten(), layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation="softmax")
])

# ---- Compile ----
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ---- Callbacks ----
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# ---- Train model ----
history = model.fit(
    train, validation_data=val,
    epochs=EPOCHS,
    class_weight=class_weight_dict,
    callbacks=[early_stop]
)

# ---- Save model ----
os.makedirs('models', exist_ok=True)
model.save('models/cnn.keras')
print('Saved models/cnn.keras')

# ---- Plot architecture ----
plot_model(model, to_file='cnn_architecture.png', show_shapes=True, show_layer_names=True)
print("Saved CNN architecture diagram as cnn_architecture.png")

# ---- Confusion Matrix ----
y_true, y_pred = [], []
for x_batch, y_batch in val:
    preds = np.argmax(model.predict(x_batch), axis=1)
    y_true.extend(y_batch.numpy())
    y_pred.extend(preds)
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=train.class_names)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.savefig('confusion_matrix.png')
plt.show()
print("Saved confusion_matrix.png")

# ---- Grad-CAM (in development)----
from tensorflow.keras.models import Model
img = image.load_img(TEST_IMG_PATH, target_size=(IMG, IMG))
img_array = image.img_to_array(img)/255.0
img_array_exp = np.expand_dims(img_array, axis=0)

# Last conv layer
last_conv_layer = [l for l in model.layers if 'conv' in l.name][-1]
grad_model = Model(inputs=model.input, outputs=[last_conv_layer.output, model.output])
with tf.GradientTape() as tape:
    conv_outputs, predictions = grad_model(img_array_exp)
    predicted_class = tf.argmax(predictions[0])
    loss = predictions[:, predicted_class]

grads = tape.gradient(loss, conv_outputs)
pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))
conv_outputs = conv_outputs[0]
heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
heatmap = np.maximum(heatmap, 0)
heatmap /= np.max(heatmap)

# Overlay
plt.imshow(img)
plt.imshow(heatmap.numpy(), cmap='viridis', alpha=0.5)
plt.title(f"Grad-CAM - Predicted Class: {predicted_class.numpy()}")
plt.axis('off')
plt.savefig('gradcam_overlay.png')
plt.show()
print("Saved gradcam_overlay.png")
