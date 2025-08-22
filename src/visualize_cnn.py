import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.utils import plot_model
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

MODEL_PATH = 'models/cnn.keras'   # your trained CNN
IMG_PATH = 'data/prepared/spiral/100813.jpg'  # change to your test image
NUM_FEATURE_MAPS = 16  # first N filters to visualize

model = load_model(MODEL_PATH)
print(model.summary())
_ = model.predict(np.zeros((1, 64, 64, 3)))

plot_model(model, to_file='cnn_architecture.png', show_shapes=True, show_layer_names=True)
print("Saved CNN architecture diagram as cnn_architecture.png")


img = image.load_img(IMG_PATH, target_size=(64,64))
img_array = image.img_to_array(img)/255.0
img_array_exp = np.expand_dims(img_array, axis=0)

layer_outputs = [layer.output for layer in model.layers if 'conv' in layer.name]
activation_model = Model(inputs=model.layers[0].input, outputs=layer_outputs)
activations = activation_model.predict(img_array_exp)

first_layer_activation = activations[0]
plt.figure(figsize=(15,15))
for i in range(min(NUM_FEATURE_MAPS, first_layer_activation.shape[-1])):
    plt.subplot(4,4,i+1)
    plt.imshow(first_layer_activation[0,:,:,i], cmap='viridis')
    plt.axis('off')
plt.suptitle("Feature Maps - First Conv Layer")
plt.tight_layout()
plt.savefig("feature_maps.png")
plt.show()
print("Saved feature maps as feature_maps.png")

last_conv_layer = [l for l in model.layers if 'conv' in l.name][-1]
grad_model = Model([model.inputs], [last_conv_layer.output, model.output])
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

plt.imshow(img)
plt.imshow(heatmap.numpy(), cmap='viridis', alpha=0.5)  # alpha for transparency
plt.title(f"Grad-CAM - Predicted Class: {predicted_class.numpy()}")
plt.axis('off')
plt.savefig("gradcam_overlay.png")
plt.show()
print("Saved Grad-CAM overlay as gradcam_overlay.png")

val_data = tf.keras.utils.image_dataset_from_directory(
    "data/prepared",
    image_size=(64, 64),
    batch_size=16,
    validation_split=0.2,
    subset="validation",
    seed=42,
    shuffle=False
)

class_names = val_data.class_names
y_true = np.concatenate([y for x, y in val_data], axis=0)
y_pred_probs = model.predict(val_data)
y_pred = np.argmax(y_pred_probs, axis=1)

cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

plt.figure(figsize=(6, 6))
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()
print("Saved confusion matrix as confusion_matrix.png")
