import tensorflow as tf, numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

DATA='data/prepared'
model_path='models/cnn.keras'
ds = tf.keras.utils.image_dataset_from_directory(DATA, image_size=(64,64), batch_size=32, shuffle=False)
y_true = np.concatenate([y.numpy() for _,y in ds])
model = tf.keras.models.load_model(model_path)
y_pred = model.predict(ds).argmax(axis=1)
cm = confusion_matrix(y_true, y_pred)
print(cm)
try:
    disp = ConfusionMatrixDisplay(cm, display_labels=ds.class_names)
    disp.plot()
    plt.savefig('confusion_matrix.png', bbox_inches='tight')
    print('Saved confusion_matrix.png')
except Exception as e:
    print('Plot failed:', e)
