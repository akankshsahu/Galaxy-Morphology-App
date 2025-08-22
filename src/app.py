import streamlit as st, tensorflow as tf, numpy as np
from PIL import Image

st.title('🔭 Galaxy Classifier')
st.write('Upload a galaxy image to predict its morphology.')

model = tf.keras.models.load_model('models/cnn.keras')
class_names = ['elliptical','irregular','spiral']  # adjust to match your dataset order

img_file = st.file_uploader('Choose an image', type=['png','jpg','jpeg'])
if img_file:
    img = Image.open(img_file).convert('RGB').resize((64,64))
    arr = np.array(img)/255.0
    pred = model.predict(arr[None,...])[0]
    idx = pred.argmax()
    st.image(img, caption=f'Prediction: {class_names[idx]} (confidence {pred[idx]:.2f})')
