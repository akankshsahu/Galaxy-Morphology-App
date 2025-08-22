# Galaxy Morphology Classification (Galaxy Zoo) — CNN + App

**Goal:** Classify galaxies (spiral, elliptical, irregular) using CNNs and deploy a Streamlit image upload app.

**Summary:** This project focused on galaxy morphology classification using a deep learning approach with Convolutional Neural Networks (CNNs) and computer vision techniques. A dataset of 61,560 labeled galaxy images was used to train and validate the model.

The workflow included:

Data preprocessing & augmentation: images were rescaled and augmented (random flips, rotations, zoom) to improve generalization.

CNN architecture: a sequential model with progressively deeper convolutional layers (32, 64, 128, and 256 filters), batch normalization, max-pooling, and dropout regularization to reduce overfitting. Dense layers followed the convolutional base to capture high-level features before classification.

Training methods: early stopping with patience to prevent premature termination, class weighting to balance the dataset, and an adaptive learning rate for stable convergence. The model was trained over multiple iterations until validation loss stabilized.

Evaluation metrics: the final model achieved an accuracy of 0.756 and a loss of 0.383 on the validation set.

To enhance interpretability and validation:

A confusion matrix (confusion_matrix.png) was generated to visualize classification performance across classes.

The model architecture diagram (cnn_architecture.png) was exported to document the CNN design.

A feature map visualization (feature_map.png) was created to illustrate intermediate representations learned by the CNN, highlighting how filters progressively detect edges, textures, and morphological patterns of galaxies.

This project highlights practical applications of computer vision, CNNs, and explainable AI in astronomy, demonstrating how deep learning can effectively classify large-scale morphology datasets.
## Run this in Terminal for your convenience
```bash
pip install -r requirements.txt
# 1) Put Galaxy Zoo images into data/raw/ (or run with synthetic samples)
# 2) Prepare dataset (creates train/val folders or TFRecords)
python src/prepare_data.py

# 3) Train baseline CNN
python src/train_cnn.py

# 4) (Optional) Transfer learning
python src/train_transfer.py

# 5) Evaluate + confusion matrix
python src/evaluate.py

# 6) Run app
streamlit run src/app.py

# 7) If desired, run visualization, though that should automatically proceed with train_cnn.py
python run src/visualize_cnn.py
```
Note: If dataset not present, scripts create a tiny synthetic image set so the pipeline runs end-to-end.
