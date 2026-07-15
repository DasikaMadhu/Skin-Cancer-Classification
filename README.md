# Skin Cancer Classification (CNN)

Summary
- This repository contains a Jupyter notebook `skin_cancer_classification_cnn.ipynb` that trains and evaluates convolutional neural networks for multi-class skin lesion classification (7 classes). It includes data loading, EDA, preprocessing, model definitions (custom CNN and transfer-learning examples), training, evaluation, inference, and Grad-CAM visualization.

What the notebook does (high-level, no code included)
1. Imports required Python libraries for data processing, modeling, and visualization (TensorFlow/Keras, NumPy, pandas, matplotlib, scikit-learn, imbalanced-learn, OpenCV).
2. Loads an image dataset (`hmnist_28_28_RGB.csv`) and metadata (`HAM10000_metadata.csv`), inspects basic properties, and visualizes class distributions and demographics.
3. Handles class imbalance using oversampling and prepares image tensors with shape (28, 28, 3). Labels are one-hot encoded for training.
4. Standardizes pixel values and splits data into training and test sets.
5. Defines a custom convolutional block and assembles a custom CNN model; also includes transfer learning examples using ResNet/VGG/EfficientNet backbones.
6. Compiles models with appropriate loss and metrics (categorical crossentropy, accuracy, precision, recall, AUC, TP/TN/FP/FN) and trains them with callbacks (ModelCheckpoint, learning-rate scheduler, optional augmentation with ImageDataGenerator).
7. Evaluates trained models on test data; saves model weights and training history CSVs; plots learning curves and confusion matrices.
8. Provides multiple inference/visualization cells that load example images, run predictions, plot predicted probabilities, and optionally visualize Grad-CAM heatmaps for interpretability.

Prerequisites
- Python 3.8+ (or compatible)
- Libraries: tensorflow, numpy, pandas, matplotlib, seaborn, scikit-learn, imbalanced-learn, opencv-python, scikit-image
- Recommended: GPU with CUDA/cuDNN for training large models (ResNet/EfficientNet) to reduce runtime

Files expected by the notebook
- `hmnist_28_28_RGB.csv` — dataset with flattened RGB pixels and a `label` column
- `HAM10000_metadata.csv` — tabular metadata for EDA
- `HAM10000_images_part_1/` — folder with image files used for inference and visualization


- Open the notebook and run cells sequentially. Recommended workflow:
  1. Run the import and data-loading cells to ensure files are found.
  2. Run preprocessing and model-definition cells to confirm the model builds (cell that prints `model.summary()`).
  3. Run a short training test (set `epochs=1` and smaller `batch_size`) to verify `fit` runs end-to-end.
  4. Run inference and visualization cells on a few sample images to validate outputs.

Notes & troubleshooting
- If you plan to train for many epochs on the full dataset, prefer running on a machine with a GPU. CPU training for large models will be very slow.
- If any data files are missing, the notebook will raise file-not-found errors at the data-loading cells — ensure paths are correct.
- The notebook uses channels-last image format `(height, width, channels)`.
- Grad-CAM cell expects a pretrained classification model with a named convolutional layer like `block5_conv3` for VGG-type models; edit the `layer_name` if using different backbones.

Outputs produced by the notebook
- Saved models: e.g., `CNN0.h5`, `best_model.h5`, `best_Resnet.h5`, and `best_model_weights.h5` (weights)
- Training logs: CSV files containing training/validation metrics (e.g., `CNN0.csv`)
- Plots: model architecture PNGs, accuracy/loss curves, confusion matrix, Grad-CAM overlays