# Solar Panel Defect Detection (Clean vs. Dusty) using DIP & CNN

A Digital Image Processing (DIP) project that classifies solar panel images as **Clean** or **Dusty** by combining classical image enhancement techniques with a Convolutional Neural Network (CNN).

## Dataset
- **Source:** [Solar Panels Dirt Detection (Kaggle)](https://www.kaggle.com/datasets/malkamahira/solar-panels-dirt-detection)
- **Classes:**
  - `Clean`: 652 images
  - `Dusty`: 535 images
  - **Total:** 1,187 images
- **Split:** 70% Training / 20% Validation / 10% Testing (119 test images)

## Digital Image Processing (DIP) Pipeline
Before feeding images into the CNN, each image undergoes:
1. **Resizing:** Standardized to `224 × 224` pixels.
2. **Gaussian Blur (`3×3` kernel):** Reduces high-frequency noise.
3. **CLAHE (LAB color space):** Enhances local contrast (`clipLimit=2.0`, `tileGridSize=(8, 8)`) so dust and dirt particles stand out more clearly.
4. **Normalization:** Scaled pixel values to `[0, 1]`.

### Preprocessing Preview (Before vs. After)
![DIP Preprocessing Preview](preprocessing_preview.png)

## Model Architecture
A custom **CNN** built with TensorFlow/Keras:
- Data Augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`)
- 3 × (`Conv2D` → `MaxPooling2D`) blocks (32, 64, 128 filters)
- `Flatten` → `Dense(128, relu)` → `Dropout(0.5)` → `Dense(1, sigmoid)`
- **Optimizer:** Adam | **Loss:** Binary Crossentropy

## Results

### Training & Validation Curves
![Training and Validation Curves](training_curves.png)

### Confusion Matrix (Test Set)
![Confusion Matrix](confusion_matrix.png)

### Sample Predictions
![Sample Predictions](sample_predictions.png)

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Clean** | 0.78 | 0.92 | 0.85 | 65 |
| **Dusty** | 0.88 | 0.69 | 0.77 | 54 |
| **Accuracy** | | | **0.82** | **119** |
| **Macro Avg** | 0.83 | 0.80 | 0.81 | 119 |
| **Weighted Avg** | 0.83 | 0.82 | 0.81 | 119 |

**Key Observations:**
- **Overall Test Accuracy:** 82% (97 out of 119 test images correctly classified).
- **Clean Panels:** High recall (**0.92**), correctly identifying 60 out of 65 clean panels.
- **Dusty Panels:** High precision (**0.88**)—when the model flags a panel as dusty, it is usually right—with 37 out of 54 dusty panels detected.

## Saved Model
- **Trained Model:** [solar_panel_cnn_model.keras (Google Drive)](https://drive.google.com/file/d/1hIsWo_BApbUL1nOelVRUsbf_yZTUMwLU/view?usp=sharing)

## How to Run
1. Open `solar_panel_defect_detection_dip.ipynb` in **Google Colab**.
2. Enable GPU: **Runtime → Change runtime type → T4 GPU**.
3. Run the cells from top to bottom. The dataset is downloaded automatically via `kagglehub`.

## Tech Stack
- Python, Google Colab (T4 GPU)
- OpenCV, NumPy, Matplotlib, Seaborn
- TensorFlow / Keras, Scikit-learn
