# Alzheimer MRI Classification

TensorFlow image-classification project for four Alzheimer MRI classes:
`MildDemented`, `ModerateDemented`, `NonDemented`, and `VeryMildDemented`.

## Project Layout

- `code/app.py` is the Streamlit demo app for classifying uploaded MRI scans.
- `code/train.py` trains an EfficientNetB0 transfer-learning model.
- `code/plot.py` loads the saved model and prints a classification report plus confusion matrix.
- `dataset/train/` and `dataset/val/` contain the class-folder image dataset.
- `models/` stores the exported Keras models.

## Demo Images

These are copied samples you can embed in docs or screenshots:

- MildDemented: `assets/demo/mild-demented.jpg`
- ModerateDemented: `assets/demo/moderate-demented.jpg`
- VeryMildDemented: `assets/demo/very-mild-demented.jpg`
- NonDemented: `assets/demo/non-demented.jpg`

![MildDemented](assets/demo/mild-demented.jpg)
![ModerateDemented](assets/demo/moderate-demented.jpg)
![VeryMildDemented](assets/demo/very-mild-demented.jpg)
![NonDemented](assets/demo/non-demented.jpg)

## Run

Use the bundled virtual environment:

```powershell
.venv\Scripts\python.exe -m streamlit run code\app.py
```

To retrain the model:

```powershell
.venv\Scripts\python.exe code\train.py
```

To evaluate the exported model:

```powershell
.venv\Scripts\python.exe code\plot.py
```

## Notes

- The training script now resolves all paths from the project root, so it works from this Windows workspace without WSL-specific paths.
- `plot.py` uses the saved model in `models/alzheimer_final_99.keras` by default.
- The Streamlit app loads the final model from `models/alzheimer_final_99.keras` and can fall back to the class labels in the dataset if needed.