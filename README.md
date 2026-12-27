# W3D2 — Logistic Regression & Classification

Hands-on classification practical using two real datasets bundled locally:
- Wisconsin Diagnostic Breast Cancer: binary classification
- Iris: three-class classification

The exercise is educational only and is not a medical diagnostic tool.

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run
```powershell
python src/train.py
```
Outputs are saved under `outputs/`:
- `binary_metrics.csv` and `binary_confusion_matrix.png`
- `binary_roc_curve.png`
- `binary_coefficients.csv`
- `iris_model_comparison.csv`
- `iris_confusion_matrix_ovr.png` and `iris_confusion_matrix_multinomial.png`

## What the script does
1. Fits binary `LogisticRegression` and prints coefficients and intercept.
2. Reports confusion matrix, accuracy, precision, recall, F1 and ROC-AUC.
3. Saves a confusion-matrix heatmap and ROC curve with AUC.
4. Fits Iris multiclass logistic regression using One-vs-Rest and multinomial
   (softmax) strategies and compares accuracy, precision, recall, F1 and
   confusion matrices.
5. Uses pipelines so standardization is fitted only on training data.

Note: Recent scikit-learn versions use `multi_class="multinomial"` for softmax.
The `multi_class` parameter is deprecated in newer versions; this project uses
`solver="lbfgs"` and `multi_class="multinomial"` when supported, with a compatible
fallback if the installed version has removed that argument. The OVR model uses
`OneVsRestClassifier(LogisticRegression(...))`.

## Git tasks
Replace `YOUR_NAME` with your name/username:
```bash
git checkout -b feat/aiml-W3-YOUR_NAME
git add .
git commit -m "feat: add binary and multiclass logistic regression practical"
git add outputs README.md
git commit -m "feat: logistic regression — train, evaluate, classify"
git push -u origin feat/aiml-W3-YOUR_NAME
```
Copy this folder into your public GitHub repository before running the Git commands.
