# 🚗 Car Mileage (MPG) Predictor

A machine learning web app that predicts a car's fuel efficiency (miles per gallon) from its specifications, built with scikit-learn and Streamlit.

🔗 **Live demo:** _add your Streamlit link here_

## 📌 Features
- Predicts MPG from 5 inputs: cylinders, displacement, horsepower, weight, acceleration
- Simple web interface: type in the values and get the result
- Shows the result in both mpg and km/L
- Warns when your input is outside the range the model was trained on

## 🧠 Model
- **Dataset:** seaborn `mpg` dataset
- **Preprocessing:** missing `horsepower` values filled with the median
- **Pipeline:** `StandardScaler` → `PolynomialFeatures(degree=2)` → `Ridge(alpha=10)`
- **Split:** 80% train / 20% test (`random_state=42`)

| Model | R² score (test) |
|---|---|
| Linear Regression | 0.726 |
| Polynomial (degree 2) | 0.782 |
| Polynomial + Ridge | **0.794** |

The scaler lives inside the pipeline, so raw values can be passed straight to the model.

## 🗂️ Project structure
```
├── app.py              # Streamlit web app
├── Model_train.ipynb   # Training notebook
├── requirements.txt    # Dependencies
└── README.md
```

## ▶️ Run locally

```bash
git clone https://github.com/YOUR_USERNAME/mpg-predictor.git
cd mpg-predictor
python -m venv env
env\Scripts\activate          # Windows  (Mac/Linux: source env/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The first run trains the model and saves it as `mpg_model_v2.joblib`. Later runs load the saved file.

## 🛠️ Tech stack
Python · scikit-learn · pandas · seaborn · Streamlit

## 🚀 Possible improvements
- Add `model_year` and `origin` as features
- Cross-validation and hyperparameter tuning (`RidgeCV` / `GridSearchCV`)
- Report MAE / RMSE along with R²

