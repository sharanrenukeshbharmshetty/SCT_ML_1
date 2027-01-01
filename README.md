# House Price Prediction Using Linear Regression

[![Python & Notebook Checks](https://github.com/sharanrenukeshbharmshetty/SCT_ML_1/actions/workflows/ci.yml/badge.svg)](https://github.com/sharanrenukeshbharmshetty/SCT_ML_1/actions/workflows/ci.yml)

## About the Project

This project was completed as part of my Machine Learning Internship at SkillCraft Technology.

The goal of this project is to predict house prices using a Linear Regression model based on factors such as square footage, number of bedrooms, and number of bathrooms. Through this project, I explored how machine learning can be used to analyze housing data and make price predictions.

## What I Did

* Loaded and explored the housing dataset
* Cleaned and prepared the data for training
* Selected relevant features for prediction
* Trained a Linear Regression model using Scikit-Learn
* Evaluated the model's performance
* Generated house price predictions

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* Jupyter Notebook

## Features Used for Prediction

* Square Footage
* Number of Bedrooms
* Number of Bathrooms

## What I Learned

This project helped me understand:

* The basics of supervised machine learning
* How Linear Regression works
* Data preprocessing and feature selection
* Model training and evaluation
* Making predictions using real-world data

## Project Structure

* `house_price_linear_regression.py` — Baseline Linear Regression training and evaluation script
* `house_price_advanced_ml.py` — Advanced regression modeling script
* `house_price_advanced_ml.ipynb` — Interactive Jupyter Notebook analysis
* `house-price-dashboard/` — React + Vite dashboard (`start_dashboard.bat` launcher)
* `house-prices-advanced-regression-techniques/` — Housing dataset files
* `ml_output/` & `ml_output_advanced/` — Generated model plots and evaluation outputs
* `README.md` — Project documentation

## Running Locally

1. Run either training and evaluation script:
   ```bash
   python house_price_linear_regression.py
   # or the full multi-model pipeline
   python house_price_advanced_ml.py
   ```
2. Launch the visualization dashboard (`http://localhost:5173`):
   ```bash
   cd house-price-dashboard
   npm install
   npm run dev
   ```
   On Windows, you can also run `start_dashboard.bat`.

## Output Artifacts

* **`ml_output/`** — Baseline Linear Regression outputs (11 diagnostic plots including correlation heatmap, residual analysis, and learning curve, plus `submission_linear_regression.csv`).
* **`ml_output_advanced/`** — Advanced multi-model outputs (16 plots including SHAP feature importance, CV leaderboard, and final dashboard, plus `submission_stacking_ensemble.csv`).

## Advanced Pipeline Summary (`house_price_advanced_ml.py`)

* Loads the full housing dataset (81 features, 1,460 rows) with imputation, encoding, scaling, and log-transform preprocessing.
* Engineers 20+ features and evaluates 8 models: Linear Regression, Ridge, Lasso, ElasticNet, Random Forest, Gradient Boosting, XGBoost, and LightGBM.
* Applies `RandomizedSearchCV` hyperparameter tuning, a Stacking Ensemble, and SHAP interpretability plots.

## Baseline Features (`house_price_linear_regression.py`)

* `GrLivArea` — Above-grade living area (sq ft)
* `TotalBsmtSF` — Total basement area (sq ft)
* `1stFlrSF` — First floor area (sq ft)
* `BedroomAbvGr` — Bedrooms above grade
* `FullBath` / `HalfBath` / `BsmtFullBath` — Full, half, and basement full bathrooms
* `TotRmsAbvGrd` — Total rooms above grade

## Conclusion

Building this project gave me hands-on experience with machine learning and predictive modeling. It was a great opportunity to apply theoretical concepts to a real-world problem and strengthen my Python and data science skills.

## Internship

Machine Learning Internship – SkillCraft Technology

**Author:** SharanRenukeshBharmshetty.
