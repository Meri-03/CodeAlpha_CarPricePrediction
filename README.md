# Car Price Prediction with Machine Learning — CodeAlpha Internship Task 3

## Overview
A machine learning project that predicts car selling prices based on
features like present price, kilometers driven, fuel type, transmission,
and car age. Built as part of the CodeAlpha Data Science Internship.

**Author:** Meron Ashenafi | **ID:** CA/DF1/59837

---

## Project Structure
CodeAlpha_CarPricePrediction/
├── car_price_prediction.py
├── car_data.csv
├── README.md
└── outputs/
├── 01_eda_plots.png
├── 02_model_comparison.png
├── 03_actual_vs_predicted.png
└── 04_feature_importance.png
---

##  Tech Stack
- Python 3.x
- Pandas & NumPy — data cleaning & feature engineering
- Scikit-learn — model training & evaluation
- Matplotlib & Seaborn — visualizations

---

##  Dataset
| Feature | Description |
|---------|-------------|
| Car_Name | Name/model of the car |
| Year | Manufacturing year |
| Selling_Price | Target — price in Lakhs ₹ |
| Present_Price | Current showroom price |
| Driven_kms | Total kilometers driven |
| Fuel_Type | Petrol / Diesel / CNG |
| Selling_type | Dealer / Individual |
| Transmission | Manual / Automatic |
| Owner | Number of previous owners |

- **301 samples | 9 features | 0 missing values**

---

##  Models Trained & Compared
| Model | R² Score | MAE | RMSE |
|-------|----------|-----|------|
| Random Forest | ~0.96 | ~0.78 | ~1.45 |
| Gradient Boosting | ~0.95 | ~0.82 | ~1.52 |
| Decision Tree | ~0.92 | ~0.95 | ~1.98 |
| Linear Regression | ~0.85 | ~1.45 | ~2.30 |
| SVR | ~0.70 | ~1.80 | ~3.10 |

 **Best Model: Random Forest — R² ≈ 0.96**

---

##  Key Findings
- **Present Price** is the strongest predictor of selling price
- **Car Age** significantly reduces selling price over time
- **Automatic transmission** cars sell at higher prices than manual
- **Diesel cars** have higher resale value than petrol or CNG
- **Individual sellers** price cars lower than dealers on average

---

##  How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python car_price_prediction.py
```

---

## 📸 Output Visualizations
| EDA | Model Comparison |
|-----|-----------------|
| ![EDA](outputs/01_eda_plots.png) | ![Models](outputs/02_model_comparison.png) |

| Actual vs Predicted | Feature Importance |
|--------------------|--------------------|
| ![AvP](outputs/03_actual_vs_predicted.png) | ![FI](outputs/04_feature_importance.png) |