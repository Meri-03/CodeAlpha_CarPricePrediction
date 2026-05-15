# 5/15/2026
# CAR PRICE PREDICTION — CodeAlpha Data Science Internship Task 3
#  Meron Ashenafi | ID: CA/DF1/59837


# ── 1. IMPORTS ───────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

import os
os.makedirs("outputs", exist_ok=True)

sns.set_theme(style="whitegrid")
COLORS = ['#3498db','#e74c3c','#2ecc71','#f39c12','#9b59b6']


# ── 2. LOAD & EXPLORE ────────────────────────────────────────
df = pd.read_csv("car_ data.csv")
print("=" * 60)
print("     CAR PRICE PREDICTION — CodeAlpha Internship Task 3")
print("=" * 60)
print(f"\n Dataset Shape     : {df.shape}")
print(f" Car Models        : {df['Car_Name'].nunique()} unique")
print(f" Year Range        : {df['Year'].min()} – {df['Year'].max()}")
print(f" Price Range       : ₹{df['Selling_Price'].min()} – ₹{df['Selling_Price'].max()} Lakhs")
print(f" Missing Values    : {df.isnull().sum().sum()}")
print(f"\n First 5 Rows:")
print(df.head())
print(f"\n Statistical Summary:")
print(df.describe().round(2))


# ── 3. EDA VISUALIZATIONS ────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Car Price Dataset — Exploratory Data Analysis",
             fontsize=15, fontweight='bold')

# Price distribution
ax = axes[0, 0]
ax.hist(df['Selling_Price'], bins=30, color='#3498db',
        edgecolor='black', alpha=0.8)
ax.set_title("Selling Price Distribution")
ax.set_xlabel("Price (Lakhs ₹)")
ax.set_ylabel("Frequency")

# Selling Price vs Present Price
ax = axes[0, 1]
ax.scatter(df['Present_Price'], df['Selling_Price'],
           alpha=0.6, color='#e74c3c', edgecolors='black', s=40)
ax.set_title("Present Price vs Selling Price")
ax.set_xlabel("Present Price (Lakhs ₹)")
ax.set_ylabel("Selling Price (Lakhs ₹)")

# Price by Fuel Type
ax = axes[0, 2]
fuel_avg = df.groupby('Fuel_Type')['Selling_Price'].mean().sort_values(ascending=False)
bars = ax.bar(fuel_avg.index, fuel_avg.values,
              color=['#e74c3c','#3498db','#2ecc71'], edgecolor='black')
ax.set_title("Average Selling Price by Fuel Type")
ax.set_ylabel("Avg Price (Lakhs ₹)")
for bar, val in zip(bars, fuel_avg.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
            f'₹{val:.1f}L', ha='center', fontsize=10)

# Price by Transmission
ax = axes[1, 0]
trans_avg = df.groupby('Transmission')['Selling_Price'].mean()
bars = ax.bar(trans_avg.index, trans_avg.values,
              color=['#9b59b6','#f39c12'], edgecolor='black', width=0.4)
ax.set_title("Average Selling Price by Transmission")
ax.set_ylabel("Avg Price (Lakhs ₹)")
for bar, val in zip(bars, trans_avg.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
            f'₹{val:.1f}L', ha='center', fontsize=10)

# Driven KMs vs Selling Price
ax = axes[1, 1]
ax.scatter(df['Driven_kms'], df['Selling_Price'],
           alpha=0.5, color='#2ecc71', edgecolors='black', s=40)
ax.set_title("Driven KMs vs Selling Price")
ax.set_xlabel("Driven KMs")
ax.set_ylabel("Selling Price (Lakhs ₹)")

# Correlation Heatmap
ax = axes[1, 2]
corr = df[['Year','Selling_Price','Present_Price','Driven_kms','Owner']].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            ax=ax, square=True, linewidths=0.5)
ax.set_title("Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig("outputs/01_eda_plots.png", dpi=150)
plt.show()
print("\n Saved: outputs/01_eda_plots.png")


# ── 4. FEATURE ENGINEERING & PREPROCESSING ───────────────────
# Car age is more meaningful than year
df['Car_Age'] = 2024 - df['Year']

# Encode categoricals
le = LabelEncoder()
df['Fuel_Type_enc']    = le.fit_transform(df['Fuel_Type'])
df['Selling_type_enc'] = le.fit_transform(df['Selling_type'])
df['Transmission_enc'] = le.fit_transform(df['Transmission'])

# Features & Target
features = ['Present_Price','Driven_kms','Fuel_Type_enc',
            'Selling_type_enc','Transmission_enc','Owner','Car_Age']
X = df[features]
y = df['Selling_Price']

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Scale
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print(f"\n Features used     : {features}")
print(f" Train size        : {X_train.shape[0]} samples")
print(f" Test size         : {X_test.shape[0]} samples")


# ── 5. TRAIN & COMPARE MODELS ────────────────────────────────
models = {
    "Linear Regression"    : LinearRegression(),
    "Decision Tree"        : DecisionTreeRegressor(random_state=42),
    "Random Forest"        : RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting"    : GradientBoostingRegressor(n_estimators=100, random_state=42),
    "SVR"                  : SVR(kernel='rbf')
}

results = {}
print("\n" + "=" * 60)
print("         MODEL COMPARISON")
print("=" * 60)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    print(f"\n🔹 {name}")
    print(f"   MAE  : {mae:.4f} | RMSE : {rmse:.4f} | R² : {r2:.4f}")


# ── 6. MODEL COMPARISON CHART ────────────────────────────────
results_df = pd.DataFrame(results).T.sort_values("R2", ascending=False)
print(f"\n Best Model: {results_df.index[0]} (R² = {results_df['R2'].iloc[0]:.4f})")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Model Comparison — Car Price Prediction",
             fontsize=14, fontweight='bold')

metrics = [("R2", "R² Score (Higher is Better)", '#2ecc71'),
           ("MAE", "MAE — Mean Abs Error (Lower is Better)", '#e74c3c'),
           ("RMSE", "RMSE (Lower is Better)", '#3498db')]

for ax, (metric, title, color) in zip(axes, metrics):
    vals = results_df[metric].sort_values(ascending=(metric != 'R2'))
    bars = ax.barh(vals.index, vals.values, color=color,
                   edgecolor='black', height=0.5)
    ax.set_title(title, fontsize=10)
    for bar, val in zip(bars, vals.values):
        ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=8)

plt.tight_layout()
plt.savefig("outputs/02_model_comparison.png", dpi=150)
plt.show()
print(" Saved: outputs/02_model_comparison.png")


# ── 7. BEST MODEL — ACTUAL vs PREDICTED ──────────────────────
best_name  = results_df.index[0]
best_model = models[best_name]
y_pred     = best_model.predict(X_test)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"Best Model: {best_name} — Prediction Analysis",
             fontsize=14, fontweight='bold')

# Actual vs Predicted scatter
ax = axes[0]
ax.scatter(y_test, y_pred, alpha=0.6, color='#3498db',
           edgecolors='black', s=50)
ax.plot([y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        'r--', linewidth=2, label='Perfect Prediction')
ax.set_xlabel("Actual Price (Lakhs ₹)")
ax.set_ylabel("Predicted Price (Lakhs ₹)")
ax.set_title("Actual vs Predicted Prices")
ax.legend()

# Residuals
ax = axes[1]
residuals = y_test - y_pred
ax.scatter(y_pred, residuals, alpha=0.6, color='#e74c3c',
           edgecolors='black', s=50)
ax.axhline(0, color='black', linestyle='--', linewidth=2)
ax.set_xlabel("Predicted Price (Lakhs ₹)")
ax.set_ylabel("Residuals")
ax.set_title("Residual Plot")

plt.tight_layout()
plt.savefig("outputs/03_actual_vs_predicted.png", dpi=150)
plt.show()
print(" Saved: outputs/03_actual_vs_predicted.png")


# ── 8. FEATURE IMPORTANCE ────────────────────────────────────
rf_model = models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=features)
importances = importances.sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))
importances.plot(kind='barh', ax=ax, color='#9b59b6', edgecolor='black')
ax.set_title("Feature Importance — Random Forest", fontsize=13, fontweight='bold')
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig("outputs/04_feature_importance.png", dpi=150)
plt.show()
print(" Saved: outputs/04_feature_importance.png")


# ── 9. FINAL SUMMARY ─────────────────────────────────────────
print(f"\{'='*60}")
print("  💡 KEY INSIGHTS")
print(f"{'='*60}")
print(f"  Best Model     : {best_name}")
print(f"  R² Score       : {results_df['R2'].iloc[0]:.4f}")
print(f"  MAE            : ₹{results_df['MAE'].iloc[0]:.4f} Lakhs")
print(f"  RMSE           : ₹{results_df['RMSE'].iloc[0]:.4f} Lakhs")
print(f"  Top feature    : {importances.idxmax()}")
print(f"\n{'='*60}")
print("  🎉 TASK 3 COMPLETE — CodeAlpha Internship")
print(f"{'='*60}")