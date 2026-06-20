import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Q1.Dataset Overview
df = pd.read_csv("agriculture_yield_dataset.csv")

print("=" * 60)
print("Q1. Dataset Overview")
print("=" * 60)
print(f"\nNumber of rows   : {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")
print(f"\nColumn names:\n{list(df.columns)}")
print("\nFirst 10 records:")
print(df.head(10).to_string())

# Q2. Data Types and Missing Values
print("\n" + "=" * 60)
print("Q2. Data Types and Missing Values")
print("=" * 60)
print("\nData types of each column:")
print(df.dtypes)

missing = df.isnull().sum()
print(f"\nMissing values per column:")
print(missing)
if missing.sum() == 0:
    print("\n✔ No missing values found in the dataset.")
else:
    affected = missing[missing > 0].index.tolist()
    print(f"\nAffected columns: {affected}")

# Q3. Descriptive Statistics
print("\n" + "=" * 60)
print("Q3. Descriptive Statistics")
print("=" * 60)
stats = df.describe()
print(stats.to_string())

highest_mean_col = stats.loc["mean"].idxmax()
highest_std_col  = stats.loc["std"].idxmax()
print(f"\nFeature with highest mean           : {highest_mean_col}  ({stats.loc['mean', highest_mean_col]:.2f})")
print(f"Feature with highest std deviation  : {highest_std_col}   ({stats.loc['std',  highest_std_col]:.2f})")

# Q4. Distribution Analysis (Histograms)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Q4. Distribution Histograms", fontsize=16, fontweight="bold")

features = ["rainfall_mm", "temperature_c", "fertilizer_kg", "yield_ton_per_hectare"]
colors   = ["steelblue", "tomato", "seagreen", "mediumpurple"]

for ax, feat, color in zip(axes.flat, features, colors):
    ax.hist(df[feat], bins=30, color=color, edgecolor="white", alpha=0.85)
    ax.set_title(feat, fontsize=13)
    ax.set_xlabel(feat)
    ax.set_ylabel("Frequency")

plt.tight_layout()
plt.savefig("q4_histograms.png", dpi=150)
plt.show()
print("\nQ4. Histogram Observations:")
print("""
  rainfall_mm         : Roughly uniform/slightly right-skewed; values spread
                        across ~300–1200 mm with no strong peak.
  temperature_c       : Fairly uniform distribution; ranges ~10–40°C,
                        indicating diverse climate conditions in the data.
  fertilizer_kg       : Fairly evenly distributed from ~50 to 300 kg,
                        suggesting no strong default fertilizer rate.
  yield_ton_per_hectare: Roughly bell-shaped, centred around 4–6 t/ha;
                         slight right skew with a few high-yield outliers.
""")

# Q5. Crop Type Analysis ─
print("=" * 60)
print("Q5. Crop Type Analysis")
print("=" * 60)
crop_counts = df["crop_type"].value_counts()
print("\nRecord count per crop type:")
print(crop_counts)
print(f"\nMost frequent crop: {crop_counts.idxmax()} ({crop_counts.max()} records)")

plt.figure(figsize=(8, 5))
crop_counts.plot(kind="bar", color="steelblue", edgecolor="white")
plt.title("Q5. Count Plot – Crop Type", fontsize=14)
plt.xlabel("Crop Type")
plt.ylabel("Count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("q5_crop_type.png", dpi=150)
plt.show()

# Q6. Soil Type Analysis 
print("=" * 60)
print("Q6. Soil Type Analysis")
print("=" * 60)
soil_counts = df["soil_type"].value_counts()
print("\nFrequency of each soil type:")
print(soil_counts)
print(f"\nMost common soil type: {soil_counts.idxmax()} ({soil_counts.max()} records)")

plt.figure(figsize=(8, 5))
soil_counts.plot(kind="bar", color="peru", edgecolor="white")
plt.title("Q6. Count Plot – Soil Type", fontsize=14)
plt.xlabel("Soil Type")
plt.ylabel("Count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("q6_soil_type.png", dpi=150)
plt.show()

# Q7. Yield Distribution 
print("=" * 60)
print("Q7. Yield Distribution")
print("=" * 60)
plt.figure(figsize=(8, 5))
plt.hist(df["yield_ton_per_hectare"], bins=30, color="mediumpurple", edgecolor="white")
plt.title("Q7. Histogram – yield_ton_per_hectare", fontsize=14)
plt.xlabel("Yield (ton/hectare)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("q7_yield_dist.png", dpi=150)
plt.show()

skew = df["yield_ton_per_hectare"].skew()
q1   = df["yield_ton_per_hectare"].quantile(0.25)
q3   = df["yield_ton_per_hectare"].quantile(0.75)
iqr  = q3 - q1
outliers = df[(df["yield_ton_per_hectare"] < q1 - 1.5*iqr) |
              (df["yield_ton_per_hectare"] > q3 + 1.5*iqr)]
print(f"\nSkewness: {skew:.3f}")
print("  → Distribution is approximately normal (skewness near 0)." if abs(skew) < 0.5
      else f"  → Distribution is slightly skewed (skewness = {skew:.3f}).")
print(f"Outliers detected (IQR method): {len(outliers)} records")

# Q8. Scatter Plot Analysis 
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Q8. Scatter Plots vs Yield", fontsize=15, fontweight="bold")

axes[0].scatter(df["rainfall_mm"], df["yield_ton_per_hectare"],
                alpha=0.4, color="steelblue", edgecolors="none", s=15)
axes[0].set_xlabel("rainfall_mm")
axes[0].set_ylabel("yield_ton_per_hectare")
axes[0].set_title("rainfall_mm vs yield")

axes[1].scatter(df["fertilizer_kg"], df["yield_ton_per_hectare"],
                alpha=0.4, color="seagreen", edgecolors="none", s=15)
axes[1].set_xlabel("fertilizer_kg")
axes[1].set_ylabel("yield_ton_per_hectare")
axes[1].set_title("fertilizer_kg vs yield")

plt.tight_layout()
plt.savefig("q8_scatter.png", dpi=150)
plt.show()

corr_rain = df["rainfall_mm"].corr(df["yield_ton_per_hectare"])
corr_fert = df["fertilizer_kg"].corr(df["yield_ton_per_hectare"])
print(f"\nCorrelation – rainfall_mm   vs yield: {corr_rain:.4f}")
print(f"Correlation – fertilizer_kg vs yield: {corr_fert:.4f}")
stronger = "rainfall_mm" if abs(corr_rain) > abs(corr_fert) else "fertilizer_kg"
print(f"→ '{stronger}' has the stronger relationship with yield.")

# Q9. Correlation Analysis 
print("=" * 60)
print("Q9. Correlation Analysis")
print("=" * 60)
num_df   = df.select_dtypes(include=np.number)
corr_mat = num_df.corr()
print("\nCorrelation matrix:")
print(corr_mat.to_string())

plt.figure(figsize=(9, 7))
sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, square=True)
plt.title("Q9. Correlation Heatmap", fontsize=14)
plt.tight_layout()
plt.savefig("q9_heatmap.png", dpi=150)
plt.show()

yield_corr = corr_mat["yield_ton_per_hectare"].drop("yield_ton_per_hectare").abs().sort_values(ascending=False)
top3 = yield_corr.head(3)
print("\nTop 3 features most correlated with yield_ton_per_hectare:")
print(top3)

# Q10. Group-Based Analysis
print("=" * 60)
print("Q10. Group-Based Analysis")
print("=" * 60)
avg_by_crop = df.groupby("crop_type")["yield_ton_per_hectare"].mean().sort_values(ascending=False)
avg_by_soil = df.groupby("soil_type")["yield_ton_per_hectare"].mean().sort_values(ascending=False)

print("\nAverage yield by crop type:")
print(avg_by_crop.to_string())
print("\nAverage yield by soil type:")
print(avg_by_soil.to_string())
print(f"\nHighest-yield crop type : {avg_by_crop.idxmax()} ({avg_by_crop.max():.3f} t/ha)")
print(f"Highest-yield soil type : {avg_by_soil.idxmax()} ({avg_by_soil.max():.3f} t/ha)")

# Q11. Feature Encoding (One-Hot Encoding) 
print("=" * 60)
print("Q11. Feature Encoding")
print("=" * 60)
cat_cols = df.select_dtypes(include=["object", "str"]).columns.tolist()
print(f"\nCategorical columns: {cat_cols}")

df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=False)
print("\nFirst 5 rows of the encoded dataset:")
print(df_encoded.head().to_string())

# Q12. Feature Selection 
print("\n" + "=" * 60)
print("Q12. Feature Selection")
print("=" * 60)
target = "yield_ton_per_hectare"
X = df_encoded.drop(columns=[target])
y = df_encoded[target]
print(f"\nTarget variable (y): '{target}'")
print(f"Input features (X) : {list(X.columns)}")
print(f"\nShape of X: {X.shape}")
print(f"Shape of y: {y.shape}")

# Q13. Train-Test Split ─
print("=" * 60)
print("Q13. Train-Test Split (80 / 20)")
print("=" * 60)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nX_train shape: {X_train.shape}")
print(f"X_test  shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test  shape: {y_test.shape}")

# Q14. Linear Regression Model 
print("\n" + "=" * 60)
print("Q14. Linear Regression Model")
print("=" * 60)
model = LinearRegression()
model.fit(X_train, y_train)

coeff_df = pd.Series(model.coef_, index=X.columns).sort_values(ascending=False)
print(f"\nIntercept: {model.intercept_:.4f}")
print("\nModel Coefficients (sorted):")
print(coeff_df.to_string())

top_positive = coeff_df[coeff_df > 0].idxmax()
print(f"\nFeature with highest positive coefficient: '{top_positive}' ({coeff_df[top_positive]:.4f})")

print("\n" + "=" * 60)
print("✔ All questions solved successfully!")
print("=" * 60)
