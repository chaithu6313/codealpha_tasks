#!/usr/bin/env python
# coding: utf-8
"""
=============================================================================
AI-Powered Car Price Prediction System
Notebook: notebooks/01_EDA.py
Description: Full Exploratory Data Analysis — run with Jupyter or directly.
             (This file is the notebook in .py form; convert with jupytext)
=============================================================================
"""

# %% [markdown]
# # 🚗 Car Price Prediction — Exploratory Data Analysis
# **Author:** Data Science Internship Project
# **Dataset:** Used Car Price Dataset (India)

# %% Imports
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams["figure.dpi"] = 120

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "car_data.csv")

# %% [markdown]
# ## 1. Data Loading & Initial Inspection

# %%
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
df.head(10)

# %%
print("Data types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicates:", df.duplicated().sum())

# %%
df.describe(include="all")

# %% [markdown]
# ## 2. Target Variable — Selling Price Distribution

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Selling Price Distribution", fontsize=15, fontweight="bold")

axes[0].hist(df["Selling_Price"], bins=40, color="#4C72B0", edgecolor="white")
axes[0].set_title("Histogram"); axes[0].set_xlabel("Price (Lakhs ₹)")

sns.kdeplot(df["Selling_Price"], ax=axes[1], fill=True, color="#DD8452")
axes[1].set_title("KDE"); axes[1].set_xlabel("Price (Lakhs ₹)")

axes[2].boxplot(df["Selling_Price"], vert=True, patch_artist=True,
                boxprops=dict(facecolor="#4C72B0", alpha=0.6),
                medianprops=dict(color="red", linewidth=2))
axes[2].set_title("Box Plot"); axes[2].set_ylabel("Price (Lakhs ₹)")

plt.tight_layout()
plt.savefig("../reports/eda_price_dist.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Feature Engineering Preview

# %%
df["car_age"]     = 2024 - df["Year"]
df["km_per_year"] = df["Driven_kms"] / df["car_age"].replace(0, 1)
df["price_ratio"] = df["Selling_Price"] / df["Present_Price"].replace(0, np.nan)
df["depreciation"] = df["Present_Price"] - df["Selling_Price"]

print("New features created:")
df[["car_age", "km_per_year", "price_ratio", "depreciation"]].describe()

# %% [markdown]
# ## 4. Correlation Heatmap

# %%
numeric_cols = df.select_dtypes(include=[np.number])
corr = numeric_cols.corr()

fig, ax = plt.subplots(figsize=(12, 9))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", linewidths=0.5, ax=ax)
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("../reports/eda_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nTop correlations with Selling_Price:")
print(corr["Selling_Price"].sort_values(ascending=False))

# %% [markdown]
# ## 5. Brand / Model Analysis

# %%
top_brands = df.groupby("Car_Name")["Selling_Price"].median().sort_values(ascending=False).head(15)

fig, ax = plt.subplots(figsize=(14, 6))
top_brands.plot(kind="bar", ax=ax, color=sns.color_palette("viridis", 15), edgecolor="white")
ax.set_title("Top 15 Car Models — Median Selling Price", fontsize=14, fontweight="bold")
ax.set_xlabel("Car Model"); ax.set_ylabel("Median Price (Lakhs ₹)")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.savefig("../reports/eda_brand.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Fuel Type Analysis

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Fuel Type Analysis", fontsize=14, fontweight="bold")

fuel_counts = df["Fuel_Type"].value_counts()
axes[0].bar(fuel_counts.index, fuel_counts.values, color=["#4C72B0","#DD8452","#55A868"])
axes[0].set_title("Count by Fuel Type")

df.boxplot("Selling_Price", by="Fuel_Type", ax=axes[1],
           medianprops=dict(color="red", linewidth=2))
axes[1].set_title("Price by Fuel Type"); plt.suptitle("")
plt.tight_layout()
plt.savefig("../reports/eda_fuel.png", dpi=150, bbox_inches="tight")
plt.show()

print(df.groupby("Fuel_Type")["Selling_Price"].agg(["mean","median","count"]))

# %% [markdown]
# ## 7. Transmission Analysis

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Transmission Analysis", fontsize=14, fontweight="bold")

tc = df["Transmission"].value_counts()
axes[0].pie(tc, labels=tc.index, autopct="%1.1f%%",
            colors=["#4C72B0","#DD8452"],
            wedgeprops={"edgecolor":"white","linewidth":2})
axes[0].set_title("Share")

sns.violinplot(x="Transmission", y="Selling_Price", data=df, ax=axes[1],
               palette=["#4C72B0","#DD8452"], inner="quartile")
axes[1].set_title("Price Distribution")
plt.tight_layout()
plt.savefig("../reports/eda_transmission.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Mileage vs Price

# %%
fig, ax = plt.subplots(figsize=(12, 6))
palette = {"Petrol":"#4C72B0","Diesel":"#DD8452","CNG":"#55A868"}
for fuel, grp in df.groupby("Fuel_Type"):
    ax.scatter(grp["Driven_kms"], grp["Selling_Price"],
               label=fuel, alpha=0.65, s=60, color=palette.get(fuel,"grey"),
               edgecolors="white", linewidths=0.4)
ax.set_xlabel("Kilometres Driven"); ax.set_ylabel("Selling Price (Lakhs ₹)")
ax.set_title("Mileage vs Selling Price", fontsize=14, fontweight="bold")
ax.legend(title="Fuel Type")
plt.tight_layout()
plt.savefig("../reports/eda_mileage_vs_price.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Car Age vs Price

# %%
fig, ax = plt.subplots(figsize=(12, 6))
sns.regplot(x="car_age", y="Selling_Price", data=df, ax=ax,
            scatter_kws={"alpha":0.5,"color":"#4C72B0","s":55},
            line_kws={"color":"red","linewidth":2})
ax.set_title("Car Age vs Selling Price", fontsize=14, fontweight="bold")
ax.set_xlabel("Car Age (years)"); ax.set_ylabel("Price (Lakhs ₹)")
plt.tight_layout()
plt.savefig("../reports/eda_age_vs_price.png", dpi=150, bbox_inches="tight")
plt.show()

corr_age = df[["car_age","Selling_Price"]].corr().iloc[0,1]
print(f"Pearson correlation — Car Age vs Price: {corr_age:.4f}")

# %% [markdown]
# ## 10. Year-wise Price Trend

# %%
year_avg = df.groupby("Year")["Selling_Price"].mean()

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(year_avg.index, year_avg.values,
        marker="o", linewidth=2.5, color="#4C72B0", markersize=8)
ax.fill_between(year_avg.index, year_avg.values, alpha=0.15, color="#4C72B0")
ax.set_title("Average Selling Price by Year", fontsize=14, fontweight="bold")
ax.set_xlabel("Manufacturing Year"); ax.set_ylabel("Avg Price (Lakhs ₹)")
plt.tight_layout()
plt.savefig("../reports/eda_year_trend.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 11. Owner Count Analysis

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Owner Count Analysis", fontsize=14, fontweight="bold")

oc = df["Owner"].value_counts().sort_index()
axes[0].bar(["0 (1st)", "1 (2nd)", "3 (3rd+)"],
            oc.values if len(oc)==3 else [0]*3,
            color=["#4C72B0","#DD8452","#55A868"])
axes[0].set_title("Count by Owner Number")

df.boxplot("Selling_Price", by="Owner", ax=axes[1],
           medianprops=dict(color="red", linewidth=2))
axes[1].set_title("Price by Owner Number"); plt.suptitle("")
plt.tight_layout()
plt.savefig("../reports/eda_owner.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 12. Summary Statistics

# %%
print("="*60)
print("EDA SUMMARY")
print("="*60)
print(f"Total records         : {len(df)}")
print(f"Price range           : ₹{df['Selling_Price'].min():.2f} – ₹{df['Selling_Price'].max():.2f} Lakhs")
print(f"Average price         : ₹{df['Selling_Price'].mean():.2f} Lakhs")
print(f"Year range            : {df['Year'].min()} – {df['Year'].max()}")
print(f"Unique car models     : {df['Car_Name'].nunique()}")
print(f"Fuel types            : {', '.join(df['Fuel_Type'].unique())}")
print(f"Transmission types    : {', '.join(df['Transmission'].unique())}")
print(f"Highest correlation w/ price : Present_Price ({corr['Selling_Price']['Present_Price']:.4f})")
print("="*60)
