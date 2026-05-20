import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

data = {
    "CustomerID": range(1, 21),
    "Age": [
        19,
        21,
        20,
        23,
        31,
        22,
        35,
        23,
        64,
        30,
        67,
        35,
        58,
        24,
        37,
        22,
        35,
        20,
        52,
        35,
    ],
    "Gender": [
        "Male",
        "Male",
        "Female",
        "Female",
        "Male",
        "Female",
        "Female",
        "Male",
        "Male",
        "Female",
        "Female",
        "Female",
        "Male",
        "Male",
        "Female",
        "Female",
        "Male",
        "Male",
        "Female",
        "Male",
    ],
    "AnnualIncome": [
        15000,
        16000,
        17000,
        18000,
        19000,
        20000,
        21000,
        22000,
        23000,
        24000,
        25000,
        26000,
        27000,
        28000,
        29000,
        30000,
        31000,
        32000,
        33000,
        34000,
    ],
    "SpendingScore": [
        39,
        81,
        6,
        77,
        40,
        76,
        6,
        94,
        3,
        72,
        14,
        99,
        15,
        77,
        13,
        79,
        35,
        66,
        29,
        98,
    ],
    "PurchaseFrequency": [
        12,
        20,
        2,
        18,
        10,
        19,
        3,
        24,
        1,
        16,
        4,
        28,
        5,
        17,
        4,
        20,
        8,
        15,
        6,
        30,
    ],
    "SatisfactionScore": [
        6,
        8,
        3,
        9,
        5,
        8,
        2,
        10,
        1,
        7,
        2,
        10,
        3,
        8,
        2,
        9,
        5,
        7,
        4,
        10,
    ],
}

df = pd.DataFrame(data)

# Save dataset
df.to_csv("dataset.csv", index=False)

print("Dataset Created Successfully!\n")


df = pd.read_csv("dataset.csv")


print("========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== DATASET INFO ==========")
print(df.info())

print("\n========== DATASET SHAPE ==========")
print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")


print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())


print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())


numeric_df = df.select_dtypes(include=[np.number])

correlation_matrix = numeric_df.corr()

print("\n========== CORRELATION MATRIX ==========")
print(correlation_matrix)


sns.set(style="whitegrid")


numeric_df.hist(figsize=(12, 8), bins=10)

plt.suptitle("Feature Distributions", fontsize=16)

plt.tight_layout()

plt.show()


plt.figure(figsize=(10, 6))

sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", linewidths=0.5)

plt.title("Correlation Heatmap")

plt.show()


plt.figure(figsize=(8, 5))

sns.scatterplot(x="AnnualIncome", y="SpendingScore", hue="Gender", data=df, s=100)

plt.title("Annual Income vs Spending Score")

plt.xlabel("Annual Income")

plt.ylabel("Spending Score")

plt.show()


plt.figure(figsize=(8, 5))

sns.boxplot(x=df["SpendingScore"])

plt.title("Spending Score Boxplot")

plt.show()


plt.figure(figsize=(6, 4))

sns.countplot(x="Gender", data=df)

plt.title("Gender Distribution")

plt.show()


sns.pairplot(df, hue="Gender")

plt.show()


print("\n========== INSIGHTS ==========")

avg_spending = df["SpendingScore"].mean()

print(f"Average Spending Score: {avg_spending:.2f}")

highest_income = df["AnnualIncome"].max()

print(f"Highest Annual Income: {highest_income}")

income_spending_corr = correlation_matrix.loc["AnnualIncome", "SpendingScore"]

print(f"Correlation between Income and Spending Score: {income_spending_corr:.2f}")

avg_satisfaction = df["SatisfactionScore"].mean()

print(f"Average Satisfaction Score: {avg_satisfaction:.2f}")

print("\nEDA Completed Successfully!")
