
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Project folder
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/train.csv")

# Display basic information
print("First 5 rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Shape:")
print(df.shape)
# Data Cleaning

df['Age'] = df['Age'].fillna(df['Age'].median())

df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

df.drop('Cabin', axis=1, inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())
# 1. Titanic Survival Count
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=df)
plt.title("Titanic Survival Count")
plt.savefig("outputs/survival_count.png")
plt.show()
plt.close()

# 2. Gender-wise Survival
plt.figure(figsize=(6, 4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Gender-wise Survival")
plt.savefig("outputs/gender_survival.png")
plt.show()
plt.close()

# 3. Passenger Class Survival
plt.figure(figsize=(6, 4))
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Passenger Class Survival")
plt.savefig("outputs/class_survival.png")
plt.show()
plt.close()

# 3. Passenger Class-wise Survival

plt.figure(figsize=(7, 5))

sns.countplot(x='Pclass', hue='Survived', data=df)

plt.title("Passenger Class-wise Survival")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")

plt.savefig("outputs/class_survival.png")

plt.show()
plt.close()
plt.figure(figsize=(7, 5))
sns.countplot(x='Pclass', hue='Survived', data=df)

plt.title("Passenger Class-wise Survival")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")

plt.savefig("outputs/3.class_survival.png")
plt.show()
plt.close()
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], dtype=int)

print("\nDataset After Encoding:")
print(df.head())

print("\nUpdated Columns:")
print(df.columns)
df.to_csv("outputs/encoded_titanic.csv", index=False)
Q1 = df[['Age', 'Fare']].quantile(0.25)
Q3 = df[['Age', 'Fare']].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = ((df[['Age', 'Fare']] < lower_limit) |
            (df[['Age', 'Fare']] > upper_limit))

print("\nOutliers in Age and Fare:")
print(outliers.sum())
for col in ['Age', 'Fare']:
    df[col] = df[col].clip(
        lower=lower_limit[col],
        upper=upper_limit[col]
    )

print("\nOutliers handled successfully!")
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

print("\nFeature Scaling Completed!")
print(df[['Age', 'Fare']].head())
df.to_csv("outputs/final_cleaned_titanic.csv", index=False)

print("\nFinal cleaned dataset saved successfully!")
print("Final Dataset Shape:", df.shape)