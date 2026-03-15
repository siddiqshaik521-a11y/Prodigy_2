import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the dataset
print("Loading data...")
df = pd.read_csv('data/train.csv')

# Initial Inspection
print("\nInitial Inspection:")
print(df.info())
print("\nMissing values:")
print(df.isnull().sum())

# Data Cleaning
print("\nCleaning data...")

# 1. Fill missing Age with median
df['Age'] = df['Age'].fillna(df['Age'].median())

# 2. Fill missing Embarked with mode
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# 3. Handle Cabin: Too many missing values, drop it
df.drop(columns=['Cabin'], inplace=True)

# 4. Drop irrelevant columns
df.drop(columns=['PassengerId', 'Name', 'Ticket'], inplace=True)

print("\nData after cleaning:")
print(df.info())
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# EDA
print("\nPerforming EDA...")

# 1. Survival Rate by Sex
plt.figure(figsize=(8, 6))
sns.barplot(x='Sex', y='Survived', data=df, palette='viridis')
plt.title('Survival Rate by Sex')
plt.savefig('survival_by_sex.png')
plt.close()

# 2. Survival Rate by Pclass
plt.figure(figsize=(8, 6))
sns.barplot(x='Pclass', y='Survived', data=df, palette='magma')
plt.title('Survival Rate by Pclass')
plt.savefig('survival_by_pclass.png')
plt.close()

# 3. Age Distribution of Survivors vs Non-Survivors
plt.figure(figsize=(10, 6))
sns.kdeplot(df[df['Survived'] == 1]['Age'], label='Survived', fill=True)
sns.kdeplot(df[df['Survived'] == 0]['Age'], label='Not Survived', fill=True)
plt.title('Age Distribution by Survival Status')
plt.legend()
plt.savefig('age_distribution.png')
plt.close()

# 4. Correlation Matrix
plt.figure(figsize=(12, 10))
# Select only numeric columns for correlation
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix')
plt.savefig('correlation_matrix.png')
plt.close()

print("\nEDA completed. Visualizations saved.")
