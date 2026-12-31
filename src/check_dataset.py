import pandas as pd

# Load the saved dataset
df = pd.read_csv("results/ravdess_mfcc_dataset.csv")

# Display dataset information
print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nEmotion Distribution:")
print(df["Emotion"].value_counts())

print("\nActor Count:")
print(df["Actor"].nunique())

print("\nMissing Values:")
print(df.isnull().sum().sum())