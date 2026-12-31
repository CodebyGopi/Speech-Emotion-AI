import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report
# Step 15: Load the processed dataset

df = pd.read_csv("results/ravdess_mfcc_dataset.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)


# Separate input features (X) and target labels (y)

X = df.drop(columns=["Emotion", "Actor"])

y = df["Emotion"]

# Actor groups for speaker-independent splitting

groups = df["Actor"]

print("Feature Shape:", X.shape)
print("Target Shape:", y.shape)
print("Actor Groups:", groups.nunique())
# Step 16: Split dataset into training and testing data

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_index]
X_test = X.iloc[test_index]

y_train = y.iloc[train_index]
y_test = y.iloc[test_index]

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Actors:", groups.iloc[train_index].nunique())
print("Testing Actors:", groups.iloc[test_index].nunique())

print("\nTraining Actor IDs:")
print(sorted(groups.iloc[train_index].unique()))

print("\nTesting Actor IDs:")
print(sorted(groups.iloc[test_index].unique()))
# Step 17: Create and train SVM model

model = make_pipeline(
    StandardScaler(),
    SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        probability=True,
        random_state=42
    )
)

# Train the model

print("\nTraining the SVM model...")

model.fit(X_train, y_train)

print("Model training completed successfully!")
# Step 18: Make predictions on testing data

y_pred = model.predict(X_test)

print("\nPredictions completed!")
print("Total Predictions:", len(y_pred))
print("Sample Predictions:")
print(y_pred[:10])
# Step 19: Evaluate model performance

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
# Step 20: Save the trained model

joblib.dump(model, "models/svm_emotion_model.pkl")

print("\nModel saved successfully!")