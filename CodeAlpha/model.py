# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Load the Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# Create a DataFrame for better visualization
iris_df = pd.DataFrame(X, columns=feature_names)
iris_df['species'] = y
iris_df['species'] = iris_df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

print("Iris Dataset Overview:")
print(f"Dataset shape: {X.shape}")
print(f"Features: {feature_names}")
print(f"Target classes: {target_names}\n")

# Display basic information about the dataset
print("First 5 rows of the dataset:")
print(iris_df.head())

print("\nDataset information:")
print(iris_df.info())

print("\nStatistical summary:")
print(iris_df.describe())

# Exploratory Data Analysis
print("\n=== EXPLORATORY DATA ANALYSIS ===\n")

# Check for missing values
print("Missing values in each column:")
print(iris_df.isnull().sum())

# Visualize the distribution of features
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
sns.boxplot(x='species', y='sepal length (cm)', data=iris_df)
plt.title('Sepal Length by Species')

plt.subplot(2, 2, 2)
sns.boxplot(x='species', y='sepal width (cm)', data=iris_df)
plt.title('Sepal Width by Species')

plt.subplot(2, 2, 3)
sns.boxplot(x='species', y='petal length (cm)', data=iris_df)
plt.title('Petal Length by Species')

plt.subplot(2, 2, 4)
sns.boxplot(x='species', y='petal width (cm)', data=iris_df)
plt.title('Petal Width by Species')

plt.tight_layout()
plt.savefig('iris_feature_distribution.png')
plt.show()

# Pairplot to visualize relationships between features
sns.pairplot(iris_df, hue='species', diag_kind='hist')
plt.suptitle('Pairplot of Iris Features by Species', y=1.02)
plt.savefig('iris_pairplot.png')
plt.show()

# Correlation heatmap
plt.figure(figsize=(8, 6))
numeric_df = iris_df.drop('species', axis=1)
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap of Iris Features')
plt.savefig('iris_correlation_heatmap.png')
plt.show()

# Data Preprocessing
print("\n=== DATA PREPROCESSING ===\n")

# Split the data into features and target
X = iris_df.drop('species', axis=1)
y = iris_df['species']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model Training and Evaluation
print("\n=== MODEL TRAINING AND EVALUATION ===\n")

# Initialize models
models = {
    'K-Nearest Neighbors': KNeighborsClassifier(),
    'Support Vector Machine': SVC(),
    'Random Forest': RandomForestClassifier(random_state=42)
}

# Train and evaluate each model
results = {}
for name, model in models.items():
    # Train the model
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    results[name] = accuracy
    
    print(f"{name} Accuracy: {accuracy:.4f}")
    
    # Display classification report
    print(f"\n{name} Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Plot confusion matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.title(f'Confusion Matrix - {name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(f'confusion_matrix_{name.lower().replace(" ", "_")}.png')
    plt.show()

# Compare model performance
print("\n=== MODEL COMPARISON ===\n")
best_model = max(results, key=results.get)
print(f"Best performing model: {best_model} with accuracy: {results[best_model]:.4f}")

plt.figure(figsize=(10, 6))
plt.bar(results.keys(), results.values())
plt.title('Model Comparison - Accuracy Scores')
plt.ylabel('Accuracy')
plt.ylim(0.8, 1.0)
plt.xticks(rotation=15)
for i, v in enumerate(results.values()):
    plt.text(i, v + 0.005, f'{v:.4f}', ha='center')
plt.savefig('model_comparison.png')
plt.show()

# Make predictions on new data
print("\n=== MAKING PREDICTIONS ===\n")

# Select the best model
best_algorithm = models[best_model]

# Example predictions
example_data = [
    [5.1, 3.5, 1.4, 0.2],  # setosa
    [6.0, 2.7, 5.1, 1.6],  # virginica
    [5.5, 2.4, 3.8, 1.1]   # versicolor
]

print("Example predictions:")
for i, data in enumerate(example_data):
    # Scale the data
    scaled_data = scaler.transform([data])
    
    # Make prediction
    prediction = best_algorithm.predict(scaled_data)
    probability = best_algorithm.predict_proba(scaled_data)
    
    print(f"Sample {i+1}: {data}")
    print(f"Predicted species: {prediction[0]}")
    print(f"Prediction probabilities: {dict(zip(target_names, probability[0]))}")
    print()

# Feature importance for Random Forest
if hasattr(best_algorithm, 'feature_importances_'):
    print("=== FEATURE IMPORTANCE ===")
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': best_algorithm.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(feature_importance)
    
    plt.figure(figsize=(8, 6))
    sns.barplot(x='importance', y='feature', data=feature_importance)
    plt.title('Feature Importance')
    plt.savefig('feature_importance.png')
    plt.show()

print("\n=== PROJECT SUMMARY ===")
print(f"Task: Iris Flower Classification")
print(f"Best Model: {best_model}")
print(f"Test Accuracy: {results[best_model]:.4f}")
print("The model can successfully classify Iris flowers into three species:")
print("- setosa, versicolor, and virginica based on their measurements.")