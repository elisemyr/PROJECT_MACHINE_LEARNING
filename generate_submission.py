#!/usr/bin/env python3
"""
Generate submission file for AIDAMS ML Challenge

This script:
1. Loads training and test data
2. Applies complete preprocessing pipeline
3. Trains Random Forest model with optimal hyperparameters
4. Generates predictions on test set
5. Saves submission.csv

Usage:
    python generate_submission.py
"""

import os
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Data paths
DATA_DIR = "aidamsmlchallenge"
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")
SUBMISSION_PATH = "submission.csv"

# Model hyperparameters (best from tuning)
BEST_PARAMS = {
    'n_estimators': 200,
    'max_depth': 20,
    'min_samples_split': 5,
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}

TARGET_COLUMN = 'Target'


def preprocess_data(train_df, test_df, target_column):
    """
    Preprocess training and test datasets.
    
    Steps:
    1. Separate target variable from features
    2. Remove identifier columns (id)
    3. Handle missing values (median for numerical, mode for categorical)
    """
    print("Preprocessing data...")
    
    # Separate features and target
    y_train = train_df[target_column].copy()
    X_train = train_df.drop(columns=[target_column, 'id']).copy()
    X_test = test_df.drop(columns=['id']).copy()
    
    # Handle missing values
    # For numerical columns: fill with median
    numerical_cols = X_train.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        median_val = X_train[col].median()
        X_train[col].fillna(median_val, inplace=True)
        if col in X_test.columns:
            X_test[col].fillna(median_val, inplace=True)
    
    # For categorical columns: fill with mode
    categorical_cols = X_train.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        mode_val = X_train[col].mode()[0] if len(X_train[col].mode()) > 0 else 'unknown'
        X_train[col].fillna(mode_val, inplace=True)
        if col in X_test.columns:
            X_test[col].fillna(mode_val, inplace=True)
    
    print(f"  Training features shape: {X_train.shape}")
    print(f"  Test features shape: {X_test.shape}")
    print(f"  Missing values remaining: {X_train.isnull().sum().sum()}")
    
    return X_train, y_train, X_test


def encode_features(X_train, X_test):
    """
    Encode categorical features using label encoding.
    
    Fits encoder on combined train+test to handle unseen categories.
    """
    print("Encoding categorical features...")
    
    X_train_encoded = X_train.copy()
    X_test_encoded = X_test.copy()
    encoders = {}
    
    categorical_cols = X_train.select_dtypes(include=['object']).columns
    
    for col in categorical_cols:
        # Fit on combined data to handle unseen categories
        combined = pd.concat([X_train[col], X_test[col]], axis=0)
        encoder = LabelEncoder()
        encoder.fit(combined)
        
        # Transform
        X_train_encoded[col] = encoder.transform(X_train[col])
        X_test_encoded[col] = encoder.transform(X_test[col])
        
        encoders[col] = encoder
    
    print(f"  Encoded {len(categorical_cols)} categorical features")
    
    return X_train_encoded, X_test_encoded, encoders


def engineer_features(X_train, X_test):
    """
    Create new features based on domain knowledge.
    
    Engineered features:
    1. Approval rates (1st and 2nd semester)
    2. Total units (enrolled and approved)
    3. Average grade
    """
    print("Engineering features...")
    
    X_train_fe = X_train.copy()
    X_test_fe = X_test.copy()
    
    # 1. Academic performance ratios
    if 'Curricular units 1st sem (approved)' in X_train_fe.columns and 'Curricular units 1st sem (enrolled)' in X_train_fe.columns:
        X_train_fe['1st_sem_approval_rate'] = X_train_fe['Curricular units 1st sem (approved)'] / (X_train_fe['Curricular units 1st sem (enrolled)'] + 1e-6)
        X_test_fe['1st_sem_approval_rate'] = X_test_fe['Curricular units 1st sem (approved)'] / (X_test_fe['Curricular units 1st sem (enrolled)'] + 1e-6)
        print("  Created: 1st semester approval rate")
    
    if 'Curricular units 2nd sem (approved)' in X_train_fe.columns and 'Curricular units 2nd sem (enrolled)' in X_train_fe.columns:
        X_train_fe['2nd_sem_approval_rate'] = X_train_fe['Curricular units 2nd sem (approved)'] / (X_train_fe['Curricular units 2nd sem (enrolled)'] + 1e-6)
        X_test_fe['2nd_sem_approval_rate'] = X_test_fe['Curricular units 2nd sem (approved)'] / (X_test_fe['Curricular units 2nd sem (enrolled)'] + 1e-6)
        print("  Created: 2nd semester approval rate")
    
    # 2. Total units across semesters
    if 'Curricular units 1st sem (enrolled)' in X_train_fe.columns and 'Curricular units 2nd sem (enrolled)' in X_train_fe.columns:
        X_train_fe['total_units_enrolled'] = X_train_fe['Curricular units 1st sem (enrolled)'] + X_train_fe['Curricular units 2nd sem (enrolled)']
        X_test_fe['total_units_enrolled'] = X_test_fe['Curricular units 1st sem (enrolled)'] + X_test_fe['Curricular units 2nd sem (enrolled)']
        print("  Created: total units enrolled")
    
    if 'Curricular units 1st sem (approved)' in X_train_fe.columns and 'Curricular units 2nd sem (approved)' in X_train_fe.columns:
        X_train_fe['total_units_approved'] = X_train_fe['Curricular units 1st sem (approved)'] + X_train_fe['Curricular units 2nd sem (approved)']
        X_test_fe['total_units_approved'] = X_test_fe['Curricular units 1st sem (approved)'] + X_test_fe['Curricular units 2nd sem (approved)']
        print("  Created: total units approved")
    
    # 3. Average grades
    if 'Curricular units 1st sem (grade)' in X_train_fe.columns and 'Curricular units 2nd sem (grade)' in X_train_fe.columns:
        X_train_fe['avg_grade'] = (X_train_fe['Curricular units 1st sem (grade)'] + X_train_fe['Curricular units 2nd sem (grade)']) / 2
        X_test_fe['avg_grade'] = (X_test_fe['Curricular units 1st sem (grade)'] + X_test_fe['Curricular units 2nd sem (grade)']) / 2
        print("  Created: average grade")
    
    print(f"  Final feature count: {X_train_fe.shape[1]} features")
    
    return X_train_fe, X_test_fe


def scale_features(X_train, X_test):
    """
    Scale features using StandardScaler (Z-score normalization).
    """
    print("Scaling features...")
    
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    
    print("  Features scaled using StandardScaler")
    
    return X_train_scaled, X_test_scaled, scaler


def train_model(X_train, y_train):
    """
    Train Random Forest model with optimal hyperparameters.
    """
    print("\nTraining Random Forest model...")
    print(f"  Hyperparameters: {BEST_PARAMS}")
    
    model = RandomForestClassifier(**BEST_PARAMS)
    model.fit(X_train, y_train)
    
    # Calculate training accuracy
    train_pred = model.predict(X_train)
    train_acc = (train_pred == y_train).mean()
    print(f"  Training accuracy: {train_acc:.4f}")
    
    return model


def generate_predictions(model, X_test, test_ids, output_path):
    """
    Generate predictions on test set and save to submission file.
    """
    print("\nGenerating predictions...")
    
    predictions = model.predict(X_test)
    
    # Create submission DataFrame
    submission = pd.DataFrame({
        'id': test_ids,
        'Target': predictions
    })
    
    # Save to CSV
    submission.to_csv(output_path, index=False)
    print(f"  Submission saved to: {output_path}")
    print(f"  Submission shape: {submission.shape}")
    
    # Show prediction distribution
    print("\n  Prediction distribution:")
    print(submission['Target'].value_counts())
    
    return submission


def main():
    """Main execution function."""
    print("=" * 60)
    print("AIDAMS ML Challenge - Submission Generator")
    print("=" * 60)
    print()
    
    # Load data
    print("Loading data...")
    if not os.path.exists(TRAIN_PATH):
        raise FileNotFoundError(f"Training data not found at {TRAIN_PATH}")
    if not os.path.exists(TEST_PATH):
        raise FileNotFoundError(f"Test data not found at {TEST_PATH}")
    
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    print(f"  Training set: {train_df.shape}")
    print(f"  Test set: {test_df.shape}")
    
    # Store test IDs for submission
    test_ids = test_df['id'].copy()
    
    # Preprocessing pipeline
    X_train, y_train, X_test = preprocess_data(train_df, test_df, TARGET_COLUMN)
    X_train_encoded, X_test_encoded, encoders = encode_features(X_train, X_test)
    X_train_fe, X_test_fe = engineer_features(X_train_encoded, X_test_encoded)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train_fe, X_test_fe)
    
    # Train model
    model = train_model(X_train_scaled, y_train)
    
    # Generate predictions
    submission = generate_predictions(model, X_test_scaled, test_ids, SUBMISSION_PATH)
    
    print("\n" + "=" * 60)
    print("Submission file generated successfully!")
    print(f"Output: {SUBMISSION_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()

