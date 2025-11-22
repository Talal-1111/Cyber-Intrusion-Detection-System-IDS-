# Cyber Intrusion Detection System - Data Analysis + Save Model
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import urllib.request
import os
import joblib   # <-- NEW

# === Paths for saving artifacts (NEW) ===
DATA_DIR = "data"
MODEL_DIR = "model"
ARTIFACTS_DIR = os.path.join(MODEL_DIR, "artifacts")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "rf_ids_model.pkl")
ENCODERS_PATH = os.path.join(ARTIFACTS_DIR, "label_encoders.pkl")
NORMAL_VALUE_PATH = os.path.join(ARTIFACTS_DIR, "normal_value.pkl")


def setup_project():
    """Project setup and data download"""
    print("=== 🔧 Project Setup ===\n")
    
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print("✅ Created 'data' folder")
    
    urls = {
        'KDDTrain+.txt': 'https://github.com/defcom17/NSL_KDD/raw/master/KDDTrain+.txt',
        'KDDTest+.txt': 'https://github.com/defcom17/NSL_KDD/raw/master/KDDTest+.txt'
    }
    
    for filename, url in urls.items():
        filepath = os.path.join(DATA_DIR, filename)
        if not os.path.exists(filepath):
            print(f'⏬ Downloading {filename}...')
            try:
                urllib.request.urlretrieve(url, filepath)
                print(f'✅ Downloaded {filename}')
            except Exception as e:
                print(f'❌ Failed to download {filename}: {e}')
        else:
            print(f'✅ {filename} already exists')


def analyze_raw_data():
    """Analyze the raw data structure"""
    print("\n=== 🔍 Analyzing Raw Data ===\n")
    
    # Load raw data without processing
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'KDDTrain+.txt'), header=None)
    test_df = pd.read_csv(os.path.join(DATA_DIR, 'KDDTest+.txt'), header=None)
    
    print(f"📊 Training data shape: {train_df.shape}")
    print(f"📊 Testing data shape: {test_df.shape}")
    
    # Analyze the label column (last column)
    print(f"\n🎯 Training labels analysis:")
    train_labels = train_df.iloc[:, -1]
    print(f"   Unique values: {train_labels.unique()}")
    print(f"   Value counts:")
    print(train_labels.value_counts().head(10))
    
    print(f"\n🎯 Testing labels analysis:")
    test_labels = test_df.iloc[:, -1]
    print(f"   Unique values: {test_labels.unique()}")
    print(f"   Value counts:")
    print(test_labels.value_counts().head(10))
    
    # Check data types
    print(f"\n📋 Data types in training:")
    print(train_df.dtypes.value_counts())
    
    return train_df, test_df


def create_simple_model(train_df, test_df):
    """Create a simple model with proper data"""
    print("\n=== 🤖 Creating Simple Model ===\n")
    
    # Use first 41 features + label
    train_data = train_df.iloc[:, :42].copy()
    test_data = test_df.iloc[:, :42].copy()
    
    # Simple column names
    columns = [f'f{i}' for i in range(41)] + ['label']
    train_data.columns = columns
    test_data.columns = columns
    
    # Convert text features to numeric
    encoders = {}   # <-- NEW: to save encoders
    for i in range(41):
        if train_data[f'f{i}'].dtype == 'object':
            le = LabelEncoder()
            combined = pd.concat([train_data[f'f{i}'], test_data[f'f{i}']])
            le.fit(combined)
            train_data[f'f{i}'] = le.transform(train_data[f'f{i}'])
            test_data[f'f{i}'] = le.transform(test_data[f'f{i}'])
            encoders[f'f{i}'] = le   # <-- save encoder
    
    # Analyze labels properly
    print("🔍 Label analysis:")
    print(f"   Training labels: {train_data['label'].value_counts()}")
    print(f"   Testing labels: {test_data['label'].value_counts()}")
    
    # Create binary classification: 1=normal, 0=attack
    label_counts = train_data['label'].value_counts()
    normal_value = None
    
    for label in label_counts.index:
        if isinstance(label, str) and 'normal' in str(label).lower():
            normal_value = label
            break
        elif label == 1:
            normal_value = 1
    
    if normal_value is None:
        normal_value = label_counts.index[0]
        print(f"⚠  Using most common label as normal: {normal_value}")
    
    train_data['is_normal'] = (train_data['label'] == normal_value).astype(int)
    test_data['is_normal'] = (test_data['label'] == normal_value).astype(int)
    
    print(f"\n🎯 Binary classification:")
    print(f"   Training - Normal: {(train_data['is_normal'] == 1).sum()}, Attacks: {(train_data['is_normal'] == 0).sum()}")
    print(f"   Testing - Normal: {(test_data['is_normal'] == 1).sum()}, Attacks: {(test_data['is_normal'] == 0).sum()}")
    
    # Prepare features
    feature_cols = [f'f{i}' for i in range(41)]
    X_train = train_data[feature_cols]
    y_train = train_data['is_normal']
    X_test = test_data[feature_cols]
    y_test = test_data['is_normal']
    
    if len(y_train.unique()) > 1 and len(y_test.unique()) > 1:
        model = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=10)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n📈 MODEL ACCURACY: {accuracy:.3f} ({accuracy*100:.1f}%)")
        print("\n📊 CLASSIFICATION REPORT:")
        print(classification_report(y_test, y_pred, target_names=['Attack', 'Normal']))
        
        # return encoders + normal_value too (NEW)
        return model, accuracy, encoders, normal_value
    else:
        print("❌ Cannot train: Only one class present in data")
        return None, 0, None, None


def train_and_save():
    """Train model, print analysis, and save artifacts (NEW)."""
    setup_project()
    train_df, test_df = analyze_raw_data()
    model, accuracy, encoders, normal_value = create_simple_model(train_df, test_df)

    if model is None:
        print("❌ Training failed. Nothing to save.")
        return

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(encoders, ENCODERS_PATH)
    joblib.dump(normal_value, NORMAL_VALUE_PATH)

    print(f"\n✅ Model saved to: {MODEL_PATH}")
    print(f"✅ Encoders saved to: {ENCODERS_PATH}")
    print(f"✅ Normal label value saved to: {NORMAL_VALUE_PATH}")
    print(f"🎉 Final Accuracy: {accuracy*100:.2f}%")


# Main execution
if __name__ == "__main__":
    train_and_save()
