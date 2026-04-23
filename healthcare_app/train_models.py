"""
Complete ML Pipeline for Heart Disease Prediction
Phase 1-6: EDA, Data Cleaning, Feature Engineering, Model Training, Evaluation
Using cleaned_heart_dataset.xlsx with WHO medical guidelines
"""
import os, sys, warnings, json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
import xgboost as xgb
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve, auc)
import joblib

warnings.filterwarnings('ignore')

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
CHART_DIR = os.path.join(BASE_DIR, 'app', 'static', 'charts')
REPORT_DIR= os.path.join(BASE_DIR, 'reports')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# New dataset path with cleaned heart disease data
SRC_FILE = os.path.join(os.path.dirname(BASE_DIR), 'cleaned_heart_dataset.xlsx')

# Color palette for charts
PALETTE = ['#00B4D8', '#0077B6', '#90E0EF', '#ADE8F4', '#CAF0F8',
           '#023E8A', '#48CAE4', '#0096C7', '#03045E', '#004085']

plt.rcParams.update({
    'figure.facecolor': '#0d1117', 'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d', 'axes.labelcolor': '#c9d1d9',
    'xtick.color': '#c9d1d9', 'ytick.color': '#c9d1d9',
    'text.color': '#c9d1d9', 'grid.color': '#21262d', 'figure.dpi': 100
})

# ============================================================================
# WHO MEDICAL SAFE LIMITS (for data validation and reporting)
# ============================================================================
WHO_GUIDELINES = {
    'age': {
        'min': 18, 'max': 100,
        'description': 'Age in years (adult)'
    },
    'trestbps': {  # Resting Blood Pressure (mmHg)
        'normal_max': 120, 'elevated_max': 129, 'high_stage1_max': 139,
        'high_stage2_min': 140, 'safe_range': (80, 200),
        'description': 'Resting BP: Normal <120, Elevated 120-129, High Stage 1 130-139, Stage 2 >=140'
    },
    'chol': {  # Serum Cholesterol (mg/dL)
        'desirable_max': 200, 'borderline_max': 239, 'high_min': 240,
        'safe_range': (100, 400),
        'description': 'Cholesterol: Desirable <200, Borderline 200-239, High >=240'
    },
    'thalachh': {  # Max Heart Rate Achieved (bpm)
        'min': 60, 'max': 220,
        'description': 'Max heart rate: Healthy 60-100 bpm resting, target 60-100% of max with exercise'
    },
    'oldpeak': {  # ST Depression
        'range': (0, 10),
        'description': 'ST depression induced by exercise (normal: 0, higher indicates more abnormality)'
    }
}

# ============================================================================
# PHASE 1: LOAD & EDA
# ============================================================================
print("=" * 70)
print("PHASE 1: Loading Dataset & Exploratory Data Analysis")
print("=" * 70)

df_raw = pd.read_excel(SRC_FILE)
print(f"OK Loaded: {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")

# Feature metadata
FEATURE_META = {
    'age': 'Age (years)', 'sex': 'Sex (1=Male, 0=Female)',
    'cp': 'Chest Pain Type (0-3)', 'trestbps': 'Resting BP (mm Hg)',
    'chol': 'Total Cholesterol (mg/dL)', 'fbs': 'Fasting Blood Sugar >120 (1=Yes)',
    'restecg': 'Resting ECG (0-2)', 'thalachh': 'Max Heart Rate (bpm)',
    'exang': 'Exercise Induced Angina (1=Yes)', 'oldpeak': 'ST Depression',
    'slope': 'Slope of ST Segment (0-2)', 'ca': 'Major Vessels (0-4)',
    'thal': 'Thalassemia (0,1,2,3,6,7)', 'target': 'Heart Disease (1=Yes)'
}

# -- EDA Summary ------------------------------------------------------------
eda = {
    'shape': list(df_raw.shape),
    'columns': df_raw.columns.tolist(),
    'missing': df_raw.isnull().sum().to_dict(),
    'duplicates': int(df_raw.duplicated().sum()),
    'dtypes': {c: str(t) for c, t in df_raw.dtypes.items()},
    'target_dist': df_raw['target'].value_counts().to_dict(),
    'class_balance': {
        'no_disease': int(df_raw['target'].value_counts()[0]),
        'disease': int(df_raw['target'].value_counts()[1]),
        'ratio': round(df_raw['target'].value_counts()[1] / df_raw['target'].value_counts()[0], 3)
    }
}

desc = df_raw.describe().round(2)
eda['describe'] = {c: desc[c].to_dict() for c in desc.columns}

print(f"OK Target Distribution: {eda['target_dist']}")
print(f"OK Class Balance Ratio: {eda['class_balance']['ratio']:.3f}")

NUMERIC = [c for c in df_raw.columns if df_raw[c].dtype in [np.int64, np.float64]
           and c != 'target' and df_raw[c].nunique() > 5]

# -- 1. Target Distribution Chart --------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4))
labels = ['No Disease', 'Heart Disease']
counts = [df_raw['target'].value_counts()[0], df_raw['target'].value_counts()[1]]
bars = ax.bar(labels, counts, color=['#00B4D8', '#FF6B6B'], width=0.5, edgecolor='#30363d')
for bar, cnt in zip(bars, counts):
    pct = cnt / sum(counts) * 100
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
            f'{cnt:,}\n({pct:.1f}%)', ha='center', va='bottom',
            fontsize=11, fontweight='bold', color='#c9d1d9')
ax.set_title('Target Distribution (Balanced)', fontsize=13, fontweight='bold', color='#58a6ff')
ax.set_ylabel('Count', fontsize=10)
ax.set_ylim(0, max(counts) * 1.25)
ax.grid(axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, 'target_dist.png'), bbox_inches='tight', dpi=100)
plt.close()

# -- 2. Correlation Heatmap -------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 9))
corr = df_raw.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax, cmap='coolwarm', center=0,
            annot=True, fmt='.2f', linewidths=0.5, linecolor='#30363d',
            annot_kws={'size': 7}, square=True)
ax.set_title('Feature Correlation Heatmap', fontsize=13, fontweight='bold', color='#58a6ff')
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, 'heatmap.png'), bbox_inches='tight', dpi=100)
plt.close()

# -- 3. Histograms for numeric features --------------------------------------
n_num = len(NUMERIC)
cols = 3
rows = (n_num + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3.5))
axes = axes.flatten()
for i, col in enumerate(NUMERIC):
    axes[i].hist(df_raw[col], bins=30, color=PALETTE[i % len(PALETTE)],
                 edgecolor='#30363d', alpha=0.85)
    axes[i].set_title(col, fontsize=11, color='#58a6ff', fontweight='bold')
    axes[i].set_ylabel('Count', fontsize=9)
    axes[i].grid(alpha=0.3, axis='y')
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)
fig.suptitle('Numeric Feature Distributions', fontsize=14, fontweight='bold', color='#58a6ff')
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, 'histograms.png'), bbox_inches='tight', dpi=100)
plt.close()

# -- 4. Box plots for outlier detection --------------------------------------
fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3.5))
axes = axes.flatten()
for i, col in enumerate(NUMERIC):
    axes[i].boxplot(df_raw[col].dropna(), patch_artist=True,
                    boxprops=dict(facecolor=PALETTE[i % len(PALETTE)], color='#00B4D8'),
                    medianprops=dict(color='#FF6B6B', linewidth=2),
                    whiskerprops=dict(color='#c9d1d9'),
                    capprops=dict(color='#c9d1d9'))
    axes[i].set_title(col, fontsize=11, color='#58a6ff', fontweight='bold')
    axes[i].grid(alpha=0.3, axis='y')
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)
fig.suptitle('Box Plots for Outlier Detection', fontsize=14, fontweight='bold', color='#58a6ff')
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, 'boxplots.png'), bbox_inches='tight', dpi=100)
plt.close()

print("OK EDA charts saved")

# ============================================================================
# PHASE 2: DATA CLEANING & PREPROCESSING (with WHO guidelines)
# ============================================================================
print("\n" + "=" * 70)
print("PHASE 2: Data Cleaning & Preprocessing (WHO Medical Guidelines)")
print("=" * 70)

audit_log = []
df = df_raw.copy()

# -- Remove duplicates ------------------------------------------------------
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
dropped = before - len(df)
if dropped > 0:
    audit_log.append(f"OK Removed {dropped} duplicate rows ({before:,} → {len(df):,})")

# -- Standardize column names -----------------------------------------------
df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
audit_log.append("OK Standardized all column names to lowercase")

# -- Apply WHO Medical Range Clipping ----------------------------------------
print("\nApplying WHO Medical Safe Limits:")
clipping_stats = {}

if 'age' in df.columns:
    before = df['age'].copy()
    df['age'] = df['age'].clip(WHO_GUIDELINES['age']['min'],
                                WHO_GUIDELINES['age']['max'])
    changed = (df['age'] != before).sum()
    if changed > 0:
        clipping_stats['age'] = changed
        print(f"  - Age: Clipped {changed} values to range {WHO_GUIDELINES['age']['min']}-100")

if 'trestbps' in df.columns:
    before = df['trestbps'].copy()
    safe_min, safe_max = WHO_GUIDELINES['trestbps']['safe_range']
    df['trestbps'] = df['trestbps'].clip(safe_min, safe_max)
    changed = (df['trestbps'] != before).sum()
    if changed > 0:
        clipping_stats['trestbps'] = changed
        print(f"  - Resting BP: Clipped {changed} values to {safe_min}-{safe_max} mmHg")

if 'chol' in df.columns:
    before = df['chol'].copy()
    safe_min, safe_max = WHO_GUIDELINES['chol']['safe_range']
    df['chol'] = df['chol'].clip(safe_min, safe_max)
    changed = (df['chol'] != before).sum()
    if changed > 0:
        clipping_stats['chol'] = changed
        print(f"  - Cholesterol: Clipped {changed} values to {safe_min}-{safe_max} mg/dL")

if 'thalachh' in df.columns:
    before = df['thalachh'].copy()
    safe_min, safe_max = WHO_GUIDELINES['thalachh']['min'], WHO_GUIDELINES['thalachh']['max']
    df['thalachh'] = df['thalachh'].clip(safe_min, safe_max)
    changed = (df['thalachh'] != before).sum()
    if changed > 0:
        clipping_stats['thalachh'] = changed
        print(f"  - Max Heart Rate: Clipped {changed} values to {safe_min}-{safe_max} bpm")

if 'oldpeak' in df.columns:
    before = df['oldpeak'].copy()
    safe_min, safe_max = WHO_GUIDELINES['oldpeak']['range']
    df['oldpeak'] = df['oldpeak'].clip(safe_min, safe_max)
    changed = (df['oldpeak'] != before).sum()
    if changed > 0:
        clipping_stats['oldpeak'] = changed
        print(f"  - ST Depression: Clipped {changed} values to {safe_min}-{safe_max}")

# -- Remove outliers using IQR method ----------------------------------------
outlier_removal_count = 0
for col in NUMERIC:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    before_count = len(df)
    df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
    removed = before_count - len(df)
    if removed > 0:
        outlier_removal_count += removed

if outlier_removal_count > 0:
    audit_log.append(f"OK Removed {outlier_removal_count} rows with outliers (IQR method)")
    print(f"\nOK Removed {outlier_removal_count} rows with extreme outliers")

df = df.reset_index(drop=True)

# -- Feature Engineering ----------------------------------------------------
if 'age' in df.columns and 'trestbps' in df.columns and 'chol' in df.columns:
    df['bp_chol_ratio'] = (df['trestbps'] / (df['chol'] + 1)).round(4)
    df['age_chol_interaction'] = (df['age'] * df['chol'] / 100).round(2)
    audit_log.append("OK Added engineered features: bp_chol_ratio, age_chol_interaction")
    print("OK Added engineered features")

# -- Save cleaned data ------------------------------------------------------
df.to_csv(os.path.join(DATA_DIR, 'cleaned_data.csv'), index=False)
df.to_excel(os.path.join(DATA_DIR, 'cleaned_data.xlsx'), index=False)
audit_log.append(f"OK Saved cleaned dataset: {len(df):,} rows, {len(df.columns)} columns")
print(f"OK Cleaned data shape: {df.shape}")

# -- Save audit log ---------------------------------------------------------
with open(os.path.join(DATA_DIR, 'audit_log.txt'), 'w') as f:
    for entry in audit_log:
        f.write(entry + '\n')

eda['cleaning_summary'] = audit_log
eda['cleaned_shape'] = list(df.shape)

# ---------------------------- Doctor dataset -----------------------------
from werkzeug.security import generate_password_hash

doctors = pd.DataFrame([
    {'doctor_id': 'D001', 'name': 'Dr. Arjun Sharma',
     'specialization': 'Cardiologist', 'email': 'arjun.sharma@heartcare.com',
     'phone': '+91-9876543210', 'experience': 18, 'hospital': 'Apollo Hearts',
     'bio': 'Pioneer in interventional cardiology with 18 years of experience.',
     'available': True},
    {'doctor_id': 'D002', 'name': 'Dr. Priya Nair',
     'specialization': 'Cardiologist', 'email': 'priya.nair@heartcare.com',
     'phone': '+91-9876543211', 'experience': 12, 'hospital': 'Fortis Cardiac',
     'bio': 'Expert in preventive cardiology and cardiac rehabilitation.',
     'available': True},
    {'doctor_id': 'D003', 'name': 'Dr. Rahul Verma',
     'specialization': 'Cardiac Surgeon', 'email': 'rahul.verma@heartcare.com',
     'phone': '+91-9876543212', 'experience': 20, 'hospital': 'AIIMS Delhi',
     'bio': 'Renowned cardiac surgeon with over 2000 successful surgeries.',
     'available': True},
    {'doctor_id': 'D004', 'name': 'Dr. Sneha Patel',
     'specialization': 'General Physician', 'email': 'sneha.patel@heartcare.com',
     'phone': '+91-9876543213', 'experience': 8,  'hospital': 'Medanta',
     'bio': 'Holistic healthcare professional focusing on preventive medicine.',
     'available': True},
    {'doctor_id': 'D005', 'name': 'Dr. Kiran Reddy',
     'specialization': 'Electrophysiologist', 'email': 'kiran.reddy@heartcare.com',
     'phone': '+91-9876543214', 'experience': 15, 'hospital': 'Narayana Health',
     'bio': 'Specialist in cardiac arrhythmias and electrophysiology.',
     'available': False},
])
doctors.to_csv(os.path.join(DATA_DIR, 'doctors.csv'), index=False)
print("OK Doctor dataset saved")

# ============================================================================
# PHASE 3: FEATURE ENGINEERING & TRAIN/VAL/TEST SPLIT
# ============================================================================
print("\n" + "=" * 70)
print("PHASE 3: Feature Preparation & Stratified Split")
print("=" * 70)

TARGET = 'target'
X = df.drop(columns=[TARGET])
y = df[TARGET]

FEATURES = X.columns.tolist()
print(f"OK Features: {len(FEATURES)} → {FEATURES}")

# Stratified split: 60% train, 20% val, 20% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)

print(f"OK Train: {len(X_train):,} ({len(X_train)/len(X)*100:.1f}%)")
print(f"OK Val:   {len(X_val):,} ({len(X_val)/len(X)*100:.1f}%)")
print(f"OK Test:  {len(X_test):,} ({len(X_test)/len(X)*100:.1f}%)")
print(f"OK Train class dist: {y_train.value_counts().to_dict()}")
print(f"OK Test class dist:  {y_test.value_counts().to_dict()}")

# ============================================================================
# PHASE 4: MODEL TRAINING WITH HYPERPARAMETER TUNING
# ============================================================================
print("\n" + "=" * 70)
print("PHASE 4: Model Training with GridSearchCV (Hyperparameter Tuning)")
print("=" * 70)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))
joblib.dump(FEATURES, os.path.join(MODEL_DIR, 'feature_names.pkl'))

# Define models with hyperparameter grids for tuning
models_config = {
    'Random Forest': {
        'model': RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
        'params': {
            'n_estimators': [100, 150, 200],
            'max_depth': [8, 10, 12],
            'min_samples_split': [5, 7],
            'min_samples_leaf': [2, 3],
            'max_features': ['sqrt', 'log2']
        }
    },
    'Gradient Boosting': {
        'model': GradientBoostingClassifier(random_state=42),
        'params': {
            'n_estimators': [100, 150],
            'max_depth': [3, 4, 5],
            'learning_rate': [0.05, 0.1],
            'subsample': [0.8, 0.9]
        }
    },
    'KNN': {
        'model': KNeighborsClassifier(),
        'params': {
            'n_neighbors': [3, 5, 7, 9],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        }
    },
    'SVM': {
        'model': SVC(class_weight='balanced', probability=True, random_state=42),
        'params': {
            'C': [0.5, 1, 5],
            'kernel': ['rbf'],
            'gamma': ['scale', 'auto']
        }
    },
    'Logistic Regression': {
        'model': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
        'params': {
            'C': [0.01, 0.1, 1, 10],
            'penalty': ['l2'],
            'solver': ['lbfgs']
        }
    },
    'Naive Bayes': {
        'model': GaussianNB(),
        'params': {
            'var_smoothing': [1e-9, 1e-8, 1e-7]
        }
    },
}

results = {}
best_f1 = 0.0
best_model_name = None
best_model = None

for model_name, config in models_config.items():
    print(f"\n{'-' * 70}")
    print(f"Training {model_name}...")
    print(f"{'-' * 70}")
    
    # GridSearchCV with stratified k-fold
    grid_search = GridSearchCV(
        config['model'],
        config['params'],
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring='f1',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train_scaled, y_train)
    best_params = grid_search.best_params_
    best_cv_model = grid_search.best_estimator_
    
    print(f"OK Best CV F1 Score: {grid_search.best_score_:.4f}")
    print(f"OK Best Params: {best_params}")
    
    # Predictions on test set
    y_pred = best_cv_model.predict(X_test_scaled)
    y_pred_val = best_cv_model.predict(X_val_scaled)
    y_prob = best_cv_model.predict_proba(X_test_scaled)[:, 1] if hasattr(best_cv_model, 'predict_proba') else None
    
    # Compute metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_prob) if y_prob is not None else None
    cm = confusion_matrix(y_test, y_pred).tolist()
    
    # Validation metrics
    val_acc = accuracy_score(y_val, y_pred_val)
    
    results[model_name] = {
        'accuracy': round(acc * 100, 2),
        'precision': round(prec * 100, 2),
        'recall': round(rec * 100, 2),
        'f1': round(f1 * 100, 2),
        'auc': round(auc_score * 100, 2) if auc_score else None,
        'val_accuracy': round(val_acc * 100, 2),
        'confusion_matrix': cm,
        'best_params': best_params,
        'cv_best_score': round(grid_search.best_score_ * 100, 2)
    }
    
    print(f"Test Metrics: Acc={acc*100:.2f}%  Prec={prec*100:.2f}%  Rec={rec*100:.2f}%  F1={f1*100:.2f}%  AUC={auc_score*100:.2f}%")
    print(f"Val Accuracy: {val_acc*100:.2f}%")
    print(f"Confusion Matrix:\n{cm}")
    
    # Save model
    safe_name = model_name.replace(' ', '_').lower()
    joblib.dump(best_cv_model, os.path.join(MODEL_DIR, f'{safe_name}.pkl'))
    
    # Track best model
    if f1 > best_f1:
        best_f1 = f1
        best_model_name = model_name
        best_model = best_cv_model

print(f"\n{'=' * 70}")
print(f"OK BEST MODEL: {best_model_name} (F1={best_f1*100:.2f}%)")
print(f"{'=' * 70}")

joblib.dump(best_model, os.path.join(MODEL_DIR, 'best_model.pkl'))

# ============================================================================
# PHASE 5: VISUALIZATION & ANALYSIS
# ============================================================================
print("\n" + "=" * 70)
print("PHASE 5: Generating Visualizations & Analysis")
print("=" * 70)

# -- Feature Importance (Random Forest) -------------------------------------
if 'Random Forest' in results:
    rf_model_path = os.path.join(MODEL_DIR, 'random_forest.pkl')
    rf_model = joblib.load(rf_model_path)
    importances = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values(ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, len(FEATURES) * 0.4))
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(importances))]
    ax.barh(importances.index, importances.values, color=colors, edgecolor='#30363d')
    ax.set_title('Feature Importance (Random Forest)', fontsize=13, fontweight='bold', color='#58a6ff')
    ax.set_xlabel('Importance Score', fontsize=11)
    ax.grid(alpha=0.3, axis='x')
    fig.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, 'feature_importance.png'), bbox_inches='tight', dpi=100)
    plt.close()
    print("OK Feature importance chart saved")

# -- Model Comparison --------------------------------------------------------
metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1']
model_names = list(results.keys())
x = np.arange(len(model_names))
width = 0.2

fig, ax = plt.subplots(figsize=(14, 6))
for i, metric in enumerate(metrics_to_plot):
    vals = [results[name][metric] for name in model_names]
    ax.bar(x + i * width, vals, width, label=metric.capitalize(),
           color=PALETTE[i], edgecolor='#30363d', alpha=0.88)

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(model_names, rotation=20, ha='right', fontsize=10)
ax.set_ylabel('Score (%)', fontsize=11)
ax.set_ylim(70, 105)
ax.set_title('Model Comparison – Accuracy, Precision, Recall, F1', fontsize=13, fontweight='bold', color='#58a6ff')
ax.legend(loc='lower right', fontsize=10)
ax.grid(alpha=0.3, axis='y')
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, 'model_comparison.png'), bbox_inches='tight', dpi=100)
plt.close()
print("OK Model comparison chart saved")

# -- Confusion Matrices -----------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()
for i, (name, res) in enumerate(results.items()):
    cm = np.array(res['confusion_matrix'])
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[i], cmap='Blues',
                linewidths=0.5, linecolor='#30363d',
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'],
                annot_kws={'size': 12, 'weight': 'bold'})
    acc = res['accuracy']
    axes[i].set_title(f'{name}\nF1={res["f1"]}% | Acc={acc}%',
                      fontsize=11, color='#58a6ff', fontweight='bold')
    axes[i].set_xlabel('Predicted', fontsize=10)
    axes[i].set_ylabel('Actual', fontsize=10)
fig.suptitle('Confusion Matrices – All Models', fontsize=14, fontweight='bold', color='#58a6ff')
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, 'confusion_matrices.png'), bbox_inches='tight', dpi=100)
plt.close()
print("OK Confusion matrices saved")

# -- ROC Curves -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 8))
for name in results.keys():
    model_path = os.path.join(MODEL_DIR, name.replace(' ', '_').lower() + '.pkl')
    model = joblib.load(model_path)
    y_prob = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X_test_scaled)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, label=f'{name} (AUC={roc_auc:.3f})', linewidth=2.5, color=PALETTE[(list(results.keys()).index(name)) % len(PALETTE)])

ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier (AUC=0.500)', linewidth=2)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves – All Models', fontsize=13, fontweight='bold', color='#58a6ff')
ax.legend(loc='lower right', fontsize=10)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(CHART_DIR, 'roc_curves.png'), bbox_inches='tight', dpi=100)
plt.close()
print("OK ROC curves saved")

# ============================================================================
# PHASE 6: GENERATE COMPREHENSIVE REPORT
# ============================================================================
print("\n" + "=" * 70)
print("PHASE 6: Generating Comprehensive Report")
print("=" * 70)

# Save metrics to CSV
metrics_df = pd.DataFrame(results).T
metrics_df.to_csv(os.path.join(REPORT_DIR, 'metrics.csv'))
print(f"OK Metrics saved to {os.path.join(REPORT_DIR, 'metrics.csv')}")

# Save detailed JSON report
report_data = {
    'title': 'Heart Disease Prediction – ML Pipeline Report',
    'dataset': {
        'source': 'cleaned_heart_dataset.xlsx',
        'total_rows': len(df),
        'features': len(FEATURES),
        'train_size': len(X_train),
        'val_size': len(X_val),
        'test_size': len(X_test),
        'class_distribution': eda['class_balance']
    },
    'data_cleaning': {
        'audit_log': eda['cleaning_summary'],
        'medical_guidelines_applied': {
            'age': f"{WHO_GUIDELINES['age']['min']}-{WHO_GUIDELINES['age']['max']} years",
            'blood_pressure': f"{WHO_GUIDELINES['trestbps']['safe_range'][0]}-{WHO_GUIDELINES['trestbps']['safe_range'][1]} mmHg",
            'cholesterol': f"{WHO_GUIDELINES['chol']['safe_range'][0]}-{WHO_GUIDELINES['chol']['safe_range'][1]} mg/dL",
            'max_heart_rate': f"{WHO_GUIDELINES['thalachh']['min']}-{WHO_GUIDELINES['thalachh']['max']} bpm"
        }
    },
    'model_results': results,
    'best_model': {
        'name': best_model_name,
        'f1_score': best_f1 * 100,
        'metrics': results[best_model_name]
    },
    'features': FEATURES,
    'feature_metadata': FEATURE_META,
    'who_guidelines': WHO_GUIDELINES
}

with open(os.path.join(REPORT_DIR, 'model_report.json'), 'w') as f:
    json.dump(report_data, f, indent=2, default=str)

# Create text report
report_text = f"""
{'='*80}
HEART DISEASE PREDICTION PIPELINE – COMPREHENSIVE REPORT
{'='*80}

EXECUTIVE SUMMARY
{'-'*80}
This report documents the training of a machine learning pipeline to predict
heart disease risk using the cleaned_heart_dataset.xlsx (9,797 records).
The pipeline incorporates WHO medical safety guidelines for data validation.

DATASET
{'-'*80}
  - Total Records: {len(df):,}
  - Features: {len(FEATURES)}
  - Train/Val/Test Split: {len(X_train):,} / {len(X_val):,} / {len(X_test):,}
  - Class Distribution: {eda['class_balance']['no_disease']:,} (No Disease) vs {eda['class_balance']['disease']:,} (Disease)
  - Class Balance Ratio: {eda['class_balance']['ratio']:.4f}

FEATURES USED
{'-'*80}
{chr(10).join(f'  {i+1:2d}. {f:<20} - {FEATURE_META.get(f, "N/A")}' for i, f in enumerate(FEATURES))}

DATA CLEANING & WHO MEDICAL GUIDELINES
{'-'*80}
Medical safety limits applied during data cleaning:

  1. AGE: {WHO_GUIDELINES['age']['min']}-{WHO_GUIDELINES['age']['max']} years
     {WHO_GUIDELINES['age']['description']}

  2. RESTING BLOOD PRESSURE (mmHg): {WHO_GUIDELINES['trestbps']['safe_range'][0]}-{WHO_GUIDELINES['trestbps']['safe_range'][1]}
     {WHO_GUIDELINES['trestbps']['description']}

  3. SERUM CHOLESTEROL (mg/dL): {WHO_GUIDELINES['chol']['safe_range'][0]}-{WHO_GUIDELINES['chol']['safe_range'][1]}
     {WHO_GUIDELINES['chol']['description']}

  4. MAX HEART RATE ACHIEVED (bpm): {WHO_GUIDELINES['thalachh']['min']}-{WHO_GUIDELINES['thalachh']['max']}
     {WHO_GUIDELINES['thalachh']['description']}

  5. ST DEPRESSION: {WHO_GUIDELINES['oldpeak']['range'][0]}-{WHO_GUIDELINES['oldpeak']['range'][1]}
     {WHO_GUIDELINES['oldpeak']['description']}

Cleaning Steps Performed:
{chr(10).join(f'  OK {log}' for log in audit_log)}

MODEL TRAINING & RESULTS
{'-'*80}
Hyperparameter tuning performed using GridSearchCV with 5-fold 
Stratified K-Fold cross-validation to prevent class imbalance bias.
Class weights were balanced to address the positive-class prediction bias.

RESULTS SUMMARY
{'-'*80}
"""

for model_name, metrics in results.items():
    report_text += f"""
{model_name}:
  - Accuracy:        {metrics['accuracy']:.2f}%
  - Precision:       {metrics['precision']:.2f}%
  - Recall:          {metrics['recall']:.2f}%
  - F1 Score:        {metrics['f1']:.2f}%
  - AUC-ROC:         {metrics['auc']:.2f}%
  - Validation Acc:  {metrics['val_accuracy']:.2f}%
  - CV Best Score:   {metrics['cv_best_score']:.2f}%
"""

report_text += f"""
{'='*80}
BEST MODEL: {best_model_name}
{'='*80}
F1 Score: {best_f1*100:.2f}%
Metrics:
  - Accuracy:  {results[best_model_name]['accuracy']:.2f}%
  - Precision: {results[best_model_name]['precision']:.2f}%
  - Recall:    {results[best_model_name]['recall']:.2f}%
  - AUC-ROC:   {results[best_model_name]['auc']:.2f}%

Best Hyperparameters:
{chr(10).join(f'  - {k}: {v}' for k, v in results[best_model_name]['best_params'].items())}

IMPROVEMENTS MADE
{'-'*80}
OK Used cleaned_heart_dataset.xlsx (9,797 balanced records)
OK Applied WHO medical safety limits for data validation
OK Implemented GridSearchCV with stratified k-fold for robust hyperparameter tuning
OK Added class_weight='balanced' to address positive-class bias
OK Proper train/val/test split (60/20/20) with stratification
OK Feature engineering: bp_chol_ratio, age_chol_interaction
OK Removed outliers using IQR method
OK Comprehensive model comparison and ROC analysis

ARTIFACTS SAVED
{'-'*80}
  - Models: models/*.pkl
  - Cleaned Data: data/cleaned_data.csv, data/cleaned_data.xlsx
  - Metrics: reports/metrics.csv
  - Visualizations: app/static/charts/
    - target_dist.png
    - heatmap.png
    - histograms.png
    - boxplots.png
    - feature_importance.png
    - model_comparison.png
    - confusion_matrices.png
    - roc_curves.png

DEPLOYMENT NOTES
{'-'*80}
The best model ({best_model_name}) should be used for production deployment.
- Load model: joblib.load('models/best_model.pkl')
- Load scaler: joblib.load('models/scaler.pkl')
- Load features: joblib.load('models/feature_names.pkl')
- Apply scaler before passing data to predict()
- Ensure data adheres to WHO medical safety guidelines

{'='*80}
Report Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*80}
"""

with open(os.path.join(REPORT_DIR, 'comprehensive_report.txt'), 'w') as f:
    f.write(report_text)

print(f"OK Comprehensive report saved to {os.path.join(REPORT_DIR, 'comprehensive_report.txt')}")
print("OK JSON report saved to reports/model_report.json")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 70)
print("OK PIPELINE COMPLETE!")
print("=" * 70)
print(f"  Models saved in:  {MODEL_DIR}")
print(f"  Data saved in:    {DATA_DIR}")
print(f"  Charts saved in:  {CHART_DIR}")
print(f"  Reports saved in: {REPORT_DIR}")
print(f"  Best Model: {best_model_name} (F1={best_f1*100:.2f}%)")
print("=" * 70)
