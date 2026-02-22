import pandas as pd
import numpy as np
import warnings
import os
import sys
import joblib
import threading
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
warnings.filterwarnings('ignore')

from sklearn.preprocessing   import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose         import ColumnTransformer
from sklearn.pipeline        import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, KFold, GridSearchCV
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics         import (accuracy_score, f1_score, precision_score,
                                     recall_score, roc_auc_score, roc_curve,
                                     confusion_matrix, classification_report)
from statsmodels.stats.outliers_influence import variance_inflation_factor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

def load_diabetes_data(file_path=(r'C:\Users\ASUS\Downloads\ Diabetes Prediction\Diabetes_prediction.csv')):
    print("=" * 70)
    print("STEP 1: LOADING DATA")
    print("=" * 70)

    candidates = [
        'Diabetes_prediction.csv',
        'Diabetes prediction.csv',
        'DP.CSV', 'DP.csv', 'dp.csv',
        'diabetes_prediction.csv',
    ]
    file_path = (r'C:\Users\ASUS\Downloads\ Diabetes Prediction\Diabetes_prediction.csv')
    for name in candidates:
        full = os.path.join(BASE_DIR, name)
        if os.path.exists(full) and os.path.getsize(full) > 0:
            file_path = full
            break

    if file_path is None:
        print(f"  No CSV found in: {BASE_DIR}")
        print(f"  Files present: {os.listdir(BASE_DIR)}")
        return None

    print(f"  Found: {file_path}")
    try:
        df = pd.read_csv(file_path)
        if df.empty or len(df.columns) == 0:
            print("  File is empty!")
            return None
        print(f"  Loaded {len(df):,} rows x {df.shape[1]} columns")
        print(f"  Columns: {list(df.columns)}")
        return df
    except pd.errors.EmptyDataError:
        print("  EmptyDataError - file has no data.")
        return None
    except Exception as e:
        print(f"  Error: {e}")
        return None

def explore_data(df):
    print("\n" + "=" * 70)
    print("STEP 2: DATA EXPLORATION")
    print("=" * 70)
    print(f"\n   Total records : {len(df):,}")
    print(f"   Columns       : {list(df.columns)}")
    print("\n Data Types:")
    for col, dtype in df.dtypes.items():
        print(f"   {col}: {dtype}")
    print("\n Missing Values:")
    for col, count in df.isnull().sum().items():
        status = f"{count} ({count/len(df)*100:.2f}%)" if count > 0 else "None"
        print(f"   {col}: {status}")
    print("\n Target Distribution:")
    for label, cnt in df['Diagnosis'].value_counts().items():
        desc = "Diabetic" if label == 1 else "Non-Diabetic"
        print(f"   {label} ({desc}): {cnt:,}  ({cnt/len(df)*100:.1f}%)")
    print("\n Statistical Summary:")
    print(df.describe().round(3))

def preprocess_data(df):
    print("\n" + "=" * 70)
    print("STEP 3: DATA PREPROCESSING")
    print("=" * 70)

    d = df.copy()

    print("\n 3.1: Handling Missing Values")
    for col in d.select_dtypes(include=[np.number]).columns:
        if d[col].isnull().sum() > 0:
            d[col].fillna(d[col].median(), inplace=True)
    print(f"   Remaining missing cells: {d.isnull().sum().sum()}")

    print("\n 3.2: Removing Outliers (IQR x 3)")
    clinical = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    clinical = [c for c in clinical if c in d.columns]
    before = len(d)
    for col in clinical:
        Q1, Q3 = d[col].quantile([0.25, 0.75])
        IQR = Q3 - Q1
        d = d[d[col].between(Q1 - 3*IQR, Q3 + 3*IQR)]
    print(f"   Removed {before - len(d):,} rows. Remaining: {len(d):,}")

    print("\n 3.3: Feature Engineering")
    d['age_group'] = pd.cut(
        d['Age'], bins=[0, 30, 45, 60, 100],
        labels=['young', 'middle', 'senior', 'elderly']).astype(str)
    d['bmi_category'] = pd.cut(
        d['BMI'], bins=[0, 18.5, 25, 30, 100],
        labels=['underweight', 'normal', 'overweight', 'obese']).astype(str)
    d['glucose_risk'] = pd.cut(
        d['Glucose'], bins=[0, 100, 126, 300],
        labels=['normal', 'prediabetic', 'diabetic']).astype(str)

    d['high_glucose']  = (d['Glucose'] > 126).astype(int)
    d['high_bmi']      = (d['BMI'] > 30).astype(int)
    d['high_insulin']  = (d['Insulin'] > 150).astype(int)
    d['older_patient'] = (d['Age'] > 45).astype(int)
    d['glucose_x_bmi']         = d['Glucose'] * d['BMI']
    d['age_x_bmi']             = d['Age'] * d['BMI']
    d['pregnancies_x_glucose'] = d['Pregnancies'] * d['Glucose']

    print(f"   Features created: age_group, bmi_category, glucose_risk,")
    print(f"   high_glucose, high_bmi, high_insulin, older_patient,")
    print(f"   glucose_x_bmi, age_x_bmi, pregnancies_x_glucose")
    print(f"\n   Final shape: {d.shape}")
    return d

def remove_multicollinearity(X_num, threshold_corr=0.85, threshold_vif=10.0):
    print("\n" + "=" * 70)
    print("STEP 3b: MULTICOLLINEARITY REMOVAL")
    print("=" * 70)

    cols = list(X_num.columns)

    print(f"\n Pass 1 - Correlation (|r| > {threshold_corr})")
    corr  = X_num[cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop_c = [c for c in upper.columns if any(upper[c] > threshold_corr)]
    for c in drop_c:
        if c in cols: cols.remove(c)
    print(f"   Dropped: {drop_c}  |  Remaining: {len(cols)}")

    print(f"\n Pass 2 - VIF (> {threshold_vif})")
    dropped_vif = []
    while True:
        data   = X_num[cols].values
        vif_df = pd.DataFrame({
            'feature': cols,
            'VIF': [variance_inflation_factor(data, i) for i in range(len(cols))]
        }).sort_values('VIF', ascending=False)
        max_row = vif_df.iloc[0]
        if max_row['VIF'] > threshold_vif:
            print(f"   Removing '{max_row['feature']}' (VIF={max_row['VIF']:.2f})")
            cols.remove(max_row['feature'])
            dropped_vif.append(max_row['feature'])
        else:
            break
    print(f"   Dropped: {dropped_vif}  |  Final: {len(cols)} features")
    return cols

def prepare_features(df_processed):
    print("\n" + "=" * 70)
    print("STEP 4: FEATURE PREPARATION")
    print("=" * 70)

    ohe_cols = [c for c in ['age_group', 'bmi_category', 'glucose_risk']
                if c in df_processed.columns and df_processed[c].dtype == object]

    candidate_num = [
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age',
        'high_glucose', 'high_bmi', 'high_insulin', 'older_patient',
        'glucose_x_bmi', 'age_x_bmi', 'pregnancies_x_glucose',
    ]
    candidate_num = [c for c in candidate_num if c in df_processed.columns]
    num_cols  = remove_multicollinearity(df_processed[candidate_num])
    poly_cols = [c for c in ['Glucose', 'BMI', 'Age'] if c in num_cols]

    X = df_processed[ohe_cols + num_cols].copy()
    X[num_cols] = X[num_cols].fillna(X[num_cols].median())
    y = df_processed['Diagnosis'].copy()

    print(f"\n   OHE cols   : {ohe_cols}")
    print(f"   Num cols   : {num_cols}")
    print(f"   Poly cols  : {poly_cols}")
    print(f"   X shape    : {X.shape}")
    print(f"   Target     : {dict(y.value_counts())}")

    return ohe_cols, num_cols, poly_cols, X, y

def compute_metrics(y_true, y_pred, y_proba=None, label=""):
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    auc  = roc_auc_score(y_true, y_proba) if y_proba is not None else 0.0
    if label:
        print(f"\n   {label}:")
    print(f"      Accuracy  : {acc:.4f}")
    print(f"      F1 Score  : {f1:.4f}")
    print(f"      Precision : {prec:.4f}")
    print(f"      Recall    : {rec:.4f}")
    print(f"      ROC-AUC   : {auc:.4f}")
    return {'accuracy': acc, 'f1': f1, 'precision': prec, 'recall': rec, 'roc_auc': auc}
def build_pipeline(ohe_cols, num_cols, poly_cols, estimator):
    other_num   = [c for c in num_cols if c not in poly_cols]
    poly_branch = Pipeline([
        ('scaler', StandardScaler()),
        ('poly',   PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
    ])
    transformers = []
    if ohe_cols:
        transformers.append(('ohe',
            OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False),
            ohe_cols))
    if poly_cols:
        transformers.append(('poly_num', poly_branch, poly_cols))
    if other_num:
        transformers.append(('std_num', StandardScaler(), other_num))
    ct = ColumnTransformer(transformers=transformers, remainder='drop')
    return Pipeline([('preprocessor', ct), ('model', estimator)])

def train_models(ohe_cols, num_cols, poly_cols, X, y,
                 test_size=0.2, random_state=42):
    print("\n" + "=" * 70)
    print("STEP 5: MODEL TRAINING & COMPARISON")
    print("=" * 70)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)
    print(f"\n   Train: {len(X_tr):,}  |  Test: {len(X_te):,}")

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

    configs = {
        "Logistic Regression": {
            "pipe" : build_pipeline(ohe_cols, num_cols, poly_cols,
                                    LogisticRegression(max_iter=2000, random_state=random_state)),
            "grid" : {"model__C": [0.01, 0.1, 1, 10, 100]}
        },
        "Random Forest": {
            "pipe" : build_pipeline(ohe_cols, num_cols, poly_cols,
                                    RandomForestClassifier(random_state=random_state)),
            "grid" : {"model__n_estimators": [100, 200],
                      "model__max_depth"   : [None, 10, 20]}
        },
        "Gradient Boosting": {
            "pipe" : build_pipeline(ohe_cols, num_cols, poly_cols,
                                    GradientBoostingClassifier(random_state=random_state)),
            "grid" : {"model__n_estimators" : [100, 200],
                      "model__learning_rate": [0.05, 0.1]}
        },
    }

    results = {}
    for name, cfg in configs.items():
        print(f"\n{'─'*60}")
        print(f"  MODEL: {name}")
        print(f"{'─'*60}")

        gs = GridSearchCV(cfg["pipe"], cfg["grid"], cv=cv,
                          scoring='roc_auc', n_jobs=-1, refit=True)
        gs.fit(X_tr, y_tr)
        best = gs.best_estimator_
        print(f"   Best params: {gs.best_params_}")

        y_pred_te  = best.predict(X_te)
        y_proba_te = best.predict_proba(X_te)[:, 1] \
            if hasattr(best, 'predict_proba') else None

        compute_metrics(y_tr, best.predict(X_tr), label="Train")
        test_m = compute_metrics(y_te, y_pred_te, y_proba_te, label="Test")

        cv_auc = cross_val_score(best, X_tr, y_tr, cv=cv,
                                  scoring='roc_auc', n_jobs=-1)
        print(f"\n   CV ROC-AUC : {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")
        print(f"\n{classification_report(y_te, y_pred_te, target_names=['Non-Diabetic','Diabetic'])}")

        results[name] = {
            'pipeline'    : best,
            'X_tr': X_tr, 'X_te': X_te,
            'y_tr': y_tr, 'y_te': y_te,
            'y_pred_te'   : y_pred_te,
            'y_proba_te'  : y_proba_te,
            'test_metrics': test_m,
            'cv_auc_mean' : cv_auc.mean(),
        }

    print("\n" + "=" * 70)
    print("COMPARATIVE PERFORMANCE - TEST SET")
    print("=" * 70)
    print(f"{'Model':<25} {'Acc':>8} {'F1':>8} {'Prec':>8} {'Recall':>8} {'AUC':>8}")
    print("-" * 70)
    best_name, best_auc = None, -np.inf
    for name, res in results.items():
        m = res['test_metrics']
        print(f"{name:<25} {m['accuracy']:>8.4f} {m['f1']:>8.4f} "
              f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['roc_auc']:>8.4f}")
        if m['roc_auc'] > best_auc:
            best_auc, best_name = m['roc_auc'], name
    print(f"\n  Best Model: {best_name}  (AUC = {best_auc:.4f})")

    rf_pipe = results['Random Forest']['pipeline']
    try:
        feat_names  = rf_pipe.named_steps['preprocessor'].get_feature_names_out()
        importances = rf_pipe.named_steps['model'].feature_importances_
        feat_imp = pd.DataFrame({'feature': feat_names, 'importance': importances}
                                ).sort_values('importance', ascending=False)
        print("\nTop 10 Features (Random Forest):")
        for _, row in feat_imp.head(10).iterrows():
            print(f"   {str(row['feature']):<40}: {row['importance']:.4f}")
        results['feature_importance'] = feat_imp
    except Exception as e:
        print(f"   Feature importance error: {e}")
        results['feature_importance'] = pd.DataFrame()

    results['best_model_name']    = best_name
    results['primary_model_name'] = 'Random Forest'
    return results

def plot_all(results, df_original):
    print("\n Generating plots...")
    primary = results['primary_model_name']
    pdata   = results[primary]
    model_names = [n for n in results if n not in
                   ('feature_importance','best_model_name','primary_model_name')]
    colors = ['#2196F3', '#4CAF50', '#FF9800']

    def save(fname):
        out = os.path.join(BASE_DIR, fname)
        plt.savefig(out, dpi=150, bbox_inches='tight')
        print(f"   Saved: {out}")

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f"{primary} - Model Evaluation", fontsize=16, fontweight='bold')
    cm = confusion_matrix(pdata['y_te'], pdata['y_pred_te'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                xticklabels=['Non-Diabetic','Diabetic'],
                yticklabels=['Non-Diabetic','Diabetic'])
    axes[0, 0].set_title(f"Confusion Matrix  |  Acc={pdata['test_metrics']['accuracy']:.4f}")
    axes[0, 0].set_ylabel('Actual'); axes[0, 0].set_xlabel('Predicted')
    for name, col in zip(model_names, colors):
        yp = results[name]['y_proba_te']
        if yp is not None:
            fpr, tpr, _ = roc_curve(results[name]['y_te'], yp)
            auc = results[name]['test_metrics']['roc_auc']
            axes[0, 1].plot(fpr, tpr, color=col, lw=2, label=f"{name} (AUC={auc:.3f})")
    axes[0, 1].plot([0,1],[0,1],'k--', lw=1)
    axes[0, 1].set_title('ROC Curves - All Models')
    axes[0, 1].set_xlabel('FPR'); axes[0, 1].set_ylabel('TPR')
    axes[0, 1].legend(fontsize=8); axes[0, 1].grid(True, alpha=0.3)
    if not results['feature_importance'].empty:
        top = results['feature_importance'].head(10)
        axes[1, 0].barh(range(len(top)), top['importance'], color='steelblue')
        axes[1, 0].set_yticks(range(len(top)))
        axes[1, 0].set_yticklabels(top['feature'].astype(str), fontsize=8)
        axes[1, 0].set_title('Top 10 Feature Importances')
        axes[1, 0].set_xlabel('Importance'); axes[1, 0].grid(True, alpha=0.3, axis='x')
    if pdata['y_proba_te'] is not None:
        for lbl, col in [(0,'#2196F3'),(1,'#F44336')]:
            mask = pdata['y_te'].values == lbl
            axes[1, 1].hist(pdata['y_proba_te'][mask], bins=30, alpha=0.6,
                            color=col, label='Non-Diabetic' if lbl==0 else 'Diabetic',
                            edgecolor='black')
        axes[1, 1].set_title(f"Probability Distribution  |  AUC={pdata['test_metrics']['roc_auc']:.4f}")
        axes[1, 1].set_xlabel('Probability'); axes[1, 1].set_ylabel('Count')
        axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)
    plt.tight_layout(); save('model_evaluation.png'); plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Comparative Model Performance", fontsize=14, fontweight='bold')
    short = [n.replace(" Regression","").replace(" Boosting"," Boost") for n in model_names]
    for ax, metric, title, ylabel in zip(
        axes, ['accuracy', 'f1', 'roc_auc'],
        ['Accuracy (higher=better)', 'F1 Score (higher=better)', 'ROC-AUC (higher=better)'],
        ['Accuracy', 'F1', 'ROC-AUC']
    ):
        vals = [results[n]['test_metrics'][metric] for n in model_names]
        bars = ax.bar(short, vals, color=colors[:len(model_names)])
        ax.set_title(title); ax.set_ylabel(ylabel)
        ax.set_xticklabels(short, rotation=15, ha='right', fontsize=9)
        ax.set_ylim(0, 1.10); ax.grid(True, alpha=0.3, axis='y')
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)
    plt.tight_layout(); save('model_comparison.png'); plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Diabetes Dataset - Data Distributions", fontsize=14, fontweight='bold')
    for lbl, col in [(0,'#2196F3'),(1,'#F44336')]:
        sub = df_original[df_original['Diagnosis']==lbl]
        axes[0,0].hist(sub['Glucose'], bins=30, alpha=0.6, color=col,
                        label='Non-Diabetic' if lbl==0 else 'Diabetic', edgecolor='black')
    axes[0,0].set_title('Glucose by Diagnosis'); axes[0,0].legend(); axes[0,0].grid(True, alpha=0.3)
    axes[0,1].hist(df_original['Age'], bins=30, color='coral', edgecolor='black', alpha=0.8)
    axes[0,1].set_title('Age Distribution'); axes[0,1].grid(True, alpha=0.3)
    axes[0,2].hist(df_original['BMI'], bins=30, color='green', edgecolor='black', alpha=0.8)
    axes[0,2].set_title('BMI Distribution'); axes[0,2].grid(True, alpha=0.3)
    dc = df_original['Diagnosis'].value_counts()
    axes[1,0].pie(dc.values, labels=['Non-Diabetic','Diabetic'],
                  autopct='%1.1f%%', colors=['#2196F3','#F44336'])
    axes[1,0].set_title('Diagnosis Distribution')
    axes[1,1].hist(df_original['Insulin'].clip(0,500), bins=40,
                   color='purple', alpha=0.8, edgecolor='black')
    axes[1,1].set_title('Insulin Distribution'); axes[1,1].grid(True, alpha=0.3)
    for lbl, col in [(0,'#2196F3'),(1,'#F44336')]:
        sub = df_original[df_original['Diagnosis']==lbl]
        axes[1,2].scatter(sub['BMI'], sub['Glucose'], alpha=0.3, s=10, color=col,
                           label='Non-Diabetic' if lbl==0 else 'Diabetic')
    axes[1,2].set_title('BMI vs Glucose'); axes[1,2].set_xlabel('BMI')
    axes[1,2].set_ylabel('Glucose'); axes[1,2].legend(); axes[1,2].grid(True, alpha=0.3)
    plt.tight_layout(); save('data_distribution.png'); plt.close()

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(df_original.select_dtypes(include=[np.number]).corr(),
                annot=True, fmt='.2f', cmap='coolwarm', center=0,
                ax=ax, cbar_kws={'shrink': 0.8})
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout(); save('correlation_heatmap.png'); plt.close()
    print("   All plots saved!")

def save_model(results, ohe_cols, num_cols, poly_cols):
    primary  = results['primary_model_name']
    pipeline = results[primary]['pipeline']
    path     = os.path.join(BASE_DIR, 'diabetes_prediction_model.pkl')
    joblib.dump({
        'model'          : pipeline,
        'scaler'         : pipeline.named_steps['preprocessor'],
        'feature_columns': ohe_cols + num_cols,
        'performance'    : results[primary]['test_metrics'],
        'ohe_cols'       : ohe_cols,
        'num_cols'       : num_cols,
        'poly_cols'      : poly_cols,
    }, path)
    print(f"\n  Model saved to: {path}")
    return path

def launch_ui(model_path):
    try:
        import customtkinter as ctk
        from tkinter import messagebox
    except ImportError:
        print("\n  customtkinter not installed. Run: pip install customtkinter")
        return

    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("blue")

    C = {
        'primary':   '#A8D5BA',   # mint green      — header bg
        'secondary': '#4CAF82',   # medium mint      — predict button / progress
        'accent':    '#1B5E3B',   # deep green       — label text
        'success':   '#1B5E20',   # dark green       — success border
        'warning':   '#E65100',   # orange           — warning chip
        'danger':    '#B71C1C',   # dark red         — danger border
        'panel':     '#E8F5E9',   # light mint       — panel / window bg
        'entry':     '#F1FAF3',   # near-white mint  — entry bg
        'text':      '#000000',   # BLACK            — all main text
        'subtext':   '#000000',   # BLACK            — secondary text
        'border':    '#66BB6A',   # mint green       — all borders
        'card_diab': '#FFE8E8',   # light red        — diabetic result card
        'card_ok':   '#E8F5E9',   # light mint       — non-diabetic result card
        'divider':   '#66BB6A',   # mint green       — divider line
        'cell':      '#F1FAF3',   # near-white mint  — summary cell bg
        'btn_clear': '#546E7A',   # dark grey-blue   — clear button
    }

    class App(ctk.CTk):
        def __init__(self):
            super().__init__()
            self.title("🩺 Smart Diabetes Predictor")
            self.geometry("960x750")
            self.resizable(False, False)
            self.configure(fg_color=C['panel'])

            self.model_info        = None
            self.animation_running = False
            self.loading_dots      = 0
            self._header_tick      = 0

            try:
                if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
                    self.model_info = joblib.load(model_path)
                    print("  UI: model loaded")
                else:
                    print("  UI: model not found - using rule-based fallback")
            except Exception as e:
                print(f"  UI: model load error: {e}")

            self._build_ui()
            self._center()

        def _center(self):
            w, h = 960, 750
            sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
            self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

        def _clear_scroll(self):
            for w in self.scroll.winfo_children():
                w.destroy()

        def _build_ui(self):
            main = ctk.CTkFrame(self, fg_color="transparent")
            main.pack(fill="both", expand=True, padx=16, pady=14)
            self._header(main)
            self._inputs(main)
            self._results_panel(main)
            self._footer(main)

        def _header(self, parent):
            hdr = ctk.CTkFrame(parent, fg_color=C['primary'],
                                corner_radius=15, height=72)
            hdr.pack(fill="x", pady=(0, 10))
            hdr.pack_propagate(False)

            left = ctk.CTkFrame(hdr, fg_color="transparent")
            left.pack(side="left", padx=20, pady=8, fill="y")
            ctk.CTkLabel(left, text="🩺",
                         font=ctk.CTkFont(size=28)).pack(side="left", padx=(0, 12))
            ts = ctk.CTkFrame(left, fg_color="transparent")
            ts.pack(side="left", fill="y")
            ctk.CTkLabel(ts, text="Smart Diabetes Predictor",
                         font=ctk.CTkFont(size=22, weight="bold"),
                         text_color=C['text']).pack(anchor="w")
            ctk.CTkLabel(ts, text="AI-powered diabetes risk assessment",
                         font=ctk.CTkFont(size=11),
                         text_color=C['accent']).pack(anchor="w")

            def pulse():
                shades = ['#A8D5BA', '#9ECFB0', '#A8D5BA', '#B2DBC2']
                try: hdr.configure(fg_color=shades[self._header_tick % 4])
                except Exception: pass
                self._header_tick += 1
                self.after(900, pulse)
            pulse()

        def _inputs(self, parent):
            frame = ctk.CTkFrame(parent, fg_color=C['panel'],
                                  corner_radius=15, border_width=2,
                                  border_color=C['border'])
            frame.pack(fill="x", pady=(0, 10))
            inner = ctk.CTkFrame(frame, fg_color="transparent")
            inner.pack(fill="both", padx=24, pady=14)

            def field(par, label, ph):
                col = ctk.CTkFrame(par, fg_color="transparent")
                col.pack(side="left", expand=True, fill="x", padx=(0, 12))
                ctk.CTkLabel(col, text=label,
                             font=ctk.CTkFont(size=12, weight="bold"),
                             text_color=C['accent']).pack(anchor="w", pady=(0, 3))
                e = ctk.CTkEntry(col, placeholder_text=ph,
                                  height=34, font=ctk.CTkFont(size=13),
                                  fg_color=C['entry'],
                                  text_color=C['text'],
                                  placeholder_text_color="#555555",
                                  border_color=C['border'],
                                  border_width=2, corner_radius=10)
                e.pack(fill="x")
                return e

            r1 = ctk.CTkFrame(inner, fg_color="transparent")
            r1.pack(fill="x", pady=(0, 10))
            self.e_preg    = field(r1, "  Pregnancies",           "e.g. 2")
            self.e_gluc    = field(r1, "  Glucose (mg/dL)",       "e.g. 120")
            self.e_bp      = field(r1, "  Blood Pressure (mmHg)", "e.g. 70")

            r2 = ctk.CTkFrame(inner, fg_color="transparent")
            r2.pack(fill="x", pady=(0, 10))
            self.e_skin    = field(r2, "  Skin Thickness (mm)",   "e.g. 20")
            self.e_insulin = field(r2, "  Insulin (μU/mL)",       "e.g. 80")
            self.e_bmi     = field(r2, "  BMI",                   "e.g. 25.0")

            r3 = ctk.CTkFrame(inner, fg_color="transparent")
            r3.pack(fill="x")
            self.e_dpf     = field(r3, "  Diabetes Pedigree Fn",  "e.g. 0.5")
            self.e_age     = field(r3, "  Age",                    "e.g. 35")

            btn_col = ctk.CTkFrame(r3, fg_color="transparent")
            btn_col.pack(side="left", padx=(18, 0), fill="y")
            ctk.CTkButton(btn_col, text="  Predict",
                          command=self._predict,
                          width=160, height=38,
                          font=ctk.CTkFont(size=14, weight="bold"),
                          fg_color=C['secondary'],
                          hover_color=C['accent'],
                          text_color="#FFFFFF",
                          corner_radius=12).pack(pady=(18, 6))
            ctk.CTkButton(btn_col, text="  Clear",
                          command=self._clear,
                          width=160, height=38,
                          font=ctk.CTkFont(size=13),
                          fg_color=C['btn_clear'],
                          hover_color="#546E7A",
                          text_color="#FFFFFF",
                          corner_radius=12).pack()

        def _results_panel(self, parent):
            frame = ctk.CTkFrame(parent, fg_color=C['panel'],
                                  corner_radius=15, border_width=2,
                                  border_color=C['border'])
            frame.pack(fill="both", expand=True)

            hdr = ctk.CTkFrame(frame, fg_color="transparent", height=42)
            hdr.pack(fill="x", padx=20, pady=(10, 0))
            hdr.pack_propagate(False)
            ctk.CTkLabel(hdr, text="  Prediction Result",
                         font=ctk.CTkFont(size=20, weight="bold"),
                         text_color=C['accent']).pack(side="left", anchor="center")
            self._status_lbl = ctk.CTkLabel(hdr, text="",
                                             font=ctk.CTkFont(size=12),
                                             text_color=C['subtext'])
            self._status_lbl.pack(side="right", anchor="center")

            ctk.CTkFrame(frame, fg_color=C['divider'], height=2).pack(fill="x", padx=20)

            self.scroll = ctk.CTkScrollableFrame(
                frame, fg_color="transparent",
                scrollbar_button_color=C['secondary'],
                scrollbar_button_hover_color=C['accent'])
            self.scroll.pack(fill="both", expand=True, padx=20, pady=(10, 16))
            self._empty_state()

        def _footer(self, parent):
            f = ctk.CTkFrame(parent, fg_color="transparent", height=26)
            f.pack(fill="x", pady=(6, 0))
            f.pack_propagate(False)
            ctk.CTkLabel(f,
                text="  AI-powered diabetes risk assessment  |  © 2026 Smart Diabetes Predictor",
                font=ctk.CTkFont(size=11),
                text_color=C['accent']).pack(expand=True)

        def _empty_state(self):
            f = ctk.CTkFrame(self.scroll, fg_color="transparent")
            f.pack(expand=True, fill="both", pady=40)
            ctk.CTkLabel(f, text="🔍", font=ctk.CTkFont(size=58)).pack()
            ctk.CTkLabel(f, text="Enter patient details above to get a prediction",
                         font=ctk.CTkFont(size=14),
                         text_color=C['text']).pack(pady=(8, 0))
            ctk.CTkLabel(f, text="Fill in all fields and click Predict",
                         font=ctk.CTkFont(size=12),
                         text_color=C['subtext']).pack(pady=(4, 0))

        def _clear(self):
            for e in [self.e_preg, self.e_gluc, self.e_bp,
                      self.e_skin, self.e_insulin, self.e_bmi,
                      self.e_dpf, self.e_age]:
                e.delete(0, 'end')
            self._clear_scroll()
            self._status_lbl.configure(text="")
            self._empty_state()

        def _predict(self):
            try:
                vals = {
                    'Pregnancies'             : float(self.e_preg.get()),
                    'Glucose'                 : float(self.e_gluc.get()),
                    'BloodPressure'           : float(self.e_bp.get()),
                    'SkinThickness'           : float(self.e_skin.get()),
                    'Insulin'                 : float(self.e_insulin.get()),
                    'BMI'                     : float(self.e_bmi.get()),
                    'DiabetesPedigreeFunction': float(self.e_dpf.get()),
                    'Age'                     : float(self.e_age.get()),
                }
            except ValueError:
                messagebox.showwarning("Invalid Input",
                                       "Please fill ALL fields with valid numbers!")
                return
            self._show_loading()
            threading.Thread(target=self._run_pred, args=(vals,), daemon=True).start()

        def _show_loading(self):
            self._clear_scroll()
            self.animation_running = True
            self._status_lbl.configure(text="Analysing...")
            f = ctk.CTkFrame(self.scroll, fg_color="transparent")
            f.pack(expand=True, fill="both", pady=40)
            self._load_lbl = ctk.CTkLabel(f, text="  Analysing patient data",
                                           font=ctk.CTkFont(size=18, weight="bold"),
                                           text_color=C['accent'])
            self._load_lbl.pack(pady=(0, 16))
            bar = ctk.CTkProgressBar(f, width=340, mode="indeterminate",
                                      fg_color=C['border'],
                                      progress_color=C['secondary'],
                                      corner_radius=6)
            bar.pack(); bar.start()
            def anim():
                if self.animation_running:
                    self.loading_dots = (self.loading_dots + 1) % 4
                    try:
                        self._load_lbl.configure(
                            text=f"🩺  Analysing patient data{'.' * self.loading_dots}")
                    except Exception: pass
                    self.after(300, anim)
            anim()

        def _run_pred(self, vals):
            time.sleep(1.2)
            result = self._get_pred(vals)
            self.after(0, lambda: self._show_result(result, vals))

        def _get_pred(self, vals):
            if self.model_info is None:
                risk = (3*(vals['Glucose']>126) + 2*(vals['BMI']>30) +
                        (vals['Age']>45) + (vals['Insulin']>150))
                prob = min(risk/7.0, 0.99)
                pred = 1 if prob >= 0.5 else 0
                return {'prediction': pred,
                        'label': 'Diabetic' if pred==1 else 'Non-Diabetic',
                        'probability': prob, 'source': 'rule-based fallback'}
            try:
                model    = self.model_info['model']
                ohe_cols = self.model_info.get('ohe_cols', [])
                num_cols = self.model_info.get('num_cols', [])
                v = vals.copy()
                v['high_glucose']          = int(v['Glucose'] > 126)
                v['high_bmi']              = int(v['BMI'] > 30)
                v['high_insulin']          = int(v['Insulin'] > 150)
                v['older_patient']         = int(v['Age'] > 45)
                v['glucose_x_bmi']         = v['Glucose'] * v['BMI']
                v['age_x_bmi']             = v['Age'] * v['BMI']
                v['pregnancies_x_glucose'] = v['Pregnancies'] * v['Glucose']
                age = v['Age']
                v['age_group'] = ('young' if age<=30 else 'middle' if age<=45
                                  else 'senior' if age<=60 else 'elderly')
                bmi = v['BMI']
                v['bmi_category'] = ('underweight' if bmi<18.5 else 'normal' if bmi<25
                                      else 'overweight' if bmi<30 else 'obese')
                glc = v['Glucose']
                v['glucose_risk'] = ('normal' if glc<=100 else
                                      'prediabetic' if glc<=126 else 'diabetic')
                feat  = pd.DataFrame([{c: v.get(c,0) for c in ohe_cols+num_cols}])
                pred  = model.predict(feat)[0]
                proba = model.predict_proba(feat)[0][1] \
                    if hasattr(model,'predict_proba') else None
                return {'prediction': int(pred),
                        'label': 'Diabetic' if pred==1 else 'Non-Diabetic',
                        'probability': float(proba) if proba is not None else None,
                        'source': 'Random Forest ML model'}
            except Exception as e:
                print(f"Prediction error: {e}")
                return {'prediction': 0, 'label': 'Error - check console',
                        'probability': None, 'source': f'error: {e}'}

        def _show_result(self, result, vals):
            self.animation_running = False
            self._clear_scroll()

            prob    = result['probability']
            is_diab = result['prediction'] == 1

            self._status_lbl.configure(
                text=f"Analysis complete  •  {result['source']}")

            border_col = C['danger']    if is_diab else C['success']
            card_color = C['card_diab'] if is_diab else C['card_ok']
            icon       = "⚠️" if is_diab else "✅"

            card = ctk.CTkFrame(self.scroll,
                                 fg_color=card_color, corner_radius=15,
                                 border_width=2, border_color=border_col)
            card.pack(fill="x", padx=6, pady=(0, 14))
            c = ctk.CTkFrame(card, fg_color="transparent")
            c.pack(fill="both", padx=24, pady=20)

            ctk.CTkLabel(c, text=f"{icon}  Diagnosis: {result['label']}",
                         font=ctk.CTkFont(size=22, weight="bold"),
                         text_color=border_col).pack(anchor="w", pady=(0, 10))

            if prob is not None:
                pr = ctk.CTkFrame(c, fg_color="transparent")
                pr.pack(fill="x", pady=(0, 8))
                ctk.CTkLabel(pr, text=f"  Risk Probability: {prob:.1%}",
                             font=ctk.CTkFont(size=15),
                             text_color=C['text']).pack(side="left")
                risk_lbl   = ("High Risk"   if prob>=0.7 else
                              "Medium Risk" if prob>=0.4 else "Low Risk")
                risk_color = (C['danger']  if prob>=0.7 else
                              C['warning'] if prob>=0.4 else C['success'])
                chip = ctk.CTkFrame(pr, fg_color=C['entry'], corner_radius=8,
                                     border_width=1, border_color=C['border'])
                chip.pack(side="left", padx=12)
                ctk.CTkLabel(chip, text=f"  {risk_lbl}  ",
                             font=ctk.CTkFont(size=12, weight="bold"),
                             text_color=risk_color).pack(pady=4)

                br = ctk.CTkFrame(c, fg_color="transparent")
                br.pack(fill="x", pady=(0, 10))
                ctk.CTkLabel(br, text="Risk Level:",
                             font=ctk.CTkFont(size=12),
                             text_color=C['text']).pack(side="left")
                pb = ctk.CTkProgressBar(br, width=300, height=12,
                                         fg_color=C['border'],
                                         progress_color=border_col, corner_radius=6)
                pb.pack(side="left", padx=10); pb.set(prob)

            # Divider
            ctk.CTkFrame(c, fg_color=C['divider'], height=2).pack(fill="x", pady=(6, 10))

            # Patient summary — EXACT SAME fields and values as before
            ctk.CTkLabel(c, text="  Patient Summary",
                         font=ctk.CTkFont(size=14, weight="bold"),
                         text_color=C['accent']).pack(anchor="w", pady=(0, 6))
            grid = ctk.CTkFrame(c, fg_color="transparent")
            grid.pack(fill="x")

            fields = [
                (" Pregnancies",       vals['Pregnancies'],              ""),
                (" Glucose",           vals['Glucose'],                  "mg/dL"),
                (" Blood Pressure",    vals['BloodPressure'],            "mmHg"),
                (" Skin Thickness",    vals['SkinThickness'],            "mm"),
                (" Insulin",           vals['Insulin'],                  "μU/mL"),
                (" BMI",               vals['BMI'],                      ""),
                (" DPF",              vals['DiabetesPedigreeFunction'],  ""),
                (" Age",               vals['Age'],                      "yrs"),
            ]
            row_f = None
            for i, (lbl, val, unit) in enumerate(fields):
                if i % 2 == 0:
                    row_f = ctk.CTkFrame(grid, fg_color="transparent")
                    row_f.pack(fill="x", pady=2)
                cell = ctk.CTkFrame(row_f, fg_color=C['cell'],
                                     corner_radius=8, border_width=1,
                                     border_color=C['border'])
                cell.pack(side="left", expand=True, fill="x",
                          padx=(0 if i%2==0 else 8, 0))
                ctk.CTkLabel(cell, text=lbl,
                             font=ctk.CTkFont(size=11),
                             text_color=C['subtext']).pack(anchor="w", padx=10, pady=(4,0))
                ctk.CTkLabel(cell, text=f"{val:.1f} {unit}".strip(),
                             font=ctk.CTkFont(size=13, weight="bold"),
                             text_color=C['text']).pack(anchor="w", padx=10, pady=(0,4))

            rec = ctk.CTkFrame(self.scroll, fg_color=C['entry'],
                                corner_radius=13, border_width=2,
                                border_color=C['border'])
            rec.pack(fill="x", padx=6, pady=6)
            rc = ctk.CTkFrame(rec, fg_color="transparent")
            rc.pack(fill="both", padx=20, pady=14)
            ctk.CTkLabel(rc, text="  Recommendations",
                         font=ctk.CTkFont(size=15, weight="bold"),
                         text_color=C['accent']).pack(anchor="w", pady=(0, 8))
            recs = ([
                "  Please consult a healthcare professional immediately",
                "  Adopt a low-sugar, high-fibre diet",
                "  Engage in regular physical activity (30 min/day)",
                "  Monitor blood glucose levels regularly",
                "  Discuss medication options with your doctor",
            ] if is_diab else [
                "  Current risk level is low — maintain healthy habits",
                "  Continue balanced diet with vegetables & whole grains",
                "  Stay physically active to keep risk low",
                "  Schedule annual health check-ups",
                "  Stay hydrated and maintain healthy body weight",
            ])
            for r in recs:
                ctk.CTkLabel(rc, text=r, font=ctk.CTkFont(size=12),
                             text_color=C['text'], anchor="w").pack(anchor="w", pady=2)

            self.after(0, lambda cv=card: cv.pack_configure(pady=(0, 14)))

    print("\n" + "=" * 70)
    print("LAUNCHING DIABETES PREDICTION UI")
    print("=" * 70)
    app = App()
    app.mainloop()

def main():
    print("\n" + "=" * 70)
    print("DIABETES PREDICTION SYSTEM")
    print("    Classification Models | Improved ML Pipeline")
    print("=" * 70)

    df = load_diabetes_data()
    if df is None:
        print(f"\n  No valid CSV found in:\n   {BASE_DIR}")
        print("   Put your CSV file there and run again.")
        input("\nPress Enter to exit...")
        return

    explore_data(df)
    df_proc = preprocess_data(df)
    ohe_cols, num_cols, poly_cols, X, y = prepare_features(df_proc)
    results = train_models(ohe_cols, num_cols, poly_cols, X, y)
    plot_all(results, df)
    model_path = save_model(results, ohe_cols, num_cols, poly_cols)

    tm = results[results['primary_model_name']]['test_metrics']
    print("\n" + "=" * 70)
    print(f"FINAL - {results['primary_model_name']}")
    print("=" * 70)
    print(f"   Accuracy  : {tm['accuracy']:.4f}")
    print(f"   F1 Score  : {tm['f1']:.4f}")
    print(f"   Precision : {tm['precision']:.4f}")
    print(f"   Recall    : {tm['recall']:.4f}")
    print(f"   ROC-AUC   : {tm['roc_auc']:.4f}")
    print(f"\n   Best model: {results['best_model_name']}")

    launch_ui(model_path)


if __name__ == "__main__":
    main()