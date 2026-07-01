import os
import warnings
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score, accuracy_score, confusion_matrix,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
np.random.seed(42)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH   = os.path.join(SCRIPT_DIR, "features_training.csv")
N_SPLITS   = 10
SEED       = 42
LASSO_C    = 0.05
THRESHOLD  = 0.5


def main():
    # 1) Load data
    df   = pd.read_csv(CSV_PATH)
    y    = (df["Target"] != 5).astype(int).values          # 1 = ALS, 0 = Healthy
    X_df = df.drop(columns=[c for c in ("PatientID", "Target") if c in df.columns])
    X_df.columns = [c.replace(" ", "_").replace(".", "_").replace("%", "pct")
                    for c in X_df.columns]
    X_df = X_df.apply(pd.to_numeric, errors="coerce")
    X    = X_df.values
    cols = X_df.columns.tolist()
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())

    print(f"{CSV_PATH}")
    print(f"{len(df)} subjects | ALS={n_pos}, Healthy={n_neg}  | {X.shape[1]} features")

    # Pipeline: impute (median) -> scale -> select (LASSO L1) -> XGBoost
    pipe = Pipeline([
        ("imputer",  SimpleImputer(strategy="median")),
        ("scaler",   StandardScaler()),
        ("selector", SelectFromModel(LogisticRegression(
            penalty="l1", solver="liblinear", C=LASSO_C,
            class_weight="balanced", max_iter=2000, random_state=SEED))),
        ("clf",      XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss",
            random_state=SEED, n_jobs=-1, verbosity=0)),
    ])

    # 2) CV-10: fit the pipeline on each fold (nested selection, no leakage)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_scores   = np.full(len(y), np.nan)
    sel_per_fold = []

    print(f"\nCV-{N_SPLITS}: LASSO + XGBoost per fold")
    for fold, (idx_train, idx_test) in enumerate(cv.split(X, y), start=1):
        # scale_pos_weight based on the balance of the training fold
        spw = int((1 - y[idx_train]).sum()) / max(int(y[idx_train].sum()), 1)
        pipe.set_params(clf__scale_pos_weight=spw)
        pipe.fit(X[idx_train], y[idx_train])
        oof_scores[idx_test] = pipe.predict_proba(X[idx_test])[:, 1]

        mask = pipe.named_steps["selector"].get_support()
        sel_per_fold.append([c for c, m in zip(cols, mask) if m])
        print(f"    Fold {fold:2d}/{N_SPLITS}  ->  {int(mask.sum())} features")

    # OOF metrics (threshold 0.5)
    yhat    = (oof_scores >= THRESHOLD).astype(int)
    metrics = {
        "auc":              float(roc_auc_score(y, oof_scores)),
        "chosen_thr":       THRESHOLD,
        "sens":             float(recall_score(y, yhat)),
        "spec":             float(recall_score(y, yhat, pos_label=0)),
        "f1":               float(f1_score(y, yhat)),
        "accuracy":         float(accuracy_score(y, yhat)),
        "confusion_matrix": confusion_matrix(y, yhat).tolist(),
    }
    sel_freq = dict(Counter(f for s in sel_per_fold for f in s).most_common())

    # 3) Final model: the same pipeline fitted on the whole dataset
    #    (only to report the set of features selected over all the data)
    pipe.set_params(clf__scale_pos_weight=n_neg / max(n_pos, 1))
    pipe.fit(X_df, y)
    mask_final   = pipe.named_steps["selector"].get_support()
    sel_features = [c for c, m in zip(cols, mask_final) if m]

    # 4) Print results
    cm = metrics["confusion_matrix"]
    print(f"\n{len(sel_features)} selected features:")
    for feat in sel_features:
        print(f"    - {feat:<24s} ({sel_freq.get(feat, 0):2d}/{N_SPLITS} folds)")

    print(f"\nMetrics (CV-{N_SPLITS} OOF · threshold={THRESHOLD}):")
    print(f"    AUC ={metrics['auc']:.3f}   F1  ={metrics['f1']:.3f}")
    print(f"    Sens={metrics['sens']:.3f}   Spec={metrics['spec']:.3f}   Acc={metrics['accuracy']:.3f}")

    print(f"\nConfusion matrix:")
    print(f"                 Pred Healthy   Pred ALS")
    print(f"    Real Healthy      {cm[0][0]:5d}      {cm[0][1]:5d}")
    print(f"    Real ALS          {cm[1][0]:5d}      {cm[1][1]:5d}")


if __name__ == "__main__":
    main()
