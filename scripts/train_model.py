import os, json, joblib, numpy as np, pandas as pd, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
from core import FEATURES
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score, confusion_matrix
df = pd.read_csv("data/training_data.csv"); X, y = df[FEATURES], df.glof_event
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=1)
models = {"logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
          "random_forest": RandomForestClassifier(300, min_samples_leaf=3, random_state=1, n_jobs=-1),
          "gradient_boosting": GradientBoostingClassifier(n_estimators=250, max_depth=3, learning_rate=.06, random_state=1)}
res, best, best_auc = {}, None, 0
for n, m in models.items():
    cv = cross_val_score(m, Xtr, ytr, cv=5, scoring="roc_auc").mean()
    m.fit(Xtr, ytr); pr = m.predict_proba(Xte)[:, 1]; pd_ = (pr >= .5).astype(int)
    res[n] = dict(cv_auc=round(cv, 4), test_auc=round(roc_auc_score(yte, pr), 4), accuracy=round(accuracy_score(yte, pd_), 4),
                  precision=round(precision_score(yte, pd_), 4), recall=round(recall_score(yte, pd_), 4), f1=round(f1_score(yte, pd_), 4),
                  confusion=confusion_matrix(yte, pd_).tolist())
    if res[n]["test_auc"] > best_auc: best, best_auc = n, res[n]["test_auc"]
model = models[best]; joblib.dump(model, "models/glof_model.joblib")
est = model[-1] if hasattr(model, "steps") else model
imp = getattr(est, "feature_importances_", None)
if imp is None: imp = np.abs(est.coef_[0])/np.abs(est.coef_[0]).sum()
json.dump({"best_model": best, "results": res, "n_train": len(Xtr), "n_test": len(Xte),
           "importance": dict(zip(FEATURES, [round(float(i), 4) for i in imp])),
           "note": "Trained on synthetic physically-motivated data. Replace with real inventories for operational use."},
          open("models/metrics.json", "w"), indent=2)
print("best:", best, res[best])
