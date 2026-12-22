"""Latih 3 model, pilih dari skor cross-validation, baru diuji di data test."""
import json, joblib, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("Data/asam_lambung.csv")
X, y = df.drop(columns="asam_lambung"), df["asam_lambung"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
cv = StratifiedKFold(5, shuffle=True, random_state=42)

kandidat = {
    "Regresi Logistik": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
                         {"logisticregression__C": [.1, 1, 10]}),
    "Random Forest": (RandomForestClassifier(random_state=42, class_weight="balanced"),
                      {"max_depth": [4, 6], "n_estimators": [100, 200]}),
    "SVM": (make_pipeline(StandardScaler(), SVC(probability=True, random_state=42, class_weight="balanced")),
            {"svc__C": [.5, 5]}),
}
model, metrik, skor_cv = {}, {}, {}
for nama, (est, grid) in kandidat.items():
    gs = GridSearchCV(est, grid, cv=cv, scoring=["recall", "f1"], refit="f1").fit(X_tr, y_tr)
    i = gs.best_index_
    skor_cv[nama] = (gs.cv_results_["mean_test_recall"][i], gs.cv_results_["mean_test_f1"][i])
    p = gs.predict(X_te)
    model[nama] = gs.best_estimator_
    metrik[nama] = {"Akurasi": accuracy_score(y_te, p), "Presisi": precision_score(y_te, p),
                    "Recall": recall_score(y_te, p), "F1": f1_score(y_te, p),
                    "AUC-ROC": roc_auc_score(y_te, gs.predict_proba(X_te)[:, 1])}

terbaik = max(skor_cv, key=skor_cv.get)
joblib.dump(model[terbaik], "model_asam_lambung.pkl")
with open("metrik.json", "w") as f:
    json.dump({"terbaik": terbaik, "metrik": metrik, "n_latih": len(X_tr), "n_uji": len(X_te)}, f, indent=2)
print(pd.DataFrame(metrik).T.round(3), "\nTerpilih:", terbaik)
