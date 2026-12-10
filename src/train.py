"""Loadline: train and evaluate a term-risk model on the UCI 697 dataset.

Dataset: "Predict students' dropout and academic success" (Realinho et al., 2021),
UCI ML Repository id 697. 4,424 students from a Portuguese higher-education
institution, 36 features, 3-class outcome (Dropout / Enrolled / Graduate).

Design notes
- Target: binary "leaves without finishing" = Dropout (1) vs Enrolled+Graduate (0).
- Two feature sets, so the app can show what is known *early*:
    EARLY  = information available at/just after enrolment (no grades)
    TERM1  = EARLY + end-of-semester-1 performance
- Honest evaluation: one untouched test split (20%), stratified, fixed seed,
  used once. Model selection happens on 5-fold CV inside the training split.
- Models compared: majority baseline, logistic regression, gradient boosting.
- Calibration measured with Brier score + reliability table on the test split.
"""
import json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix

RNG = 20261210
df = pd.read_csv('data/data.csv', sep=';')
df.columns = [c.strip().replace('\t', '') for c in df.columns]
df['y'] = (df['Target'] == 'Dropout').astype(int)

EARLY = ['Marital status', 'Application mode', 'Application order', 'Course',
         'Daytime/evening attendance', 'Previous qualification',
         'Previous qualification (grade)', 'Admission grade', 'Displaced',
         'Educational special needs', 'Debtor', 'Tuition fees up to date',
         'Gender', 'Scholarship holder', 'Age at enrollment', 'International']
TERM1 = EARLY + ['Curricular units 1st sem (enrolled)', 'Curricular units 1st sem (evaluations)',
                 'Curricular units 1st sem (approved)', 'Curricular units 1st sem (grade)',
                 'Curricular units 1st sem (without evaluations)']

idx_tr, idx_te = train_test_split(df.index, test_size=0.20, random_state=RNG,
                                  stratify=df['y'])
def build(kind):
    if kind == 'logreg_cal':
        return CalibratedClassifierCV(build('logreg'), method='isotonic', cv=5)
    if kind == 'logreg':
        return Pipeline([('sc', StandardScaler()),
                         ('m', LogisticRegression(max_iter=5000, C=1.0))])
    return HistGradientBoostingClassifier(random_state=RNG, max_iter=300, learning_rate=0.06,
                                          max_leaf_nodes=15, l2_regularization=1.0)

def reliability(y, p, bins=10):
    out = []
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum() >= 20:
            out.append({'lo': round(float(lo), 2), 'hi': round(float(hi), 2),
                        'n': int(m.sum()), 'pred': round(float(p[m].mean()), 4),
                        'obs': round(float(y[m].mean()), 4)})
    return out

results = {}
for fname, feats in [('early', EARLY), ('term1', TERM1)]:
    X, y = df[feats], df['y']
    Xtr, Xte, ytr, yte = X.loc[idx_tr], X.loc[idx_te], y.loc[idx_tr], y.loc[idx_te]
    # model selection: 5-fold CV inside the training split only
    cv = StratifiedKFold(5, shuffle=True, random_state=RNG)
    for mname in ['logreg', 'logreg_cal', 'gbm']:
        scores = cross_val_score(build(mname), Xtr, ytr, cv=cv, scoring='roc_auc')
        pipe = build(mname).fit(Xtr, ytr)
        p = pipe.predict_proba(Xte)[:, 1]
        base = np.full(len(yte), ytr.mean())
        results[f'{fname}_{mname}'] = {
            'features': len(feats),
            'cv_auc_mean': round(float(scores.mean()), 4),
            'cv_auc_sd': round(float(scores.std()), 4),
            'test_auc': round(float(roc_auc_score(yte, p)), 4),
            'test_pr_auc': round(float(average_precision_score(yte, p)), 4),
            'test_brier': round(float(brier_score_loss(yte, p)), 4),
            'baseline_brier': round(float(brier_score_loss(yte, base)), 4),
            'baseline_auc': 0.5,
            'reliability': reliability(yte.values, p),
        }
        if mname == 'logreg':
            # exact per-feature contributions for the app
            coef = pipe.named_steps['m'].coef_[0]
            mean = pipe.named_steps['sc'].mean_
            scale = pipe.named_steps['sc'].scale_
            results[f'{fname}_{mname}']['coef'] = [round(float(c), 6) for c in coef]
            results[f'{fname}_{mname}']['mean'] = [round(float(m), 6) for m in mean]
            results[f'{fname}_{mname}']['scale'] = [round(float(s), 6) for s in scale]
            results[f'{fname}_{mname}']['intercept'] = round(float(pipe.named_steps['m'].intercept_[0]), 6)
            results[f'{fname}_{mname}']['feature_names'] = feats
            results[f'{fname}_{mname}']['confusion'] = confusion_matrix(yte, (p >= 0.5).astype(int)).tolist()

summary = {
    'dataset': {'name': 'Predict students dropout and academic success (UCI 697)',
                'n_rows': int(len(df)), 'n_features': len(EARLY),
                'target': 'Dropout (1) vs Enrolled/Graduate (0)',
                'positive_rate': round(float(df['y'].mean()), 4),
                'train_rows': int(len(idx_tr)), 'test_rows': int(len(idx_te)),
                'class_counts': df['Target'].value_counts().to_dict(),
                'test_positive_rate': round(float(df.loc[idx_te, 'y'].mean()), 4)},
    'results': results,
}
with open('src/metrics.json', 'w') as f:
    json.dump(summary, f, indent=1)
for k, v in results.items():
    print(k, {kk: vv for kk, vv in v.items() if kk not in ('coef','mean','scale','feature_names','reliability','confusion')})
