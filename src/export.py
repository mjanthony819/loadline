"""Export the trained model to app/model.json, the file the browser reads.

Adds the pieces the app needs that training does not produce on its own:
medians for fields a student leaves blank, valid ranges, and the observed
outcome rate for each risk band on the held-out test set.
"""
import json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

RNG = 20261210
df = pd.read_csv('data/data.csv', sep=';')
df.columns = [c.strip().replace('\t', '') for c in df.columns]
df['y'] = (df['Target'] == 'Dropout').astype(int)

metrics = json.load(open('src/metrics.json'))
out = {'dataset': metrics['dataset'], 'models': {}}
for k, r in metrics['results'].items():
    out['models'][k] = {kk: r[kk] for kk in
                        ['features', 'cv_auc_mean', 'cv_auc_sd', 'test_auc', 'test_pr_auc',
                         'test_brier', 'baseline_brier', 'reliability']}
    if 'coef' in r:
        out['models'][k].update({kk: r[kk] for kk in
                                 ['coef', 'mean', 'scale', 'intercept', 'feature_names', 'confusion']})

feats = out['models']['term1_logreg']['feature_names']
out['defaults'] = {f: float(round(df[f].median(), 4)) if df[f].nunique() > 6
                   else float(round(df[f].mode().iloc[0], 4)) for f in feats}
out['ranges'] = {f: [float(df[f].min()), float(df[f].max())] for f in feats}

idx_tr, idx_te = train_test_split(df.index, test_size=0.2, random_state=RNG, stratify=df['y'])
pipe = Pipeline([('sc', StandardScaler()),
                 ('m', LogisticRegression(max_iter=5000))]).fit(df.loc[idx_tr, feats], df.loc[idx_tr, 'y'])
p = pipe.predict_proba(df.loc[idx_te, feats])[:, 1]
y = df.loc[idx_te, 'y'].values
bands = []
for lo, hi in zip([0, .15, .35, .60], [.15, .35, .60, 1.0001]):
    m = (p >= lo) & (p < hi)
    bands.append({'lo': lo, 'hi': min(hi, 1.0), 'n': int(m.sum()),
                  'observed': round(float(y[m].mean()), 3) if m.sum() else None})
out['bands'] = bands

json.dump(out, open('app/model.json', 'w'), indent=1)
print('wrote app/model.json', {k: v['test_auc'] for k, v in out['models'].items()})
print('bands', bands)
