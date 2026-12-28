import os, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
y = pd.read_csv('data/train.csv').Hardness.to_numpy(); C = 'results/experiment3/cache'
s = lambda v: np.clip(np.floor(v + .5), 1, 9)
dev, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=2026, stratify=s(y))
names = ['original','weighted','features','logtarget','hgb','rf','et','gb','xgb','cat']; base = names[:1] + names[4:]
B = {'1-2': (0,3), '3-4': (3,5), '5-6': (5,7), '7-8': (7,9), '9-10': (9,11)}
load = lambda k: {n: joblib.load(f'{C}/{k}_{n}.joblib') for n in names}
rng = np.random.default_rng(0); W = np.vstack([np.eye(len(base)), rng.dirichlet(np.ones(len(base)) * .5, 1500)])
def ensembles(D, a):
    P = {n: D[n]['pred'] for n in names}
    P['average'] = np.mean([P[n] for n in ['original','rf','xgb','cat']], axis=0)
    I = np.array([D[n]['inner'] for n in base]); w = W[np.argmin([np.abs(x @ I - y[a]).mean() for x in W])]
    P['stack'] = w @ np.array([P[n] for n in base]); return P
reps, done = [], 0
for r in range(3):
    if not all(os.path.exists(f'{C}/r{r}f{f}_{n}.joblib') for f in range(5) for n in names): continue
    full = {}
    for f, (i, j) in enumerate(StratifiedKFold(5, shuffle=True, random_state=100 + r).split(dev, s(y[dev]))):
        for n, p in ensembles(load(f'r{r}f{f}'), dev[i]).items(): full.setdefault(n, np.zeros(len(dev)))[j] = p
    reps.append(full)
def m(t, p):
    e = np.abs(t - p); out = dict(MAE=e.mean(), MedAE=np.median(e), RMSE=np.sqrt((e**2).mean()), R2=1 - (e**2).sum() / ((t - t.mean())**2).sum())
    return out | {k: e[(t >= lo) & (t < hi)].mean() for k, (lo, hi) in B.items()}
def ci(d, n=4000):
    return np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)], [2.5, 97.5])
t = y[dev]; cv = {n: pd.DataFrame([m(t, R[n]) for R in reps]).mean() for n in reps[0]}
T = ensembles(load('test'), dev); te = {n: m(y[test], p) for n, p in T.items()}
err = {n: np.mean([np.abs(t - R[n]) for R in reps], axis=0) for n in reps[0]}
te_o = np.abs(y[test] - T['original']); rows = []; hi = t >= 9; hit = y[test] >= 9
for n in cv:
    d = err[n] - err['original']; lo, up = ci(d); c, o = cv[n], cv['original']; l9, u9 = ci(d[hi])
    tl, tu = ci(np.abs(y[test] - T[n])[hit] - te_o[hit])
    passes = d.mean() <= -.02 and up < 0 and c.RMSE <= o.RMSE and c.R2 >= o.R2 and all(c[k] <= o[k] + .1 for k in B) and te[n]['MAE'] <= te['original']['MAE']
    rows.append({'Model': n, **c.round(3).to_dict(), 'MAE diff': round(d.mean(), 3), '95% CI': f'{lo:.3f} to {up:.3f}', '9-10 diff CI': f'{l9:.2f} to {u9:.2f}', 'passes': bool(n != 'original' and passes)})
R = pd.DataFrame(rows).sort_values('MAE'); E = pd.DataFrame([{'Model': n, **{k: round(float(v), 3) for k, v in te[n].items()}, '9-10 diff CI': ''} for n in R.Model])
for n in E.Model:
    a, b = ci(np.abs(y[test] - T[n])[hit] - te_o[hit]); E.loc[E.Model == n, '9-10 diff CI'] = f'{a:.2f} to {b:.2f}'
def md(df): return '\n'.join(['|' + '|'.join(df.columns) + '|', '|' + '---|' * len(df.columns)] + ['|' + '|'.join(map(str, r)) + '|' for r in df.to_numpy()])
counts = {k: (int(((t >= a) & (t < b)).sum()), int(((y[test] >= a) & (y[test] < b)).sum())) for k, (a, b) in B.items()}
open('results/experiment3/REPORT.md', 'w').write(f'''# Experiment 3: model comparison

**Complete repeats: {len(reps)} of 3 planned.** The re-evaluation split is not an independent external test set. Replacement needs an MAE gain of at least 0.020.

Synthetic Kaggle benchmark; not validated on real minerals. The test split (seed 2026) is a **re-evaluation split**, not an independent test set: every row was used in earlier work.
Nested CV: 5 outer folds, {len(reps)} of 3 planned repeats complete, 3 inner folds, identical folds for all. CatBoost, XGBoost and four tree families had 5 configurations each.
CIs are paired row bootstraps against the original. They ignore training variability and are not corrected for multiple comparisons. Band MAE columns: ranges [1,3), [3,5), [5,7), [7,9), [9,10].

Rows per range (development, re-evaluation): {counts}

## Cross-validation
{md(R)}

## Re-evaluation split
{md(E)}

Rule: MAE at least 0.02 lower with CI below zero, RMSE and R2 no worse, no range more than 0.10 worse, re-evaluation MAE no worse. Model size under 50 MB is checked separately.
''')
R.to_csv('results/experiment3/cv_comparison.csv', index=False); E.to_csv('results/experiment3/reevaluation.csv', index=False)
print(len(reps), counts); print(R.to_string(index=False)); print(E.to_string(index=False))
print({n: round(v.get('size_mb', 0), 1) for n, v in load('test').items() if 'size_mb' in v})
