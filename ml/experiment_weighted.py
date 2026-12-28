"""EARLIER EXPERIMENT 2 (weighted model). Not the production workflow; writes only to results/improved."""
import os, json, sys, joblib, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from ml.pipeline import Ordinal, add_ratios
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.ensemble import (HistGradientBoostingRegressor as H, ExtraTreesRegressor as ET,
    RandomForestRegressor as RF, GradientBoostingRegressor as GB)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error as mae, median_absolute_error as medae, root_mean_squared_error as rmse, r2_score
from xgboost import XGBRegressor
tr, te = pd.read_csv('data/train.csv'), pd.read_csv('data/test.csv')
F = [c for c in tr if c not in ('id', 'Hardness')]
dev, hold = train_test_split(tr, test_size=.2, random_state=42)
BANDS = {'1-2': (0, 3), '3-4': (3, 5), '5-6': (5, 7), '7-8': (7, 9), '9-10': (9, 11)}
band = lambda y: np.select([(y >= a) & (y < b) for a, b in BANDS.values()], list(BANDS), default='')

def score(y, p):
    y, b = np.asarray(y), band(np.asarray(y))
    bands = {k: float(mae(y[b == k], p[b == k])) for k in BANDS}
    return dict(MAE=mae(y, p), MedAE=medae(y, p), RMSE=rmse(y, p), R2=r2_score(y, p),
                balanced=float(np.mean(list(bands.values()))), bands=bands)

def weights(y, power):
    b = band(np.asarray(y)); n = pd.Series(b).value_counts()
    w = (len(b) / n[b].to_numpy()) ** power
    return w / w.mean()

def fit(model, X, y, mode):
    if mode == 'oversample':  # training rows only; repeats real rows
        b = band(np.asarray(y)); rng = np.random.default_rng(42)
        extra = np.concatenate([rng.choice(np.where(b == k)[0], max(0, 600 - (b == k).sum())) for k in BANDS])
        idx = np.r_[np.arange(len(y)), extra]; return model.fit(X.iloc[idx], y.iloc[idx])
    if mode: 
        key = model.steps[-1][0] + '__sample_weight' if hasattr(model, 'steps') else 'sample_weight'
        return model.fit(X, y, **{key: weights(y, mode)})
    return model.fit(X, y)

hp = dict(learning_rate=.06, max_iter=250, max_leaf_nodes=15, min_samples_leaf=20,
          l2_regularization=1.0, early_stopping=False, random_state=42)
et = lambda leaf=2, mf=.7: ET(150, min_samples_leaf=leaf, max_features=mf, random_state=42, n_jobs=2)
rf = lambda leaf=3, mf=.5: RF(150, min_samples_leaf=leaf, max_features=mf, random_state=42, n_jobs=2)
C = {'Original boosting': (H(loss='absolute_error', **hp), None),
     'Boosting, squared loss': (H(**hp), None),
     'Boosting, sqrt weights': (H(loss='absolute_error', **hp), .5),
     'Boosting, balanced weights': (H(**hp), 1.0),
     'Boosting, oversampled': (H(loss='absolute_error', **hp), 'oversample'),
     'Gradient boosting': (GB(loss='huber', n_estimators=250, max_depth=4, random_state=42), None),
     'XGBoost': (XGBRegressor(n_estimators=350, learning_rate=.03, max_depth=5, subsample=.8, colsample_bytree=.8, n_jobs=2), None),
     'Random forest': (rf(), None), 'Random forest, deeper': (rf(2, .4), None),
     'Extra trees': (et(), None), 'Extra trees, smoother': (et(4, .6), None),
     'Extra trees, sqrt weights': (et(), .5),
     'Extra trees, ratio features': (make_pipeline(FunctionTransformer(add_ratios), et()), None),
     'Ordinal classification': (Ordinal(), None)}
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(dev, np.clip(dev.Hardness.round(), 1, 9)))
cv = {}
for name, (m, mode) in C.items():
    oof, fm = np.zeros(len(dev)), []
    for a, b in folds:
        oof[b] = fit(clone(m), dev[F].iloc[a], dev.Hardness.iloc[a], mode).predict(dev[F].iloc[b])
        fm.append(mae(dev.Hardness.iloc[b], oof[b]))
    cv[name] = score(dev.Hardness, oof) | {'MAE_sd': float(np.std(fm, ddof=1))}
    s = cv[name]; print(f"{name:28} MAE {s['MAE']:.3f} Med {s['MedAE']:.3f} RMSE {s['RMSE']:.3f} R2 {s['R2']:.3f} bal {s['balanced']:.3f}", {k: round(v, 2) for k, v in s['bands'].items()}, flush=True)
# Selection rule, fixed before the holdout: overall error may not get much worse; then best band average.
base = cv['Original boosting']
ok = [n for n, s in cv.items() if s['MAE'] <= base['MAE'] * 1.025 and s['MedAE'] <= base['MedAE'] * 1.10]
best = min(ok, key=lambda n: cv[n]['balanced']); m, mode = C[best]
print('SELECTED', best)
dm = fit(clone(m), dev[F], dev.Hardness, mode); p = dm.predict(hold[F])
old = clone(C['Original boosting'][0]).fit(dev[F], dev.Hardness).predict(hold[F])
new_s, old_s = score(hold.Hardness, p), score(hold.Hardness, old)
print('HOLDOUT old', old_s, '\nHOLDOUT new', new_s)
final = fit(clone(m), tr[F], tr.Hardness, mode)
os.makedirs('results/improved', exist_ok=True)
joblib.dump(final, 'results/improved/model_weighted_rebuilt.joblib', compress=3)
imp = permutation_importance(dm, hold[F], hold.Hardness, scoring='neg_mean_absolute_error', n_repeats=3, random_state=42)
meta = json.load(open('ml/model/meta_original.json'))
meta.update(model=best, params={k: str(v) for k, v in final.get_params(deep=False).items()})
meta['metrics'] = {'holdout': new_s | {'rows': len(hold)}, 'original_holdout': old_s,
  'cv': [{'Model': n, **s} for n, s in cv.items()],
  'importance': sorted([{'Feature': f, 'MAE increase': float(v)} for f, v in zip(F, imp.importances_mean)], key=lambda r: -r['MAE increase']),
  'points': [{'a': float(a), 'p': round(float(q), 3)} for a, q in zip(hold.Hardness[:600], p[:600])],
  'distribution': [{'band': k, 'rows': int((band(tr.Hardness.to_numpy()) == k).sum())} for k in BANDS],
  'note': 'Holdout: model trained on 80% and scored on the other 20%. Cross-validation: 5 stratified folds inside the 80%. The served model is refit on all rows.'}
json.dump(meta, open('results/improved/meta_weighted_rebuilt.json', 'w'))
import os; os.makedirs('results/improved', exist_ok=True)
pd.DataFrame([{'Model': n, **{k: v for k, v in s.items() if k != 'bands'}, **s['bands']} for n, s in cv.items()]).to_csv('results/improved/cv_comparison.csv', index=False)
pd.DataFrame({'id': te.id, 'Hardness': final.predict(te[F])}).to_csv('results/improved/submission.csv', index=False)
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
ax[0,0].scatter(hold.Hardness, p, s=5, alpha=.3); ax[0,0].plot([1,10],[1,10],'k--'); ax[0,0].set(title='Actual vs predicted (holdout)', xlabel='actual', ylabel='predicted')
ax[0,1].scatter(p, hold.Hardness - p, s=5, alpha=.3); ax[0,1].axhline(0, c='k'); ax[0,1].set(title='Residuals', xlabel='predicted')
ax[1,0].hist(tr.Hardness, bins=np.arange(.75, 10.6, .5)); ax[1,0].set(title='Target distribution')
pd.DataFrame({'original': old_s['bands'], 'selected': new_s['bands']}).plot.bar(ax=ax[1,1], title='Holdout MAE by hardness')
plt.tight_layout(); plt.savefig('results/improved/diagnostics.png', dpi=110)
