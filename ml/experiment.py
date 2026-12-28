"""Nested CV (5 folds x 3 repeats, 3 inner folds). Resumable: rerun until it prints DONE.
Writes per-fold predictions to results/experiment3/cache. Never touches the production model."""
import os, sys, time, joblib, numpy as np, pandas as pd
sys.path.insert(0, '.')
from ml.pipeline import add_ratios
from sklearn.ensemble import HistGradientBoostingRegressor as H, RandomForestRegressor as RF, ExtraTreesRegressor as ET, GradientBoostingRegressor as GB
from sklearn.model_selection import train_test_split, StratifiedKFold
from xgboost import XGBRegressor
from catboost import CatBoostRegressor as CB
T0 = time.time(); OUT = 'results/experiment3/cache'; os.makedirs(OUT, exist_ok=True)
tr = pd.read_csv('data/train.csv'); F = [c for c in tr if c not in ('id', 'Hardness')]
X, y = tr[F].to_numpy(), tr.Hardness.to_numpy()
strat = lambda v: np.clip(np.floor(v + .5), 1, 9)
dev, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=2026, stratify=strat(y))
def splits(idx, k, seed): return [(idx[a], idx[b]) for a, b in StratifiedKFold(k, shuffle=True, random_state=seed).split(idx, strat(y[idx]))]
OUTER = {f'r{r}f{f}': s for r in range(3) for f, s in enumerate(splits(dev, 5, 100 + r))}; OUTER['test'] = (dev, test)
O = dict(loss='absolute_error', learning_rate=.06, max_iter=250, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=42)
rng = np.random.default_rng(7); pick = lambda *a: a[rng.integers(len(a))]
def configs(make, n=5): return [make() for _ in range(n)]
SPACE = {
 'hgb': (lambda p: H(early_stopping=False, random_state=42, **p), [{k: O[k] for k in ('loss','learning_rate','max_iter','max_leaf_nodes','min_samples_leaf','l2_regularization')}] + configs(lambda: dict(loss=pick('absolute_error','squared_error'), learning_rate=pick(.02,.04,.08), max_iter=pick(250,400), max_leaf_nodes=pick(15,31,63), min_samples_leaf=pick(10,30,60), l2_regularization=pick(0,1,5)), 4)),
 'rf': (lambda p: RF(150, random_state=42, **p), configs(lambda: dict(min_samples_leaf=pick(1,3,8), max_features=pick(.3,.5,.8), criterion='squared_error'))),
 'et': (lambda p: ET(150, random_state=42, **p), configs(lambda: dict(min_samples_leaf=pick(1,2,5), max_features=pick(.5,.7,1.0)))),
 'gb': (lambda p: GB(random_state=42, **p), configs(lambda: dict(loss=pick('huber','absolute_error'), n_estimators=pick(150,250), learning_rate=pick(.03,.08), max_depth=pick(3,4), subsample=pick(.7,1.0)))),
 'xgb': (lambda p: XGBRegressor(n_jobs=1, random_state=42, **p), configs(lambda: dict(objective=pick('reg:absoluteerror','reg:squarederror'), n_estimators=pick(250,450), learning_rate=pick(.02,.05), max_depth=pick(3,5,7), subsample=.8, min_child_weight=pick(1,10)))),
 'cat': (lambda p: CB(verbose=0, thread_count=1, random_seed=42, allow_writing_files=False, **p), configs(lambda: dict(loss_function=pick('MAE','RMSE'), iterations=pick(400,700), learning_rate=pick(.03,.08), depth=pick(4,6), l2_leaf_reg=pick(3,10)))),
}
def feats(A):
    Z = add_ratios(A); return np.column_stack([Z, A[:, 3-1] - A[:, 4-1], A[:, 9-1] - A[:, 8-1], A[:, 1] / (A[:, 10] + 1e-9)])
def fixed(name, a, b):
    if name == 'original': return H(**O).fit(X[a], y[a]).predict(X[b])
    if name == 'weighted':
        g = np.digitize(y[a], [3,5,7,9]); w = (len(a) / np.bincount(g)[g]) ** .5
        return H(**O).fit(X[a], y[a], sample_weight=w / w.mean()).predict(X[b])
    if name == 'features': return H(**O).fit(feats(X[a]), y[a]).predict(feats(X[b]))
    if name == 'logtarget': return np.expm1(H(**{**O, 'loss': 'squared_error'}).fit(X[a], np.log1p(y[a])).predict(X[b]))
for key, (a, b) in [(k, v) for k, v in OUTER.items() if k == os.getenv('ONLY', k)]:
    inner = splits(a, 3, 5); pos = {i: n for n, i in enumerate(a)}
    for name in ['original', 'weighted', 'features', 'logtarget', *SPACE]:
        f = f'{OUT}/{key}_{name}.joblib'
        if os.path.exists(f): continue
        if time.time() - T0 > float(os.getenv('BUDGET', 215)): print('MORE', len(os.listdir(OUT))); sys.exit()
        res = {}
        if name == 'original' or name in SPACE:
            best = None
            for p in (SPACE[name][1] if name in SPACE else [None]):
                oof = np.zeros(len(a))
                for i, j in inner:
                    oof[[pos[v] for v in j]] = SPACE[name][0](p).fit(X[i], y[i]).predict(X[j]) if p is not None else fixed(name, i, j)
                e = np.abs(oof - y[a]).mean()
                if best is None or e < best[0]: best = (e, p, oof)
            res['inner'], res['params'] = best[2], best[1]
        if name in SPACE:
            m = SPACE[name][0](res['params']).fit(X[a], y[a]); res['pred'] = m.predict(X[b])
            if key == 'test': res['size_mb'] = len(__import__('pickle').dumps(m)) / 1e6
        else: res['pred'] = fixed(name, a, b)
        joblib.dump(res, f, compress=3)
print('DONE')
