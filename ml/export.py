"""Safe model export. Run from the repo root.
  python ml/export.py                              verify production; writes nothing
  python ml/export.py --promote weighted --approve  switch production (explicit approval only)
  python ml/export.py --promote original --approve  switch back"""
import argparse, hashlib, json, shutil, joblib, numpy as np, pandas as pd
from sklearn.base import clone
a = argparse.ArgumentParser(); a.add_argument('--promote', choices=['original', 'weighted']); a.add_argument('--approve', action='store_true'); a = a.parse_args()
D = 'ml/model/'
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
if a.promote:
    if not a.approve: raise SystemExit('Refused: promotion needs --approve. Nothing changed.')
    meta = 'meta_production_original.json' if a.promote == 'original' else 'meta_weighted.json'
    shutil.copy(D + f'model_{a.promote}.joblib', D + 'model.joblib'); shutil.copy(D + meta, D + 'meta.json')
    json.dump({'name': a.promote, 'sha256': sha(D + 'model.joblib')}, open(D + 'production.json', 'w'))
    print('Production is now', a.promote, '- update the README and About page, then run the tests.')
else:
    p = json.load(open(D + 'production.json'))
    assert p['sha256'] == sha(D + 'model.joblib') == sha(D + f"model_{p['name']}.joblib"), 'production model hash mismatch'
    tr, te = pd.read_csv('data/train.csv'), pd.read_csv('data/test.csv'); F = [c for c in tr if c not in ('id', 'Hardness')]
    orig = joblib.load(D + 'model_original.joblib'); ref = pd.read_csv('results/submission.csv').Hardness
    for name, model in (('saved', orig), ('refit', clone(orig).fit(tr[F], tr.Hardness))):
        d = np.abs(model.predict(te[F]) - ref).max(); assert d < 1e-8, (name, d); print(name, 'original: max difference', d)
    print('production:', p['name'], p['sha256'])
