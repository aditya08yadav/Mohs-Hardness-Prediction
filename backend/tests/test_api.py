import os, tempfile
os.environ['HISTORY_DB'] = tempfile.mktemp()
import pandas as pd
from fastapi.testclient import TestClient
from backend import main
c = TestClient(main.app)
row = pd.read_csv('data/test.csv').iloc[0][main.NAMES].to_dict()

def test_health_and_model(): assert c.get('/api/health').json()['model_loaded']
def test_matches_notebook():
    ref = pd.read_csv('results/submission.csv').Hardness
    for i, r in pd.read_csv('data/test.csv').head(25).iterrows():
        assert abs(c.post('/api/predict', json=r[main.NAMES].to_dict()).json()['hardness'] - ref[i]) < 1e-8
def test_invalid():
    for bad in ({}, {**row, 'density_Total': -1}, {**row, 'density_Total': 'x'}, {**row, 'extra': 1}):
        assert c.post('/api/predict', json=bad).status_code == 422
def test_model_missing(monkeypatch):
    monkeypatch.setattr(main, 'MODEL', None)
    assert c.post('/api/predict', json=row).status_code == 503
def test_history():
    c.post('/api/predict', json=row); assert c.get('/api/history').json()
    c.delete('/api/history'); assert c.get('/api/history').json() == []

def test_original_model_still_matches_notebook():
    import joblib
    m = joblib.load('ml/model/model_original.joblib'); X = pd.read_csv('data/test.csv')[main.NAMES]
    assert abs(m.predict(X) - pd.read_csv('results/submission.csv').Hardness).max() < 1e-8
def test_split_has_no_overlap():
    from sklearn.model_selection import train_test_split
    a, b = train_test_split(pd.read_csv('data/train.csv'), test_size=.2, random_state=42)
    assert len(a[main.NAMES].merge(b[main.NAMES])) == 0

def test_feature_order():
    import joblib
    cols = [c for c in pd.read_csv('data/train.csv') if c not in ('id', 'Hardness')]
    assert main.NAMES == cols == list(joblib.load('ml/model/model.joblib').feature_names_in_)

def _sha(p):
    import hashlib; return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def test_production_is_original():
    assert _sha('ml/model/model.joblib') == _sha('ml/model/model_original.joblib')
def test_loaded_model_matches_all_saved_predictions():
    import numpy as np
    X = pd.read_csv('data/test.csv')[main.NAMES]
    assert np.abs(main.MODEL.predict(X) - pd.read_csv('results/submission.csv').Hardness).max() < 1e-8
def test_metrics_endpoint_is_production():
    from sklearn.base import clone
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score, median_absolute_error
    a, b = train_test_split(pd.read_csv('data/train.csv'), test_size=.2, random_state=42)
    p = clone(main.MODEL).fit(a[main.NAMES], a.Hardness).predict(b[main.NAMES])
    got = c.get('/api/metrics').json()
    for k, f in (('MAE', mean_absolute_error), ('MedAE', median_absolute_error), ('RMSE', root_mean_squared_error), ('R2', r2_score)):
        assert abs(got['holdout'][k] - f(b.Hardness, p)) < 1e-8
    assert got['holdout'] == got['original_holdout'] | {'rows': len(b)}
def test_promotion_needs_approval():
    import subprocess, sys
    before = _sha('ml/model/model.joblib')
    r = subprocess.run([sys.executable, 'ml/export.py', '--promote', 'weighted'], capture_output=True)
    assert r.returncode != 0 and _sha('ml/model/model.joblib') == before
