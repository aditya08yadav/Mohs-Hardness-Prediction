import json, logging, os, sqlite3
from contextlib import closing
from pathlib import Path
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

ML = Path(__file__).resolve().parent.parent / 'ml' / 'model'
DB = os.getenv('HISTORY_DB', str(Path(__file__).with_name('history.db')))
META = json.loads((ML / 'meta.json').read_text())
NAMES = [f['name'] for f in META['features']]
try:
    MODEL = joblib.load(ML / 'model.joblib')
except Exception:
    logging.exception('Model failed to load'); MODEL = None

Inputs = create_model('Inputs', __config__=ConfigDict(extra='forbid'),
    **{n: (float, Field(ge=0, allow_inf_nan=False)) for n in NAMES})

app = FastAPI(title='Mohs Hardness API')
app.add_middleware(CORSMiddleware, allow_methods=['GET','POST','DELETE'], allow_headers=['*'],
    allow_origins=os.getenv('CORS_ORIGINS', 'http://localhost:5173').split(','))

@app.exception_handler(Exception)
def oops(_: Request, e: Exception):
    logging.error('Unhandled error', exc_info=e)
    return JSONResponse({'detail': 'Something went wrong on the server.'}, 500)

def db(sql, args=()):
    with closing(sqlite3.connect(DB)) as c, c:
        c.execute('CREATE TABLE IF NOT EXISTS h(id INTEGER PRIMARY KEY, at TEXT DEFAULT CURRENT_TIMESTAMP, client TEXT, inputs TEXT, hardness REAL)')
        return c.execute(sql, args).fetchall()

def client(r: Request): return r.headers.get('x-client-id', 'anon')[:64]

@app.get('/api/health')
def health(): return {'status': 'ok' if MODEL else 'degraded', 'model_loaded': MODEL is not None}
@app.get('/api/model-info')
def info(): return {k: META[k] for k in ('model','params','train_rows','features')}
@app.get('/api/metrics')
def metrics(): return META['metrics']

@app.post('/api/predict')
def predict(x: Inputs, r: Request):
    if MODEL is None: raise HTTPException(503, 'The model is unavailable.')
    d = x.model_dump()
    y = float(MODEL.predict(pd.DataFrame([d])[NAMES])[0])
    out = [f['name'] for f in META['features'] if not f['min'] <= d[f['name']] <= f['max']]
    db('INSERT INTO h(client,inputs,hardness) VALUES(?,?,?)', (client(r), json.dumps(d), y))
    return {'hardness': y, 'inputs': d, 'out_of_range': out}

@app.get('/api/history')
def history(r: Request):
    rows = db('SELECT id,at,inputs,hardness FROM h WHERE client=? ORDER BY id DESC LIMIT 50', (client(r),))
    return [{'id': i, 'at': a, 'inputs': json.loads(j), 'hardness': h} for i, a, j, h in rows]
@app.delete('/api/history')
def clear(r: Request):
    db('DELETE FROM h WHERE client=?', (client(r),)); return {'cleared': True}
