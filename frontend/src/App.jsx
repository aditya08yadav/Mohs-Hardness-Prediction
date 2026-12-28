import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { BarChart, Bar, ScatterChart, Scatter, ReferenceLine, Legend, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts'
import { AlertTriangle, ChevronDown, Gem, Info, LoaderCircle, RotateCcw, Sparkles, Trash2 } from 'lucide-react'
import './index.css'

const URL_ = import.meta.env.VITE_API_URL || 'http://localhost:8000'
let cid = 'anon'
try { cid = localStorage.cid ||= crypto.randomUUID() } catch {}
async function api(path, opts = {}) {
  const r = await fetch(URL_ + path, { ...opts, headers: { 'Content-Type': 'application/json', 'x-client-id': cid } })
  const j = await r.json()
  if (!r.ok) throw Error(Array.isArray(j.detail) ? j.detail.map(e => `${e.loc.at(-1)}: ${e.msg}`).join('. ') : j.detail)
  return j
}
function useApi(path) {
  const [s, set] = useState({})
  const load = () => api(path).then(data => set({ data })).catch(e => set({ error: e.message }))
  useEffect(() => { load() }, [path])
  return { ...s, load }
}
const State = ({ error }) => <p role="status" className="dim">{error ? `Could not reach the API: ${error}` : 'Loading…'}</p>

const HELP = {
  allelectrons_Total: 'Total electrons', density_Total: 'Total density',
  allelectrons_Average: 'Avg. electrons', val_e_Average: 'Avg. valence electrons',
  atomicweight_Average: 'Avg. atomic weight', ionenergy_Average: 'Avg. ionization energy',
  el_neg_chi_Average: 'Avg. electronegativity', R_vdw_element_Average: 'Avg. van der Waals radius',
  R_cov_element_Average: 'Avg. covalent radius', zaratio_Average: 'Avg. Z/A ratio',
  density_Average: 'Avg. elemental density' }
const TOTAL_KEYS = new Set(['allelectrons_Total', 'density_Total'])
const fmtNum = n => Number(n).toLocaleString(undefined, { maximumFractionDigits: 3 })
const fmtExact = n => Number(n).toLocaleString(undefined, { maximumFractionDigits: 6 })
const MINERALS = [['Talc','#a9c6b8'],['Gypsum','#d9d3c3'],['Calcite','#e8c47a'],['Fluorite','#8b6fc0'],['Apatite','#3f9c96'],['Orthoclase','#dc9786'],['Quartz','#b9c4d6'],['Topaz','#d99a2b'],['Corundum','#b8344f'],['Diamond','#8fd3ee']]

function Scale({ value, label = 'Predicted' }) {
  const pos = value == null ? null : Math.min(100, Math.max(0, (value - .5) * 10))
  return <figure className="my-6" aria-label={value ? `${label} ${value.toFixed(2)} on the Mohs scale` : 'Mohs scale from 1 to 10'}>
    <div className="relative h-6">{pos != null && <b className="absolute -translate-x-1/2 transition-all" style={{ left: pos + '%' }}>▼</b>}</div>
    <ol className="grid grid-cols-10">{MINERALS.map(([n, c], i) => <li key={n} className="text-center">
      <div style={{ background: c, height: 28 + i * 7 }} className="mt-auto" /><b>{i + 1}</b>
      <div className="dim max-sm:hidden" style={{ fontSize: 12 }}>{n}</div></li>)}</ol>
  </figure>
}

const Home = () => <>
  <div className="hero"><Gem size={56} aria-hidden className="text-[var(--violet)] mb-4" />
    <h1>MOHS AI</h1>
    <p className="my-4 max-w-xl text-lg">Estimate a material’s Mohs hardness, from talc to diamond, using 11 compositional properties.</p>
    <div className="flex gap-3 flex-wrap"><a className="btn" href="#predict">Start prediction</a><a className="ghost" href="#performance">See how accurate it is</a></div></div>
  <h2>The Mohs scale</h2><Explore />
  <h2>The model</h2><p className="max-w-2xl">Gradient boosting trained on 10,407 labelled rows. It is weakest for very hard materials, so treat it as a screening estimate.</p>
</>

function Explore() {
  const [i, set] = useState(6)
  return <div className="panel"><Scale value={i + 1} label="Selected" />
    <input type="range" min="0" max="9" value={i} onChange={e => set(+e.target.value)} aria-label="Choose a hardness level" />
    <p className="mt-2"><b>{i + 1}, {MINERALS[i][0]}</b>. Scratches softer minerals and is scratched by harder ones.</p></div>
}

function MohsBar({ value, nearestIdx, preview = false }) {
  const pos = value == null ? null : Math.min(100, Math.max(0, (value - .5) * 10))
  const labelPos = pos == null ? null : Math.min(92, Math.max(8, pos))
  return <figure className={preview ? 'w-full' : 'my-5'} aria-label={value != null ? `Predicted ${value.toFixed(2)} on the Mohs scale from 1 to 10` : 'Mohs hardness reference scale from 1 to 10'}>
    {pos != null && <div className="relative h-8 mb-1">
      <span className="absolute top-0 -translate-x-1/2 px-1.5 py-0.5 rounded text-[11px] font-semibold bg-[var(--hi)] text-[#06101f] tabular-nums whitespace-nowrap" style={{ left: labelPos + '%' }}>
        {value.toFixed(2)}
      </span>
      <span className="absolute bottom-0 -translate-x-1/2 text-[11px] leading-none text-[var(--hi)]" style={{ left: pos + '%' }} aria-hidden>▼</span>
    </div>}
    <ol className="grid grid-cols-10 gap-1 items-end" aria-hidden={preview ? undefined : true}>
      {MINERALS.map(([n, c], i) => {
        const active = nearestIdx === i
        return <li key={n} className="text-center min-w-0">
          <div
            title={`${i + 1} · ${n}`}
            style={{
              background: c,
              height: preview ? 10 : 18 + i * 2.5,
              opacity: preview ? 0.55 : active ? 1 : 0.62,
              boxShadow: active ? '0 0 0 2px var(--hi)' : 'none',
            }}
            className="w-full rounded-[4px] transition-opacity mt-auto"
          />
          <div className={`text-[11px] mt-1.5 tabular-nums ${active ? 'font-bold text-[var(--hi)]' : 'text-[var(--dim)]'}`}>{i + 1}</div>
        </li>
      })}
    </ol>
    <div className="flex justify-between items-center text-[11px] text-[var(--dim)] mt-1">
      <span>Talc (soft)</span>
      <span>Diamond (hard)</span>
    </div>
  </figure>
}

function FeatureField({ feature, value, onChange }) {
  return <label className="flex flex-col h-full min-w-0">
    <span className="text-[13px] font-medium text-[var(--ink)] leading-snug mb-1.5">{HELP[feature.name] || feature.name}</span>
    <div className="mt-auto">
      <input
        type="number"
        step="any"
        min="0"
        required
        className="predict-input"
        placeholder={`Median ${fmtNum(feature.median)}`}
        value={value}
        onChange={onChange}
      />
      <span className="block text-[11.5px] text-[var(--dim)] mt-1.5 tabular-nums leading-tight">
        Range: {fmtNum(feature.min)} – {fmtNum(feature.max)}
      </span>
    </div>
  </label>
}

function Predict() {
  const info = useApi('/api/model-info')
  const [v, setV] = useState({}), [res, setRes] = useState(), [err, setErr] = useState(), [busy, setBusy] = useState(false)
  if (!info.data) return <State error={info.error} />
  const F = info.data.features
  const totals = F.filter(f => TOTAL_KEYS.has(f.name))
  const averages = F.filter(f => !TOTAL_KEYS.has(f.name))
  const filledCount = F.filter(f => v[f.name] !== undefined && v[f.name] !== '').length
  const nearestIdx = res ? Math.min(9, Math.max(0, Math.round(res.hardness) - 1)) : -1
  const nearest = nearestIdx >= 0 ? MINERALS[nearestIdx] : null

  async function submit(e) {
    e.preventDefault(); setBusy(true); setErr(); setRes()
    try { setRes(await api('/api/predict', { method: 'POST', body: JSON.stringify(Object.fromEntries(F.map(f => [f.name, Number(v[f.name])]))) })) }
    catch (x) { setErr(x.message) }
    setBusy(false)
  }

  return <div className="min-w-0">
    <header className="mb-5">
      <h1 className="text-3xl sm:text-4xl font-bold tracking-tight">Predict hardness</h1>
      <p className="text-[var(--dim)] mt-1.5 text-sm sm:text-[15px]">Enter all 11 compositional properties to estimate a material’s position on the Mohs scale (1–10).</p>
    </header>

    <div className="predict-layout">
      <form onSubmit={submit} className="predict-card">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3.5 mb-4 border-b border-[var(--line)]">
          <div>
            <h2 className="!m-0 text-base font-semibold text-[var(--ink)]">Material features</h2>
            <p className="text-xs text-[var(--dim)] mt-0.5">All inputs must be non-negative numeric values.</p>
          </div>
          <span className={`text-xs font-medium tabular-nums px-2.5 py-1 rounded-md border ${filledCount === F.length ? 'border-[var(--hi)] text-[var(--hi)] bg-[rgba(47,214,208,0.08)]' : 'border-[var(--line)] text-[var(--dim)] bg-[var(--surface)]'}`}>
            {filledCount} / {F.length} filled
          </span>
        </div>

        {totals.length > 0 && <fieldset className="min-w-0">
          <legend className="text-[11px] font-semibold uppercase tracking-wider text-[var(--dim)] mb-3">Composition totals</legend>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-4">
            {totals.map(f => <FeatureField
              key={f.name}
              feature={f}
              value={v[f.name] ?? ''}
              onChange={e => setV(prev => ({ ...prev, [f.name]: e.target.value }))}
            />)}
          </div>
        </fieldset>}

        {totals.length > 0 && averages.length > 0 && <div className="border-t border-[var(--line)] my-5" />}

        {averages.length > 0 && <fieldset className="min-w-0">
          <legend className="text-[11px] font-semibold uppercase tracking-wider text-[var(--dim)] mb-3">Per-atom averages</legend>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-x-4 gap-y-4">
            {averages.map(f => <FeatureField
              key={f.name}
              feature={f}
              value={v[f.name] ?? ''}
              onChange={e => setV(prev => ({ ...prev, [f.name]: e.target.value }))}
            />)}
          </div>
        </fieldset>}

        <div className="mt-6 pt-4 border-t border-[var(--line)]">
          <button type="submit" className="btn predict-submit" disabled={busy}>
            {busy && <LoaderCircle size={18} className="animate-spin" />}
            {busy ? 'Predicting hardness…' : 'Predict hardness'}
          </button>
          <div className="flex flex-wrap gap-2.5 mt-3">
            <button
              type="button"
              className="ghost predict-action"
              onClick={() => setV(Object.fromEntries(F.map(f => [f.name, f.median])))}
            >
              <Sparkles size={14} aria-hidden />Fill with median values
            </button>
            <button
              type="button"
              className="ghost predict-action"
              onClick={() => { setV({}); setRes(); setErr() }}
            >
              <RotateCcw size={14} aria-hidden />Reset
            </button>
          </div>
        </div>
      </form>

      <section className="predict-card lg:sticky lg:top-6 flex flex-col" aria-live="polite">
        <div className="flex items-center justify-between gap-2 pb-3.5 mb-4 border-b border-[var(--line)]">
          <h2 className="!m-0 text-base font-semibold text-[var(--ink)]">Prediction result</h2>
          {res && <span className="text-[11px] font-medium px-2 py-0.5 rounded-md border border-[var(--line)] text-[var(--dim)] bg-[var(--surface)]">Estimate</span>}
        </div>

        {err && <div role="alert" className="alert-err flex gap-2.5 items-start text-sm leading-relaxed">
          <AlertTriangle size={17} className="shrink-0 mt-0.5" aria-hidden />
          <div>{err}</div>
        </div>}

        {busy && !res && !err && <div className="py-12 flex flex-col items-center text-center">
          <LoaderCircle size={28} className="animate-spin text-[var(--hi)] mb-3" aria-hidden />
          <p className="font-semibold text-[var(--ink)]">Running prediction…</p>
          <p className="text-xs text-[var(--dim)] mt-1">Evaluating all 11 compositional features.</p>
        </div>}

        {!res && !err && !busy && <div className="flex flex-col">
          <div className="py-6 sm:py-8 flex flex-col items-center text-center">
            <div className="w-12 h-12 rounded-xl border border-[var(--line-strong)] bg-[var(--surface)] flex items-center justify-center text-[var(--hi)] mb-4">
              <Gem size={22} aria-hidden />
            </div>
            <h3 className="text-base font-semibold text-[var(--ink)]">Your prediction will appear here</h3>
            <p className="text-sm text-[var(--dim)] mt-2 max-w-[30ch] leading-relaxed">
              Enter all 11 features in the form and select Predict hardness, or load median values to run a quick example.
            </p>
          </div>
          <div className="pt-5 border-t border-[var(--line)]">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-[var(--dim)] mb-3">Mohs reference scale (1–10)</p>
            <MohsBar preview />
          </div>
          <div className="grid grid-cols-2 gap-3 mt-5 pt-4 border-t border-[var(--line)] text-xs">
            <div className="bg-[var(--surface)] border border-[var(--line)] rounded-lg px-3 py-2.5">
              <div className="text-[var(--dim)]">Training data</div>
              <div className="font-semibold text-[var(--ink)] mt-0.5 tabular-nums">{info.data.train_rows.toLocaleString()} rows</div>
            </div>
            <div className="bg-[var(--surface)] border border-[var(--line)] rounded-lg px-3 py-2.5">
              <div className="text-[var(--dim)]">Typical error</div>
              <div className="font-semibold text-[var(--ink)] mt-0.5 tabular-nums">~0.5 points</div>
            </div>
          </div>
        </div>}

        {res && <div className="flex flex-col">
          <div>
            <p className="text-xs font-medium uppercase tracking-wider text-[var(--dim)]">Predicted Mohs hardness</p>
            <div className="flex items-baseline gap-2 mt-1.5">
              <p className="text-6xl font-bold tracking-tight text-[var(--hi)] leading-none tabular-nums">{res.hardness.toFixed(2)}</p>
              <span className="text-lg font-medium text-[var(--dim)] tabular-nums">/ 10</span>
            </div>
          </div>

          <MohsBar value={res.hardness} nearestIdx={nearestIdx} />

          <div className="bg-[var(--surface)] border border-[var(--line)] rounded-lg px-4 py-3 flex items-center justify-between gap-3">
            <div className="flex items-center gap-3 min-w-0">
              <span className="w-3.5 h-3.5 rounded-full shrink-0 border border-white/15" style={{ background: nearest[1] }} aria-hidden />
              <div className="min-w-0">
                <div className="text-[11px] text-[var(--dim)] uppercase tracking-wide font-medium">Nearest reference mineral</div>
                <div className="text-sm font-semibold text-[var(--ink)] truncate">{nearest[0]}</div>
              </div>
            </div>
            <span className="text-xs font-semibold tabular-nums px-2 py-1 rounded-md border border-[var(--line-strong)] text-[var(--ink)] shrink-0">
              Mohs {nearestIdx + 1}
            </span>
          </div>

          {res.out_of_range.length > 0 && <div role="alert" className="alert-warn mt-3.5 flex gap-2.5 items-start text-xs leading-relaxed">
            <AlertTriangle size={15} className="shrink-0 mt-0.5" aria-hidden />
            <div>
              <span className="font-semibold">Outside training range:</span> less reliable for {res.out_of_range.map(k => HELP[k] || k).join(', ')}.
            </div>
          </div>}

          <div className="mt-3.5 bg-[var(--surface)] border border-[var(--line)] rounded-lg px-3.5 py-3 flex gap-2.5 items-start text-xs text-[var(--dim)] leading-relaxed">
            <Info size={15} className="shrink-0 mt-0.5 text-[var(--dim)]" aria-hidden />
            <p>This is a model estimate, not a laboratory measurement. Median holdout error is about 0.5 points, and errors are much larger for very hard materials.</p>
          </div>

          <details className="predict-details mt-4 pt-2 border-t border-[var(--line)]">
            <summary>
              <span>Submitted inputs ({Object.keys(res.inputs).length})</span>
              <ChevronDown size={16} className="predict-chevron" aria-hidden />
            </summary>
            <dl className="divide-y divide-[var(--line)] pb-1">
              {Object.entries(res.inputs).map(([k, x]) => <div key={k} className="flex items-center justify-between gap-3 py-2 text-xs">
                <dt className="text-[var(--dim)] truncate" title={k}>{HELP[k] || k}</dt>
                <dd className="text-[var(--ink)] font-medium tabular-nums shrink-0">{fmtExact(x)}</dd>
              </div>)}
            </dl>
          </details>
        </div>}
      </section>
    </div>
  </div>
}

const Chart = ({ data, x, y }) => <div className="panel h-72"><ResponsiveContainer>
  <BarChart data={data} layout="vertical"><XAxis type="number" stroke="var(--dim)" /><YAxis type="category" dataKey={x} width={150} stroke="var(--dim)" tick={{ fontSize: 11 }} />
    <Tooltip contentStyle={{ background: 'var(--card)' }} formatter={n => n.toFixed(4)} /><Bar dataKey={y} fill="var(--hi)" /></BarChart></ResponsiveContainer></div>

function Performance() {
  const { data: m, error } = useApi('/api/metrics')
  if (!m) return <State error={error} />
  return <>
    <h1>Model performance</h1>
    <h2>Holdout results</h2>
    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">{['MAE', 'MedAE', 'RMSE', 'R2'].map(k => <div className="panel" key={k}><div className="dim">{k === 'R2' ? 'R²' : k}</div><div className="text-3xl font-bold">{m.holdout[k].toFixed(3)}</div><div className="dim">original {m.original_holdout[k].toFixed(3)}</div></div>)}</div>
    <p className="dim mt-2">{m.note}</p>
    <h2>Holdout MAE by hardness range (lower is better)</h2>
    <div className="panel h-72"><ResponsiveContainer><BarChart data={Object.keys(m.holdout.bands).map(k => ({ band: k, Original: m.original_holdout.bands[k], Current: m.holdout.bands[k] }))}>
      <XAxis dataKey="band" stroke="var(--dim)" /><YAxis stroke="var(--dim)" /><Tooltip contentStyle={{ background: 'var(--card)' }} formatter={n => n.toFixed(3)} /><Legend /><Bar dataKey="Original" fill="var(--violet)" /><Bar dataKey="Current" fill="var(--hi)" /></BarChart></ResponsiveContainer></div>
    <h2>Actual vs predicted (600 holdout rows)</h2>
    <div className="panel h-80"><ResponsiveContainer><ScatterChart><XAxis type="number" dataKey="a" name="Actual" domain={[1, 10]} stroke="var(--dim)" /><YAxis type="number" dataKey="p" name="Predicted" domain={[1, 10]} stroke="var(--dim)" />
      <ReferenceLine segment={[{ x: 1, y: 1 }, { x: 10, y: 10 }]} stroke="var(--violet)" /><Tooltip /><Scatter data={m.points} fill="var(--hi)" fillOpacity={.45} /></ScatterChart></ResponsiveContainer></div>
    <h2>Labelled rows per hardness range</h2><Chart data={m.distribution} x="band" y="rows" />
    <h2>Experiment 3 cross-validation MAE (5 folds, 2 complete repeats)</h2><Chart data={m.cv} x="Model" y="MAE" />
    <h2>Error increase when a feature is shuffled</h2><Chart data={m.importance} x="Feature" y="MAE increase" />
  </>
}

function History() {
  const h = useApi('/api/history')
  if (!h.data) return <State error={h.error} />
  return <>
    <h1>History</h1>
    {h.data.length === 0 ? <p className="my-4">No predictions yet. <a className="underline" href="#predict">Make your first one</a>.</p> : <>
      <button className="btn my-4" onClick={() => api('/api/history', { method: 'DELETE' }).then(h.load)}><Trash2 size={16} />Clear history</button>
      {h.data.map(r => <details key={r.id} className="panel mb-2"><summary><b>{r.hardness.toFixed(2)}</b> <span className="dim">{new Date(r.at.replace(' ', 'T') + 'Z').toLocaleString()}, density {r.inputs.density_Average}, electrons {r.inputs.allelectrons_Average}</span></summary>
        {Object.entries(r.inputs).map(([k, x]) => <div key={k} className="dim">{k}: {x}</div>)}</details>)}</>}
  </>
}

const About = () => <div className="max-w-2xl">
  <h1>About the project</h1>
  <h2>Why it matters</h2><p>Hardness affects wear resistance and material choice. A model can help screen candidates before testing them.</p>
  <h2>Data and workflow</h2><p>10,407 synthetic labelled rows with 11 numeric features and no missing values. The original notebook held out 20% and compared four model families with 5-fold cross-validation on the rest. The production model is its gradient boosting with absolute-error loss. Later experiments did not replace it. See DATA_SOURCES.txt for provenance.</p>
  <h2>Limitations</h2><p>Only 89 labelled rows have hardness 9 or above, and many soft materials look like harder ones in these 11 features. The data is a synthetic benchmark, and the model has not been validated on real minerals.</p>
  <h2>Built with</h2><p>scikit-learn, FastAPI, SQLite, React, Vite, Tailwind CSS and Recharts.</p>
</div>

const PAGES = { home: Home, predict: Predict, performance: Performance, history: History, about: About }
function App() {
  const read = () => location.hash.slice(1) || 'home'
  const [p, setP] = useState(read)
  useEffect(() => { const f = () => setP(read()); addEventListener('hashchange', f); return () => removeEventListener('hashchange', f) }, [])
  const Page = PAGES[p] || Home
  return <div className="max-w-[1320px] mx-auto px-4 sm:px-6 lg:px-8 pb-16">
    <nav className="flex flex-wrap gap-5 py-5 mb-6 border-b" style={{ borderColor: 'var(--line)' }}>{Object.keys(PAGES).map(k => <a key={k} href={'#' + k} aria-current={k === p ? 'page' : undefined} className="capitalize aria-[current]:font-bold aria-[current]:underline underline-offset-8">{k}</a>)}</nav>
    <main className={p === 'predict' ? '' : 'max-w-4xl'}><Page /></main>
  </div>
}
createRoot(document.getElementById('root')).render(<App />)
