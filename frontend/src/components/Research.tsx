import { useState, type FormEvent } from 'react'
import { api, type Doc, type ResearchResult } from '../api'

// Phase 5 research mode on the user's own documents: structured facts, comparisons,
// contradictions and gaps, each finding labelled supported / unsupported / unverified
export default function Research({ docs }: { docs: Doc[] }) {
  const [question, setQuestion] = useState('')
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [graph, setGraph] = useState(true)
  const [multihop, setMultihop] = useState(true)
  const [result, setResult] = useState<ResearchResult | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [info, setInfo] = useState<string | null>(null)

  const ids = selected.size ? [...selected] : null

  async function run<T>(label: string, task: () => Promise<T>): Promise<T | undefined> {
    setBusy(label)
    setError(null)
    try {
      return await task()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Request failed')
    } finally {
      setBusy(null)
    }
  }

  async function ask(event: FormEvent) {
    event.preventDefault()
    const r = await run('Analysing…', () => api.researchAsk(question, ids, graph, multihop))
    if (r) setResult(r)
  }

  return (
    <section className="page research">
      <div className="card">
        <h2>Research analysis</h2>
        <p className="muted">
          Extracts models, datasets, metrics and results from your papers, then compares them, flags contradictions and
          gaps. Every finding points to a page and says whether it was verified.
        </p>
        <div className="row">
          <button
            className="secondary"
            disabled={!!busy || !docs.length}
            onClick={async () => {
              const r = await run('Extracting facts…', api.researchBackfill)
              if (r) setInfo(`Extraction: ${JSON.stringify((r as { extracted?: number }).extracted ?? 0)} passages extracted, ${(r as { reused?: number }).reused ?? 0} reused.`)
            }}
          >
            1. Extract facts from my papers
          </button>
          {info && <span className="muted small">{info}</span>}
        </div>
        <form onSubmit={ask} className="stack">
          <textarea rows={2} placeholder="e.g. Compare the reported accuracy of the models" value={question} onChange={(e) => setQuestion(e.target.value)} maxLength={1000} />
          <div className="row wrap">
            <label className="check"><input type="checkbox" checked={graph} onChange={(e) => setGraph(e.target.checked)} /> Graph-assisted</label>
            <label className="check"><input type="checkbox" checked={multihop} onChange={(e) => setMultihop(e.target.checked)} /> Multi-hop</label>
            <details>
              <summary>Documents ({selected.size || 'all'})</summary>
              {docs.map((d) => (
                <label key={d.id} className="check">
                  <input type="checkbox" checked={selected.has(d.id)} onChange={(e) => {
                    const next = new Set(selected)
                    if (e.target.checked) next.add(d.id)
                    else next.delete(d.id)
                    setSelected(next)
                  }} /> {d.filename}
                </label>
              ))}
            </details>
          </div>
          <div className="row">
            <button className="primary" disabled={!question.trim() || !!busy}>2. Analyse</button>
            <button
              type="button"
              className="secondary"
              disabled={!question.trim() || !!busy}
              onClick={async () => {
                const url = await run('Writing the PDF report…', () => api.researchReport(question, ids))
                if (url) {
                  const a = document.createElement('a')
                  a.href = url
                  a.download = 'research_report.pdf'
                  a.click()
                  setTimeout(() => URL.revokeObjectURL(url), 10000)
                }
              }}
            >
              Download PDF report
            </button>
          </div>
        </form>
        {busy && <p className="stage"><span className="spinner" /> {busy}</p>}
        {error && <p className="error" role="alert">{error}</p>}
      </div>

      {result && (
        <div className="card">
          <div className="row wrap">
            <span className={`badge ${result.status === 'complete' ? 'ready' : 'processing'}`}>{result.status}</span>
            <span className="muted small">Scope: {result.scope.join(', ') || 'none'} · {result.seconds.toFixed(1)} s</span>
          </div>
          {result.uncertainty && <p className="notice">{result.uncertainty}</p>}
          {result.warnings.map((w, i) => <p key={i} className="notice small">{w}</p>)}
          <h3>Findings</h3>
          {result.findings.length === 0 && <p className="muted">No structured findings for this question.</p>}
          <ul className="findings">
            {result.findings.map((f, i) => (
              <li key={i}>
                <span className={`badge ${f.verification === 'supported' ? 'ready' : f.verification === 'unsupported' ? 'failed' : 'neutral'}`}>{f.verification}</span>
                <span className="kind">{f.kind}</span> {f.text} {f.refs.map((r) => <sup key={r}>[{r}]</sup>)}
              </li>
            ))}
          </ul>
          {result.references.length > 0 && (
            <>
              <h3>References</h3>
              <ol className="references">
                {result.references.map((r) => (
                  <li key={r.n} value={r.n}><strong>{r.source}, page {r.page}</strong>: “{r.quote}”</li>
                ))}
              </ol>
            </>
          )}
          {result.missing.length > 0 && <p className="muted small">Not available: {result.missing.join('; ')}</p>}
          <details>
            <summary>Search plan and hops</summary>
            <pre>{JSON.stringify({ plan: result.plan, hops: result.hops }, null, 2)}</pre>
          </details>
        </div>
      )}
    </section>
  )
}
