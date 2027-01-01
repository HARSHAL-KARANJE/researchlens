// The workflow trace panel: a collapsible box (down arrow) that shows what a document or a
// question went through, step by step: what each step does, the technology it uses, how
// long it took and what it found. Used under every answer (Chat) and for every document
// (Library). It only shows what the server reported; it computes nothing itself.

import { useState, type ReactNode } from 'react'
import type { Benchmark, Confidence, WorkflowItem, WorkflowStep } from '../api'

const STATUS_TEXT: Record<string, string> = {
  done: 'done', running: 'running', skipped: 'skipped', failed: 'failed', hit: 'hit', miss: 'miss',
}

function ms(value: number | null | undefined): string {
  if (value === null || value === undefined) return ''
  return value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`
}

function label(key: string): string {
  const text = key.replace(/_/g, ' ')
  return text.charAt(0).toUpperCase() + text.slice(1)
}

function value(v: unknown): string | null {
  if (v === null || v === undefined || v === '') return null
  if (typeof v === 'boolean') return v ? 'yes' : 'no'
  if (Array.isArray(v)) return v.length ? v.map((x) => String(x)).join(', ') : null
  if (typeof v === 'object') return JSON.stringify(v)
  return String(v)
}

function Items({ items }: { items: WorkflowItem[] }) {
  return (
    <table className="wf-items">
      <thead>
        <tr>
          <th>#</th>
          <th>Passage</th>
          <th>Score</th>
          {items.some((i) => i.passed !== undefined) && <th>Threshold</th>}
        </tr>
      </thead>
      <tbody>
        {items.map((item, i) => (
          <tr key={i} className={item.passed === false ? 'below' : ''}>
            <td>{i + 1}</td>
            <td>
              {item.source}, p. {item.page}
              {item.section ? <span className="muted"> · {item.section}</span> : null}
            </td>
            <td className="mono">{item.score === undefined || item.score === null ? '–' : item.score.toFixed(4)}</td>
            {item.passed !== undefined && <td>{item.passed ? '✓ kept' : '✕ below'}</td>}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Step({ step, index }: { step: WorkflowStep; index: number }) {
  const details = Object.entries(step.details ?? {})
    .map(([k, v]) => [k, value(v)] as const)
    .filter(([, v]) => v !== null)
  return (
    <li className={`wf-step ${step.status}`}>
      <span className="wf-dot" aria-hidden="true">{step.status === 'running' ? <span className="spinner" /> : index + 1}</span>
      <div className="wf-body">
        <div className="wf-head">
          <strong>{step.title}</strong>
          <span className="wf-tech">{step.tech}</span>
          <span className={`wf-status ${step.status}`}>{STATUS_TEXT[step.status] ?? step.status}</span>
          {step.ms !== null && step.ms !== undefined && step.status !== 'running' && <span className="muted small">{ms(step.ms)}</span>}
        </div>
        <p className="wf-what">{step.what}</p>
        {details.length > 0 && (
          <dl className="wf-details">
            {details.map(([k, v]) => (
              <div key={k}>
                <dt>{label(k)}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
        )}
        {step.items && step.items.length > 0 && <Items items={step.items} />}
      </div>
    </li>
  )
}

export default function Workflow({
  steps,
  live,
  doneTitle,
  liveTitle,
  totalMs,
  children,
}: {
  steps: WorkflowStep[]
  live: boolean
  doneTitle: string
  liveTitle: string
  totalMs?: number | null
  children?: ReactNode
}) {
  const [open, setOpen] = useState(false)
  const current = [...steps].reverse().find((s) => s.status === 'running') ?? steps[steps.length - 1]
  const failed = steps.some((s) => s.status === 'failed')
  const summary = live
    ? `${liveTitle}${current ? `: ${current.title}` : '…'}`
    : `${doneTitle} · ${steps.length} steps${totalMs ? ` · ${ms(totalMs)}` : ''}`

  return (
    <div className={`workflow${failed ? ' failed' : ''}${live ? ' live' : ''}`}>
      <button type="button" className="wf-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span className={open ? 'wf-arrow open' : 'wf-arrow'} aria-hidden="true">▾</span>
        {live && <span className="spinner" aria-hidden="true" />}
        <span>{summary}</span>
        <span className="muted small wf-hint">{open ? 'hide the workflow' : 'show the workflow'}</span>
      </button>
      {open && (
        <div className="wf-panel">
          {steps.length === 0 ? (
            <p className="muted small">Waiting for the first step…</p>
          ) : (
            <ol className="wf-steps">
              {steps.map((s, i) => (
                <Step key={`${s.id}-${i}`} step={s} index={i} />
              ))}
            </ol>
          )}
          {children}
        </div>
      )}
    </div>
  )
}

const LEVEL_TEXT: Record<string, string> = {
  high: 'High confidence', medium: 'Medium confidence', low: 'Low confidence', unknown: 'No passage passed',
}

/** The per-answer signal (measured on this answer) and the offline benchmark (not this answer). */
export function Accuracy({ confidence, benchmark }: { confidence?: Confidence | null; benchmark?: Benchmark | null }) {
  if (!confidence && !benchmark) return null
  return (
    <div className="wf-accuracy">
      {confidence && (
        <section>
          <h4>
            This answer: <span className={`wf-level ${confidence.level}`}>{LEVEL_TEXT[confidence.level] ?? confidence.level}</span>
          </h4>
          <dl className="wf-details">
            <div><dt>Best reranker score</dt><dd>{confidence.top_rerank?.toFixed(3) ?? '–'}</dd></div>
            <div><dt>Mean reranker score</dt><dd>{confidence.mean_rerank?.toFixed(3) ?? '–'}</dd></div>
            <div><dt>Refusal threshold</dt><dd>{confidence.threshold}</dd></div>
            <div><dt>Passages above it</dt><dd>{confidence.passages_above_threshold} of {confidence.passages}</dd></div>
            <div><dt>Cites retrieved pages</dt><dd>{confidence.cited ? 'yes' : 'no'}</dd></div>
            <div><dt>Invented citations removed</dt><dd>{confidence.citations_removed}</dd></div>
          </dl>
          <p className="muted small">{confidence.rule}</p>
        </section>
      )}
      {benchmark && (
        <section>
          <h4>{benchmark.label}</h4>
          <div className="wf-bench">
            <span><strong>{benchmark.retrieval.recall_at_3.toFixed(2)}</strong> Recall@3</span>
            <span><strong>{benchmark.retrieval.mrr.toFixed(3)}</strong> MRR</span>
            <span><strong>{Math.round(benchmark.answers.correct * 100)}%</strong> correct</span>
            <span><strong>{Math.round(benchmark.answers.correct_when_answered * 100)}%</strong> correct when answered</span>
            <span><strong>{Math.round(benchmark.answers.unanswerable_refused * 100)}%</strong> unanswerable refused</span>
          </div>
          <p className="muted small">{benchmark.note} {benchmark.retrieval.meaning} {benchmark.answers.meaning}</p>
          <p className="muted small">Sources: {benchmark.retrieval.source}; {benchmark.answers.source}.</p>
        </section>
      )}
    </div>
  )
}
