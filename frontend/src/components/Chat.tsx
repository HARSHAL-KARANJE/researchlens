import { useCallback, useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import {
  api, streamChat, type Confidence, type Conversation, type Doc, type FinalEvent, type Message, type Passage, type Source,
  type WorkflowStep,
} from '../api'
import type { PdfTarget } from './PdfViewer'
import Workflow, { Accuracy } from './Workflow'

const CITATION = /\[([^[\]]+?),\s*page\s*(\d+)\]/gi

interface Turn {
  id: string
  question: string
  draft: string
  final: FinalEvent | null
  stage: string | null
  evidence: Passage[]
  workflow: WorkflowStep[]
  standalone?: string
  error?: string
  cancelled?: boolean
  rating?: 1 | -1
}

function fromMessages(messages: Message[]): Turn[] {
  const turns: Turn[] = []
  for (const m of messages) {
    if (m.role === 'user') {
      turns.push({ id: m.id, question: m.content, draft: '', final: null, stage: null, evidence: [], workflow: [] })
    } else if (turns.length) {
      const t = turns[turns.length - 1]
      // The trace is saved with the answer (stats.workflow), so it can be shown again later
      const saved = m.stats?.workflow
      t.workflow = Array.isArray(saved) ? (saved as WorkflowStep[]) : []
      if (m.status === 'complete') {
        t.final = {
          message_id: m.id, answer: m.content, sources: m.sources ?? [], retrieved: m.retrieved ?? [],
          cited: Boolean(m.cited), refused: !m.grounded, cached: false, verification: null, stats: m.stats ?? {},
          standalone_question: m.standalone_question ?? undefined,
          workflow: t.workflow, confidence: (m.stats?.confidence as Confidence | undefined) ?? null,
        }
      } else {
        t.draft = m.content
        t.cancelled = m.status === 'cancelled'
        t.error = m.status === 'failed' ? 'The answer could not be generated.' : undefined
      }
    }
  }
  return turns
}

export default function Chat({ docs, onOpenPdf }: { docs: Doc[]; onOpenPdf: (t: PdfTarget) => void }) {
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [conversationId, setConversationId] = useState<string | null>(null)
  const [turns, setTurns] = useState<Turn[]>([])
  const [question, setQuestion] = useState('')
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [allDocs, setAllDocs] = useState(true)
  const [streaming, setStreaming] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const abort = useRef<AbortController | null>(null)
  const bottom = useRef<HTMLDivElement>(null)

  const loadConversations = useCallback(() => api.conversations().then(setConversations).catch(() => undefined), [])
  useEffect(() => {
    void loadConversations()
  }, [loadConversations])
  useEffect(() => bottom.current?.scrollIntoView({ block: 'end' }), [turns])

  async function open(id: string | null) {
    abort.current?.abort()
    setConversationId(id)
    setError(null)
    setTurns(id ? fromMessages((await api.conversation(id)).messages) : [])
  }

  const update = (id: string, change: (t: Turn) => Partial<Turn>) =>
    setTurns((all) => all.map((t) => (t.id === id ? { ...t, ...change(t) } : t)))

  async function ask(event: FormEvent) {
    event.preventDefault()
    const text = question.trim()
    if (!text || streaming) return
    const id = crypto.randomUUID()
    setTurns((all) => [...all, { id, question: text, draft: '', final: null, stage: 'starting', evidence: [], workflow: [] }])
    setQuestion('')
    setError(null)
    setStreaming(true)
    const controller = new AbortController()
    abort.current = controller
    try {
      await streamChat(
        { question: text, conversation_id: conversationId, document_ids: allDocs ? null : [...selected] },
        {
          meta: (d) => {
            setConversationId(d.conversation_id)
          },
          progress: (d) => update(id, () => ({ stage: d.stage })),
          evidence: (d) => update(id, () => ({ evidence: d.passages, standalone: d.standalone_question })),
          token: (d) => update(id, (t) => ({ draft: t.draft + d.text })),
          workflow: (d) => update(id, () => ({ workflow: d.steps })),
          final: (d) => update(id, () => ({ final: d, stage: null, workflow: d.workflow ?? [] })),
          error: (d) => update(id, () => ({ error: d.message, stage: null })),
        },
        controller.signal,
      )
    } catch (e) {
      if (controller.signal.aborted) update(id, () => ({ cancelled: true, stage: null }))
      else update(id, () => ({ error: e instanceof Error ? e.message : 'Request failed', stage: null }))
    } finally {
      setStreaming(false)
      abort.current = null
      void loadConversations()
    }
  }

  const docByName = new Map(docs.map((d) => [d.filename, d]))
  const openCitation = (source: string, page: number, sources: Source[]) => {
    const match = sources.find((s) => s.source === source && s.page === page)
    const id = match?.document_id ?? docByName.get(source)?.id
    if (id) onOpenPdf({ documentId: id, filename: source, page, quote: match?.quote })
  }

  return (
    <section className="chat">
      <aside className="sidebar">
        <button className="primary block" onClick={() => open(null)}>New conversation</button>
        <h3>History</h3>
        {conversations.length === 0 && <p className="muted small">No conversations yet.</p>}
        <ul className="conversations">
          {conversations.map((c) => (
            <li key={c.id} className={c.id === conversationId ? 'active' : ''}>
              <button className="link" onClick={() => open(c.id)} title={c.title}>{c.title}</button>
              <button
                className="ghost tiny"
                aria-label="Delete conversation"
                onClick={async () => {
                  await api.deleteConversation(c.id)
                  if (c.id === conversationId) await open(null)
                  void loadConversations()
                }}
              >
                ✕
              </button>
            </li>
          ))}
        </ul>
        <h3>Sources</h3>
        <label className="check">
          <input type="checkbox" checked={allDocs} onChange={(e) => setAllDocs(e.target.checked)} /> All ready documents ({docs.length})
        </label>
        {!allDocs && (
          <div className="sources">
            {docs.map((d) => (
              <label key={d.id} className="check">
                <input
                  type="checkbox"
                  checked={selected.has(d.id)}
                  onChange={(e) => {
                    const next = new Set(selected)
                    if (e.target.checked) next.add(d.id)
                    else next.delete(d.id)
                    setSelected(next)
                  }}
                />
                {d.filename}
              </label>
            ))}
          </div>
        )}
      </aside>

      <div className="thread">
        {turns.length === 0 && (
          <div className="empty">
            <h2>Ask about your papers</h2>
            <p className="muted">
              {docs.length ? 'Answers cite pages; click a citation to open the PDF there.' : 'Upload a PDF in the Library first.'}
            </p>
          </div>
        )}
        {turns.map((t) => (
          <article key={t.id} className="turn">
            <div className="bubble user">{t.question}</div>
            <div className="bubble assistant">
              {t.standalone && t.standalone !== t.question && <p className="muted small">Searched as: {t.standalone}</p>}
              {t.stage && <p className="stage"><span className="spinner" /> {stageLabel(t.stage)}</p>}
              {t.final ? (
                <Answer final={t.final} onCite={openCitation} />
              ) : t.draft ? (
                <div className="draft" aria-live="polite">
                  <span className="badge neutral">Draft, citations not yet verified</span>
                  <p>{t.draft}</p>
                </div>
              ) : null}
              {(t.stage || t.workflow.length > 0) && (
                <Workflow
                  steps={t.workflow}
                  live={Boolean(t.stage)}
                  liveTitle="Processing"
                  doneTitle={t.final ? (t.final.refused ? 'Refused: how it was decided' : 'Answer generated: how') : 'Stopped'}
                  totalMs={typeof t.final?.stats?.total_ms === 'number' ? t.final.stats.total_ms : null}
                >
                  {t.final && <Accuracy confidence={t.final.confidence} benchmark={t.final.benchmark} />}
                </Workflow>
              )}
              {t.cancelled && <p className="notice small">Stopped. This partial answer was not verified.</p>}
              {t.error && <p className="error small">{t.error}</p>}
              {!t.final && t.evidence.length > 0 && (
                <details className="evidence">
                  <summary>Evidence found ({t.evidence.length})</summary>
                  <ul>{t.evidence.map((p, i) => <li key={i}>{p.source}, page {p.page}{p.section ? ` · ${p.section}` : ''}</li>)}</ul>
                </details>
              )}
              {t.final && !t.final.refused && (
                <div className="feedback">
                  {([1, -1] as const).map((r) => (
                    <button
                      key={r}
                      className={t.rating === r ? 'ghost tiny selected' : 'ghost tiny'}
                      aria-label={r === 1 ? 'Helpful' : 'Not helpful'}
                      onClick={async () => {
                        await api.feedback(t.final!.message_id, r)
                        update(t.id, () => ({ rating: r }))
                      }}
                    >
                      {r === 1 ? '👍' : '👎'}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </article>
        ))}
        <div ref={bottom} />
      </div>

      <form className="composer" onSubmit={ask}>
        {error && <p className="error">{error}</p>}
        <textarea
          rows={2}
          placeholder={docs.length ? 'Ask a question about your documents…' : 'Upload a document first'}
          value={question}
          maxLength={1000}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              e.currentTarget.form?.requestSubmit()
            }
          }}
        />
        {streaming ? (
          <button type="button" className="secondary" onClick={() => abort.current?.abort()}>Stop</button>
        ) : (
          <button className="primary" disabled={!question.trim() || (!allDocs && selected.size === 0)}>Ask</button>
        )}
      </form>
    </section>
  )
}

function stageLabel(stage: string) {
  return { starting: 'Starting…', retrieving: 'Searching your documents…', generating: 'Writing the answer…', verifying: 'Checking citations…' }[stage] ?? stage
}

function Answer({ final, onCite }: { final: FinalEvent; onCite: (source: string, page: number, sources: Source[]) => void }) {
  const all = [...final.sources, ...final.retrieved]
  const parts: ReactNode[] = []
  let last = 0
  for (const match of final.answer.matchAll(CITATION)) {
    parts.push(final.answer.slice(last, match.index))
    const [, source, page] = match
    parts.push(
      <button key={match.index} className="cite" onClick={() => onCite(source, Number(page), all)} title={`Open ${source} at page ${page}`}>
        {source} p.{page}
      </button>,
    )
    last = (match.index ?? 0) + match[0].length
  }
  parts.push(final.answer.slice(last))

  return (
    <div className="answer">
      <div className="verification">
        {final.refused ? (
          <span className="badge neutral">No supporting passage found</span>
        ) : final.cited ? (
          <span className="badge ready" title={final.verification?.note}>Citations verified</span>
        ) : (
          <span className="badge processing" title="The model cited no retrieved page; the pages it was given are listed">
            No valid citation: showing the pages it was given
          </span>
        )}
        {final.verification && final.verification.removed_citations > 0 && (
          <span className="badge failed">{final.verification.removed_citations} invented citation(s) removed</span>
        )}
        {final.cached && <span className="badge neutral">cached</span>}
      </div>
      <p>{parts}</p>
      {final.sources.length > 0 && (
        <div className="source-list">
          <h4>{final.cited ? 'Sources' : 'Pages it was given'}</h4>
          {final.sources.map((s, i) => (
            <button key={i} className="source" onClick={() => onCite(s.source, s.page, all)}>
              <span className="where">{s.source}, page {s.page}{s.section ? ` · ${s.section}` : ''}{s.labels?.length ? ` · ${s.labels.join(', ')}` : ''}</span>
              <span className="quote">“{s.quote}”</span>
            </button>
          ))}
        </div>
      )}
      {final.retrieved.length > 0 && (
        <details className="evidence">
          <summary>Also retrieved, not cited ({final.retrieved.length})</summary>
          {final.retrieved.map((s, i) => (
            <button key={i} className="source" onClick={() => onCite(s.source, s.page, all)}>
              <span className="where">{s.source}, page {s.page}</span>
              <span className="quote">“{s.quote}”</span>
            </button>
          ))}
        </details>
      )}
    </div>
  )
}
