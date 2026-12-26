// Client for the ResearchLens API (/api/v1).
//
// Tokens: the access token lives only in memory (never localStorage, so an injected script
// cannot read a stored copy). The refresh token is an httpOnly cookie the browser sends to
// /api/v1/auth only. On a 401 the client refreshes once and retries the request.

export type Role = 'user' | 'admin'

export interface User {
  id: string
  email: string
  display_name: string | null
  role: Role
  is_active: boolean
  created_at: string
}

export type DocStatus = 'queued' | 'processing' | 'ready' | 'failed' | 'deleting'

export interface Doc {
  id: string
  filename: string
  sha256: string
  size_bytes: number
  page_count: number | null
  status: DocStatus
  chunk_count: number
  error: string | null
  created_at: string
  indexed_at: string | null
}

export interface Job {
  id: string
  document_id: string
  kind: string
  status: string
  stage: string | null
  progress: number
  attempts: number
  error: string | null
  trace?: WorkflowStep[] | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

/** One step of the workflow trace (src/services/workflow.py). */
export interface WorkflowItem {
  source: string
  page: number
  section: string | null
  score?: number | null
  passed?: boolean
}

export interface WorkflowStep {
  id: string
  title: string
  tech: string
  what: string
  status: 'done' | 'running' | 'skipped' | 'failed' | 'hit' | 'miss'
  ms: number | null
  details: Record<string, unknown>
  items?: WorkflowItem[]
}

export interface Confidence {
  level: 'high' | 'medium' | 'low' | 'unknown'
  top_rerank: number | null
  mean_rerank: number | null
  threshold: number
  passages_above_threshold: number
  passages: number
  cited: boolean
  citations_removed: number
  rule: string
}

export interface Benchmark {
  label: string
  note: string
  retrieval: { source: string; recall_at_1: number; recall_at_3: number; recall_at_5: number; mrr: number; meaning: string }
  answers: {
    source: string
    answered: number
    correct: number
    correct_when_answered: number
    unanswerable_refused: number
    refusal_accuracy: number
    invented_number: number
    meaning: string
  }
}

export interface Source {
  source: string
  page: number
  quote: string
  score: number
  section: string | null
  labels?: string[]
  document_id?: string | null
}

export interface Passage {
  source: string
  page: number
  section: string | null
  document_id: string | null
  score: number
  text?: string
}

export interface Verification {
  citations_checked: boolean
  removed_citations: number
  cited_pages: { source: string; page: number }[]
  note: string
}

export interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  standalone_question: string | null
  sources: Source[] | null
  retrieved: Source[] | null
  document_ids: string[] | null
  cited: boolean | null
  grounded: boolean
  status: 'complete' | 'streaming' | 'cancelled' | 'failed'
  stats: Record<string, unknown> | null
  created_at: string
}

export interface Conversation {
  id: string
  title: string
  project_id: string | null
  created_at: string
  updated_at: string
}

export interface FinalEvent {
  message_id: string
  answer: string
  sources: Source[]
  retrieved: Source[]
  cited: boolean
  refused: boolean
  cached: boolean
  standalone_question?: string
  verification: Verification | null
  stats: Record<string, unknown>
  workflow?: WorkflowStep[]
  confidence?: Confidence | null
  benchmark?: Benchmark | null
}

export class ApiError extends Error {
  status: number
  code?: string
  constructor(status: number, message: string, code?: string) {
    super(message)
    this.status = status
    this.code = code
  }
}

const BASE = '/api/v1'
let accessToken: string | null = null
let refreshing: Promise<User | null> | null = null
let onLogout: (() => void) | null = null

export function setLogoutHandler(handler: () => void) {
  onLogout = handler
}

function message(body: unknown, fallback: string): string {
  if (body && typeof body === 'object' && 'detail' in body) {
    const detail = (body as { detail: unknown }).detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) return detail.map((d) => (d as { msg?: string }).msg ?? '').join('; ')
  }
  return fallback
}

async function parse(response: Response): Promise<unknown> {
  const text = await response.text()
  if (!text) return null
  try {
    return JSON.parse(text)
  } catch {
    return text
  }
}

async function fail(response: Response): Promise<never> {
  const body = await parse(response)
  const code = body && typeof body === 'object' ? (body as { code?: string }).code : undefined
  let text = message(body, `${response.status} ${response.statusText}`)
  if (response.status === 429) {
    const wait = response.headers.get('Retry-After')
    text = `Too many requests. Try again${wait ? ` in ${wait} s` : ' shortly'}.`
  }
  throw new ApiError(response.status, text, code)
}

/** Ask for a new access token with the refresh cookie (one request at a time). */
export function refresh(): Promise<User | null> {
  if (!refreshing) {
    refreshing = (async () => {
      const response = await fetch(`${BASE}/auth/refresh`, { method: 'POST', credentials: 'same-origin' })
      if (!response.ok) {
        accessToken = null
        return null
      }
      const body = (await response.json()) as { access_token: string; user: User }
      accessToken = body.access_token
      return body.user
    })().finally(() => {
      refreshing = null
    })
  }
  return refreshing
}

async function send(path: string, init: RequestInit = {}, retry = true): Promise<Response> {
  const headers = new Headers(init.headers)
  if (accessToken) headers.set('Authorization', `Bearer ${accessToken}`)
  const response = await fetch(`${BASE}${path}`, { ...init, headers, credentials: 'same-origin' })
  if (response.status === 401 && retry && !path.startsWith('/auth/')) {
    const user = await refresh()
    if (user) return send(path, init, false)
    onLogout?.()
  }
  return response
}

async function json<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await send(path, init)
  if (!response.ok) await fail(response)
  return (await parse(response)) as T
}

function body(data: unknown): RequestInit {
  return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }
}

async function login(path: string, data: unknown): Promise<User> {
  const response = await fetch(`${BASE}${path}`, { ...body(data), credentials: 'same-origin' })
  if (!response.ok) await fail(response)
  const result = (await response.json()) as { access_token: string; user: User }
  accessToken = result.access_token
  return result.user
}

export const api = {
  config: () => json<{ registration: boolean; oidc: boolean; oidc_provider: string | null; password_min_length: number }>('/auth/config'),
  register: (email: string, password: string) => login('/auth/register', { email, password }),
  login: (email: string, password: string) => login('/auth/login', { email, password }),
  async logout() {
    await fetch(`${BASE}/auth/logout`, { method: 'POST', credentials: 'same-origin' })
    accessToken = null
  },

  documents: () => json<Doc[]>('/documents'),
  upload(file: File) {
    const form = new FormData()
    form.append('file', file)
    return json<{ document: Doc; job: Job | null; duplicate: boolean }>('/documents', { method: 'POST', body: form })
  },
  deleteDocument: (id: string) => json<{ deleted: string }>(`/documents/${id}`, { method: 'DELETE' }),
  reindex: (id: string) => json<Job>(`/documents/${id}/reindex`, { method: 'POST' }),
  latestJob: (id: string) => json<Job | null>(`/documents/${id}/job`),
  async fileUrl(id: string): Promise<string> {
    // Fetched with the token, shown from a blob: URL (an <iframe> cannot send headers)
    const response = await send(`/documents/${id}/file`)
    if (!response.ok) await fail(response)
    return URL.createObjectURL(await response.blob())
  },

  conversations: () => json<Conversation[]>('/conversations'),
  conversation: (id: string) => json<Conversation & { messages: Message[] }>(`/conversations/${id}`),
  deleteConversation: (id: string) => json<null>(`/conversations/${id}`, { method: 'DELETE' }),
  feedback: (messageId: string, rating: 1 | -1) => json<null>(`/messages/${messageId}/feedback`, body({ rating })),
  search: (question: string, documentIds: string[] | null) =>
    json<{ passages: Passage[] }>('/search', body({ question, document_ids: documentIds, k: 5 })),

  researchStatus: () => json<Record<string, unknown>>('/research/status'),
  researchBackfill: () => json<Record<string, unknown>>('/research/backfill', { method: 'POST' }),
  researchAsk: (question: string, documentIds: string[] | null, graph: boolean, multihop: boolean) =>
    json<ResearchResult>('/research/ask', body({ question, document_ids: documentIds, graph, multihop })),
  async researchReport(question: string, documentIds: string[] | null): Promise<string> {
    const response = await send('/research/report', body({ question, document_ids: documentIds }))
    if (!response.ok) await fail(response)
    return URL.createObjectURL(await response.blob())
  },

  adminStats: () => json<Record<string, unknown>>('/admin/stats'),
  adminUsers: () => json<User[]>('/admin/users'),
  adminPatchUser: (id: string, patch: Partial<Pick<User, 'role' | 'is_active'>>) =>
    json<User>(`/admin/users/${id}`, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(patch) }),
  adminJobs: () => json<Job[]>('/admin/jobs'),
}

export interface ResearchResult {
  question: string
  scope: string[]
  status: string
  plan: Record<string, unknown>
  hops: Record<string, unknown>[]
  findings: { kind: string; text: string; refs: number[]; verification: string }[]
  references: { n: number; source: string; page: number; quote: string }[]
  uncertainty: string | null
  missing: string[]
  warnings: string[]
  seconds: number
}

export interface StreamHandlers {
  meta?: (data: { conversation_id: string; user_message_id: string }) => void
  progress?: (data: { stage: string }) => void
  evidence?: (data: { standalone_question: string; passages: Passage[] }) => void
  token?: (data: { text: string; draft: boolean }) => void
  workflow?: (data: { steps: WorkflowStep[] }) => void
  final?: (data: FinalEvent) => void
  error?: (data: { code: string; message: string }) => void
}

/** POST /chat/stream and read its Server-Sent Events (EventSource cannot POST or send headers). */
export async function streamChat(
  request: { question: string; conversation_id?: string | null; document_ids?: string[] | null },
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  const response = await send('/chat/stream', { ...body(request), signal })
  if (!response.ok || !response.body) await fail(response)
  const reader = response.body!.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let split: number
    while ((split = buffer.indexOf('\n\n')) >= 0) {
      const block = buffer.slice(0, split)
      buffer = buffer.slice(split + 2)
      let name = ''
      let data = ''
      for (const line of block.split('\n')) {
        if (line.startsWith('event: ')) name = line.slice(7)
        else if (line.startsWith('data: ')) data += line.slice(6)
      }
      if (!name || name === 'done') continue
      const handler = handlers[name as keyof StreamHandlers] as ((d: unknown) => void) | undefined
      handler?.(data ? JSON.parse(data) : {})
    }
  }
}
