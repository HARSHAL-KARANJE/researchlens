import { useCallback, useEffect, useState } from 'react'
import { api, refresh, setLogoutHandler, type Doc, type User } from './api'
import Admin from './components/Admin'
import Chat from './components/Chat'
import Library from './components/Library'
import Login from './components/Login'
import PdfViewer, { type PdfTarget } from './components/PdfViewer'
import Research from './components/Research'

type View = 'chat' | 'library' | 'research' | 'admin'

export default function App() {
  const [user, setUser] = useState<User | null>(null)
  const [checking, setChecking] = useState(true)
  const [view, setView] = useState<View>('chat')
  const [docs, setDocs] = useState<Doc[]>([])
  const [pdf, setPdf] = useState<PdfTarget | null>(null)

  // A refresh cookie from an earlier visit (or the OIDC redirect) logs straight in
  useEffect(() => {
    setLogoutHandler(() => setUser(null))
    refresh()
      .then(setUser)
      .finally(() => setChecking(false))
  }, [])

  const reloadDocs = useCallback(async () => {
    try {
      setDocs(await api.documents())
    } catch {
      /* shown by the Library view */
    }
  }, [])

  // Load the library after login. State is set only in the promise callback, and not at
  // all if the user logged out (or the view went away) before the answer arrived
  useEffect(() => {
    if (!user) return
    let alive = true
    api
      .documents()
      .then((list) => {
        if (alive) setDocs(list)
      })
      .catch(() => {
        /* shown by the Library view */
      })
    return () => {
      alive = false
    }
  }, [user])

  // Poll while something is being processed, so statuses update without a reload
  useEffect(() => {
    if (!user || !docs.some((d) => d.status === 'queued' || d.status === 'processing')) return
    const timer = window.setInterval(reloadDocs, 1500)
    return () => window.clearInterval(timer)
  }, [user, docs, reloadDocs])

  if (checking) return <div className="splash">Loading…</div>
  if (!user) return <Login onLogin={setUser} />

  const ready = docs.filter((d) => d.status === 'ready')
  const views: View[] = user.role === 'admin' ? ['chat', 'library', 'research', 'admin'] : ['chat', 'library', 'research']
  const label = (v: View) =>
    v === 'chat' ? 'Chat' : v === 'library' ? `Library (${docs.length})` : v === 'research' ? 'Research' : 'Admin'

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden>◎</span> ResearchLens
        </div>
        <nav className="tabs" aria-label="Main">
          {views.map((v) => (
            <button key={v} className={view === v ? 'tab active' : 'tab'} onClick={() => setView(v)}>
              {label(v)}
            </button>
          ))}
        </nav>
        <div className="account">
          <span className="email" title={user.email}>{user.email}</span>
          {user.role === 'admin' && <span className="badge neutral">admin</span>}
          <button
            className="ghost"
            onClick={async () => {
              await api.logout()
              setUser(null)
            }}
          >
            Log out
          </button>
        </div>
      </header>
      <main className="content">
        {view === 'chat' && <Chat docs={ready} onOpenPdf={setPdf} />}
        {view === 'library' && <Library docs={docs} reload={reloadDocs} onOpenPdf={setPdf} />}
        {view === 'research' && <Research docs={ready} />}
        {view === 'admin' && user.role === 'admin' && <Admin me={user} />}
      </main>
      {pdf && <PdfViewer target={pdf} onClose={() => setPdf(null)} />}
    </div>
  )
}
