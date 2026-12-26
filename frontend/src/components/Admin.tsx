import { useCallback, useEffect, useState } from 'react'
import { api, type Job, type User } from '../api'

// Administrators manage accounts and watch the system; they get no view of users' documents
export default function Admin({ me }: { me: User }) {
  const [stats, setStats] = useState<Record<string, unknown> | null>(null)
  const [users, setUsers] = useState<User[]>([])
  const [jobs, setJobs] = useState<Job[]>([])
  const [error, setError] = useState<string | null>(null)

  type Loaded = [Record<string, unknown>, User[], Job[]]
  const show = useCallback(([s, u, j]: Loaded) => {
    setStats(s)
    setUsers(u)
    setJobs(j)
  }, [])
  const fail = useCallback((e: unknown) => setError(e instanceof Error ? e.message : 'Could not load'), [])

  const load = useCallback(async () => {
    try {
      show(await Promise.all([api.adminStats(), api.adminUsers(), api.adminJobs()]))
    } catch (e) {
      fail(e)
    }
  }, [show, fail])

  // First load: state is set in the promise callback, and skipped if the page was left
  useEffect(() => {
    let alive = true
    Promise.all([api.adminStats(), api.adminUsers(), api.adminJobs()])
      .then((result) => {
        if (alive) show(result)
      })
      .catch((e) => {
        if (alive) fail(e)
      })
    return () => {
      alive = false
    }
  }, [show, fail])

  async function patch(user: User, change: Partial<Pick<User, 'role' | 'is_active'>>) {
    try {
      await api.adminPatchUser(user.id, change)
      await load()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Update failed')
    }
  }

  const counts = (key: string) => Object.entries((stats?.[key] as Record<string, number>) ?? {})

  return (
    <section className="page">
      {error && <p className="error">{error}</p>}
      <div className="stats">
        <div className="card stat"><span className="muted">Users</span><strong>{String(stats?.users ?? '–')}</strong></div>
        <div className="card stat"><span className="muted">Documents</span>{counts('documents').map(([k, v]) => <span key={k}>{k}: {v}</span>)}</div>
        <div className="card stat"><span className="muted">Jobs</span>{counts('jobs').map(([k, v]) => <span key={k}>{k}: {v}</span>)}</div>
        <div className="card stat"><span className="muted">Backends</span>{Object.entries((stats?.backends as Record<string, string>) ?? {}).map(([k, v]) => <span key={k}>{k}: {v}</span>)}</div>
      </div>
      <h2>Users</h2>
      <table className="table">
        <thead><tr><th>Email</th><th>Role</th><th>Active</th><th>Created</th><th aria-label="Actions" /></tr></thead>
        <tbody>
          {users.map((u) => (
            <tr key={u.id}>
              <td>{u.email}{u.id === me.id ? ' (you)' : ''}</td>
              <td><span className="badge neutral">{u.role}</span></td>
              <td>{u.is_active ? 'yes' : 'no'}</td>
              <td>{new Date(u.created_at).toLocaleDateString()}</td>
              <td className="actions">
                {u.id !== me.id && (
                  <>
                    <button className="ghost" onClick={() => patch(u, { role: u.role === 'admin' ? 'user' : 'admin' })}>
                      {u.role === 'admin' ? 'Make user' : 'Make admin'}
                    </button>
                    <button className="ghost danger" onClick={() => patch(u, { is_active: !u.is_active })}>
                      {u.is_active ? 'Disable' : 'Enable'}
                    </button>
                  </>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <h2>Recent processing jobs</h2>
      <table className="table">
        <thead><tr><th>Job</th><th>Kind</th><th>Status</th><th>Stage</th><th>Attempts</th><th>Error</th></tr></thead>
        <tbody>
          {jobs.map((j) => (
            <tr key={j.id}>
              <td className="mono">{j.id.slice(0, 8)}</td>
              <td>{j.kind}</td>
              <td><span className={`badge ${j.status === 'succeeded' ? 'ready' : j.status}`}>{j.status}</span></td>
              <td>{j.stage ?? '–'} {j.progress}%</td>
              <td>{j.attempts}</td>
              <td className="small">{j.error ?? ''}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}
