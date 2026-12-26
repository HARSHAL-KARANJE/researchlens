import { useEffect, useState, type FormEvent } from 'react'
import { api, type User } from '../api'

export default function Login({ onLogin }: { onLogin: (user: User) => void }) {
  const [mode, setMode] = useState<'login' | 'register'>('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [config, setConfig] = useState<{ registration: boolean; oidc: boolean; oidc_provider: string | null; password_min_length: number }>()

  useEffect(() => {
    api.config().then(setConfig).catch(() => undefined)
  }, [])

  async function submit(event: FormEvent) {
    event.preventDefault()
    setBusy(true)
    setError(null)
    try {
      onLogin(mode === 'login' ? await api.login(email, password) : await api.register(email, password))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="login-page">
      <form className="card login" onSubmit={submit}>
        <h1>
          <span className="logo" aria-hidden>◎</span> ResearchLens
        </h1>
        <p className="muted">Ask questions about your own research papers. Every answer cites the page it came from.</p>
        <label>
          Email
          <input type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} />
        </label>
        <label>
          Password
          <input
            type="password"
            autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
            required
            minLength={mode === 'register' ? config?.password_min_length ?? 10 : 1}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </label>
        {mode === 'register' && (
          <p className="hint">At least {config?.password_min_length ?? 10} characters, with upper- and lower-case letters and a digit.</p>
        )}
        {error && <p className="error" role="alert">{error}</p>}
        <button className="primary" disabled={busy}>
          {busy ? 'Please wait…' : mode === 'login' ? 'Log in' : 'Create account'}
        </button>
        {config?.oidc && (
          <a className="button secondary" href="/api/v1/auth/oidc/login">
            Continue with {config.oidc_provider ?? 'single sign-on'}
          </a>
        )}
        {(config?.registration ?? true) && (
          <button
            type="button"
            className="link"
            onClick={() => {
              setMode(mode === 'login' ? 'register' : 'login')
              setError(null)
            }}
          >
            {mode === 'login' ? 'No account yet? Register' : 'Have an account? Log in'}
          </button>
        )}
      </form>
    </div>
  )
}
