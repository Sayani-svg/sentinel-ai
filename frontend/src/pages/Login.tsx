import { useState } from 'react';
import { Navigate, useLocation, useNavigate } from 'react-router-dom';
import { useAuth } from '../hooks/useAuth';
import { describeApiError } from '../services/api';

export function Login() {
  const { login, register, status } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<{ title: string; message: string } | null>(null);
  const [notice, setNotice] = useState('');

  const from = (location.state as { from?: string } | null)?.from ?? '/';

  if (status === 'authenticated') {
    return <Navigate to={from} replace />;
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setNotice('');
    try {
      if (mode === 'login') {
        await login(email, password);
        navigate(from, { replace: true });
      } else {
        await register(name, email, password);
        setMode('login');
        setPassword('');
        setNotice('Account created as Viewer. Sign in to continue.');
      }
    } catch (cause) {
      setError(describeApiError(cause));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="auth-page">
      <div className="auth-panel">
        <div className="auth-brand">
          <div className="brand-mark" aria-hidden="true">S</div>
          <div>
            <strong>Sentinel AI</strong>
            <span>Research console</span>
          </div>
        </div>
        <h1>{mode === 'login' ? 'Sign in' : 'Create an account'}</h1>
        <p className="auth-copy">
          All detection requests use a bearer token issued by the FastAPI backend.
        </p>

        {error ? (
          <div className="alert alert--danger">
            <strong>{error.title}</strong>
            <span>{error.message}</span>
          </div>
        ) : null}
        {notice ? <div className="alert alert--success"><span>{notice}</span></div> : null}

        <form className="auth-form" onSubmit={submit}>
          {mode === 'register' ? (
            <label>
              <span>Full name</span>
              <input
                value={name}
                onChange={(event) => setName(event.target.value)}
                autoComplete="name"
                required
              />
            </label>
          ) : null}
          <label>
            <span>Email</span>
            <input
              type="email"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              autoComplete="email"
              required
            />
          </label>
          <label>
            <span>Password</span>
            <input
              type="password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
              required
            />
          </label>
          <button type="submit" className="button button--primary" disabled={busy}>
            {busy ? 'Please wait…' : mode === 'login' ? 'Sign in' : 'Create account'}
          </button>
        </form>

        <button
          type="button"
          className="link-button"
          onClick={() => {
            setMode(mode === 'login' ? 'register' : 'login');
            setError(null);
            setNotice('');
          }}
        >
          {mode === 'login' ? 'Need an account? Register' : 'Already registered? Sign in'}
        </button>
        <p className="auth-footnote">
          Self-registration creates a Viewer account. Detection requires an Analyst or Admin role
          assigned by an administrator.
        </p>
      </div>
    </div>
  );
}
