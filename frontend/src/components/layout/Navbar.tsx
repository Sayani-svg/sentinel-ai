import { useLocation, useNavigate } from 'react-router-dom';
import { useAuth } from '../../hooks/useAuth';
import { NAV_ITEMS } from '../../utils/constants';
import { SourceTag } from '../common/SourceTag';

export function Navbar() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const current = NAV_ITEMS.find((item) => item.path === location.pathname);

  return (
    <header className="topbar">
      <div className="topbar-title">
        <span className="eyebrow">Console</span>
        <h1>{current?.label ?? 'Sentinel AI'}</h1>
        <p>{current?.description ?? 'Research and detection workspace'}</p>
      </div>
      <div className="topbar-actions">
        <SourceTag tone="research">Day 4 verified artifacts</SourceTag>
        {user ? (
          <div className="account-block">
            <div>
              <strong>{user.name}</strong>
              <span>{user.role}</span>
            </div>
            <button
              type="button"
              className="button button--ghost"
              onClick={() => {
                logout();
                navigate('/login', { replace: true });
              }}
            >
              Sign out
            </button>
          </div>
        ) : null}
      </div>
    </header>
  );
}
