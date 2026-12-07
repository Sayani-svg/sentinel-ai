import { NavLink } from 'react-router-dom';
import { NAV_ITEMS } from '../../utils/constants';

export function Sidebar() {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark" aria-hidden="true">
          S
        </div>
        <div>
          <strong>Sentinel AI</strong>
          <span>Research console</span>
        </div>
      </div>
      <nav className="side-nav" aria-label="Primary">
        {NAV_ITEMS.map((item) => (
          <NavLink
            key={item.path}
            to={item.path}
            end={item.path === '/'}
            className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}
          >
            <span>{item.label}</span>
            <small>{item.description}</small>
          </NavLink>
        ))}
      </nav>
      <div className="sidebar-foot">
        <span>Authenticated workspace</span>
        <span>No simulated traffic</span>
      </div>
    </aside>
  );
}
