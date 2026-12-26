import { NavLink } from "react-router-dom";
import useTheme from "../useTheme.js";
import { API_URL } from "../api.js";

export default function Navbar() {
  const [theme, toggle] = useTheme();
  return (
    <header className="navbar">
      <div className="navbar-inner">
        <NavLink to="/" className="brand">
          <span className="brand-logo" aria-hidden="true">🌾</span>
          <span>RiceLeaf&nbsp;AI</span>
        </NavLink>
        <nav className="nav-links" aria-label="Main navigation">
          <NavLink to="/" end>Detect</NavLink>
          <NavLink to="/history">History</NavLink>
          <NavLink to="/dashboard">Dashboard</NavLink>
          <a href={`${API_URL}/docs`} target="_blank" rel="noreferrer">API docs</a>
        </nav>
        <button className="icon-button" onClick={toggle} aria-label="Toggle dark/light theme" title="Toggle theme">
          {theme === "dark" ? "☀️" : "🌙"}
        </button>
      </div>
    </header>
  );
}
