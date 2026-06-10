import React from 'react';
import { createRoot } from 'react-dom/client';
import App from '@/App.jsx';
import '@/index.css';

const root = document.getElementById('root');

function renderFatal(message, error) {
  if (!root) {
    return;
  }
  const details = error ? String(error.stack || error.message || error) : '';
  root.innerHTML = `
    <div style="font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', 'Courier New', monospace; padding: 24px; background: #050505; color: #f5f5f5; min-height: 100vh;">
      <h1 style="font-size: 18px; margin: 0 0 12px;">Standalone App Failed to Render</h1>
      <p style="margin: 0 0 12px;">${message}</p>
      <pre style="white-space: pre-wrap; background: #111; padding: 12px; border: 1px solid #333;">${details}</pre>
      <p style="margin-top: 12px; color: #999;">Open DevTools Console for the full error.</p>
    </div>
  `;
}

window.addEventListener('error', (event) => {
  renderFatal('A runtime error occurred before React mounted.', event.error || event.message);
});

window.addEventListener('unhandledrejection', (event) => {
  renderFatal('An unhandled promise rejection occurred before React mounted.', event.reason);
});

class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error) {
    renderFatal('React encountered an error while rendering.', error);
  }

  render() {
    if (this.state.error) {
      return null;
    }
    return this.props.children;
  }
}

if (!root) {
  throw new Error('Root element #root not found.');
}

createRoot(root).render(
  <React.StrictMode>
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  </React.StrictMode>
);
