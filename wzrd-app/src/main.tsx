import React from 'react';
import ReactDOM from 'react-dom/client';
import './index.css';
import App from './App';
import { initPreviewMode } from './api/previewMode';
import { startFrameMonitor } from './api/frameMonitor';
import { installTooltips } from './ui/tooltip';

startFrameMonitor();
installTooltips();

initPreviewMode().finally(() =>
  ReactDOM.createRoot(document.getElementById('root')!).render(
    <React.StrictMode>
      <App />
    </React.StrictMode>
  )
);
