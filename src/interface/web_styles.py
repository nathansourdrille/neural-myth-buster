"""Styles CSS inline de l'interface web."""

CSS_TEXT = """
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

body {
    background: #0f0f17;
    color: #e0e0e0;
    font-family: 'DM Sans', sans-serif;
    height: 100vh;
    overflow: hidden;
}

#header {
    background: #12122a;
    border-bottom: 1px solid #252545;
    padding: 10px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-family: 'Space Mono', monospace;
    font-size: 14px;
    font-weight: 700;
    color: #c8c8e8;
    letter-spacing: 0.08em;
    height: 46px;
}

#main-zone {
    display: flex;
    height: calc(100vh - 46px - 200px);
    background: #16161f;
    border-bottom: 1px solid #252535;
}

#panel-network {
    flex: 1;
    padding: 8px;
    position: relative;
}

#panel-results {
    width: 200px;
    background: #111118;
    border-left: 1px solid #252535;
    padding: 16px 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
}

.result-card {
    background: #1a1a28;
    border: 1px solid #2a2a42;
    border-radius: 6px;
    padding: 10px 12px;
}

.result-label {
    font-family: 'Space Mono', monospace;
    font-size: 9px;
    color: #555;
    letter-spacing: 0.15em;
    display: block;
    margin-bottom: 4px;
}

.result-value {
    font-family: 'Space Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    color: #e0e0e0;
}

.result-value-loss {
    padding-top: 2px;
}

.btn-play {
    width: 52px;
    height: 52px;
    border-radius: 50%;
    background: #e74c3c;
    border: none;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
    transition: background 0.15s, transform 0.1s;
    box-shadow: 0 0 16px rgba(231,76,60,0.35);
}
.btn-play:hover { background: #c0392b; transform: scale(1.07); }
.btn-play:active { transform: scale(0.96); }

#dashboard {
    height: 200px;
    background: #1a1a25;
    display: flex;
    align-items: stretch;
    padding: 0 8px;
    border-top: 2px solid #2a2a3e;
    gap: 0;
}

.dash-section {
    flex: 1;
    padding: 14px 16px;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 8px;
}

#section-neuron { flex: 1.1; }
#section-layer  { flex: 1.4; }
#section-help   { flex: 0.9; }

.dash-separator {
    width: 1px;
    background: #2a2a3e;
    margin: 14px 0;
}

.dash-section-header {
    display: flex;
    align-items: baseline;
    gap: 8px;
    margin-bottom: 4px;
}

.dash-section-label {
    font-family: 'Space Mono', monospace;
    font-size: 9px;
    letter-spacing: 0.18em;
    color: #555;
}

.dash-section-number {
    font-family: 'Space Mono', monospace;
    font-size: 18px;
    font-weight: 700;
    color: #ffd166;
}

.btn-weight-adj {
    width: 22px;
    height: 22px;
    background: #252535;
    border: 1px solid #3a3a55;
    color: #aaa;
    border-radius: 4px;
    cursor: pointer;
    font-size: 14px;
    line-height: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0;
    transition: background 0.1s;
}
.btn-weight-adj:hover { background: #353550; color: #fff; }

.btn-modifier {
    background: #252535;
    border: 1px solid #3a3a55;
    color: #c8c8e8;
    padding: 6px 16px;
    border-radius: 4px;
    font-family: 'DM Sans', sans-serif;
    font-size: 12px;
    cursor: pointer;
    transition: background 0.15s;
    align-self: flex-start;
    margin-top: auto;
}
.btn-modifier:hover { background: #353550; border-color: #5a5a88; }

.dash-field { margin-bottom: 6px; }

.dash-field-label {
    font-size: 11px;
    color: #888;
    margin-bottom: 4px;
    display: block;
    font-family: 'DM Sans', sans-serif;
}

.dash-dropdown .Select-control {
    background: #1e1e2e !important;
    border: 1px solid #3a3a55 !important;
    border-radius: 4px !important;
    color: #e0e0e0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 12px !important;
}

.Select-menu-outer {
    background: #1e1e2e !important;
    border: 1px solid #3a3a55 !important;
    color: #e0e0e0 !important;
    font-size: 12px !important;
}

#gradient-info {
    font-size: 11px;
    color: #777;
    font-family: 'Space Mono', monospace;
}

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #111; }
::-webkit-scrollbar-thumb { background: #333; border-radius: 2px; }

/* ---- Modal historique des poids ---- */
.weight-modal-overlay {
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    background: rgba(0, 0, 0, 0.72);
    z-index: 1000;
    display: flex;
    align-items: center;
    justify-content: center;
}
.weight-modal-overlay.hidden { display: none; }

.weight-modal-box {
    background: #1a1a2e;
    border: 1px solid #3a3a5e;
    border-radius: 10px;
    width: min(90vw, 860px);
    max-height: 82vh;
    overflow-y: auto;
    box-shadow: 0 8px 40px rgba(0,0,0,0.6);
    padding: 0;
}

.weight-modal-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 16px 20px;
    border-bottom: 1px solid #2a2a42;
    position: sticky;
    top: 0;
    background: #1a1a2e;
    z-index: 1;
}

.btn-modal-close {
    background: #252535;
    border: 1px solid #3a3a55;
    color: #aaa;
    width: 28px; height: 28px;
    border-radius: 50%;
    cursor: pointer;
    font-size: 13px;
    display: flex; align-items: center; justify-content: center;
    transition: background 0.15s, color 0.15s;
    padding: 0;
}
.btn-modal-close:hover { background: #e74c3c; color: #fff; border-color: #e74c3c; }

.weight-modal-step-info {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    color: #888;
    padding: 12px 20px 4px;
    letter-spacing: 0.06em;
}

.weight-history-slider .rc-slider-rail { background: #2a2a42; }
.weight-history-slider .rc-slider-track { background: #3498db; }
.weight-history-slider .rc-slider-handle { border-color: #3498db; background: #1a1a2e; }

.btn-history {
    background: #1a2a3a !important;
    border-color: #3498db !important;
    color: #7ec8f8 !important;
}
.btn-history:hover { background: #1e3550 !important; }
"""
