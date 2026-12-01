"""
TrustFed web dashboard markup and browser code.

Kept separate from ``dashboard/monitor.py`` so the FastAPI/CLI plumbing stays
readable.  ``monitor.py`` re-exports :data:`WEB_HTML` for existing callers and
tests.

Security note: every value that originates from the orchestrator or a client
is either rendered with ``textContent`` or escaped through ``escapeHtml``
before being interpolated into a template string.
"""
from __future__ import annotations

WEB_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>TrustFed — Privacy Command Center</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
  <style>
    :root {
      --bg: #050912; --bg-soft: #081120; --card: #0d1728; --panel: #111d33;
      --border: #1e304d; --border-soft: #16263f;
      --text: #e6f1ff; --muted: #8aa4c8;
      --cyan: #22d3ee; --teal: #2dd4bf; --emerald: #34d399;
      --amber: #f59e0b; --red: #f43f5e; --violet: #a78bfa;
      --glow: 0 0 24px rgba(34, 211, 238, 0.28);
    }
    * { box-sizing: border-box; }
    html { color-scheme: dark; }
    body {
      margin: 0; min-height: 100vh; color: var(--text);
      font-family: "Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
      background:
        radial-gradient(900px 520px at 10% -8%, rgba(34, 211, 238, 0.15), transparent 62%),
        radial-gradient(760px 440px at 92% -2%, rgba(167, 139, 250, 0.13), transparent 60%),
        radial-gradient(900px 600px at 50% 110%, rgba(45, 212, 191, 0.07), transparent 65%),
        linear-gradient(180deg, #050912 0%, #07101f 55%, #04070e 100%);
      padding: 20px clamp(12px, 3vw, 34px) 52px;
    }
    body::before {
      content: ""; position: fixed; inset: 0; pointer-events: none; z-index: -1;
      background-image:
        linear-gradient(rgba(148, 163, 184, 0.045) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, 0.045) 1px, transparent 1px);
      background-size: 46px 46px;
      -webkit-mask-image: radial-gradient(circle at 50% 0%, black, transparent 80%);
      mask-image: radial-gradient(circle at 50% 0%, black, transparent 80%);
    }
    .topbar {
      position: relative; display: flex; flex-wrap: wrap; gap: 16px;
      align-items: center; justify-content: space-between;
      padding: 16px 20px; border: 1px solid var(--border); border-radius: 18px;
      background: linear-gradient(135deg, rgba(13, 23, 40, 0.97), rgba(8, 15, 29, 0.9));
      box-shadow: 0 22px 55px rgba(0, 0, 0, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.035);
      overflow: hidden;
    }
    .topbar::after {
      content: ""; position: absolute; left: 12%; right: 12%; bottom: -70%;
      height: 110px; pointer-events: none;
      background: radial-gradient(ellipse, rgba(34, 211, 238, 0.2), transparent 70%);
    }
    .brand { display: flex; align-items: center; gap: 14px; min-width: 0; }
    .brand-mark {
      width: 48px; height: 48px; flex: 0 0 48px; border-radius: 14px;
      display: grid; place-items: center; font-weight: 800; letter-spacing: 0.06em;
      color: #04111f; background: linear-gradient(135deg, var(--cyan), var(--teal));
      box-shadow: var(--glow); transform: translateZ(24px);
    }
    h1 { font-size: clamp(1.05rem, 2vw, 1.3rem); margin: 0; letter-spacing: 0.01em; }
    .subtitle { margin: 4px 0 0; color: var(--muted); font-size: 0.78rem; }
    .status-strip { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .chip {
      border: 1px solid var(--border); background: rgba(17, 29, 51, 0.78);
      color: var(--muted); padding: 6px 11px; border-radius: 999px;
      font-size: 0.76rem; font-variant-numeric: tabular-nums; white-space: nowrap;
    }
    .chip strong { color: var(--text); font-weight: 700; }
    .actions { display: flex; flex-wrap: wrap; gap: 9px; align-items: center; }
    .btn {
      display: inline-flex; align-items: center; justify-content: center; gap: 8px;
      background: linear-gradient(160deg, rgba(34, 211, 238, 0.12), rgba(17, 29, 51, 0.92));
      color: var(--cyan); border: 1px solid var(--border);
      padding: 8px 14px; border-radius: 10px; text-decoration: none;
      font: inherit; font-size: 0.8rem; font-weight: 600; cursor: pointer;
      transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .btn:hover, .btn:focus-visible {
      border-color: var(--cyan); box-shadow: 0 0 20px rgba(34, 211, 238, 0.26);
      transform: translateY(-1px); outline: none;
    }
    .btn-primary {
      color: #04111f; border-color: transparent;
      background: linear-gradient(135deg, var(--cyan), var(--teal));
      box-shadow: 0 0 22px rgba(34, 211, 238, 0.32);
    }
    .btn-primary:hover, .btn-primary:focus-visible {
      color: #04111f; border-color: transparent;
      box-shadow: 0 0 30px rgba(45, 212, 191, 0.5);
    }
    .session-bar {
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
      justify-content: space-between; margin: 14px 0 18px; padding: 10px 14px;
      border: 1px dashed var(--border); border-radius: 12px;
      background: rgba(8, 17, 32, 0.62); font-size: 0.79rem; color: var(--muted);
    }
    #session-meta { overflow-wrap: anywhere; }
    .view-tabs {
      display: flex; flex-wrap: wrap; gap: 6px; width: max-content; max-width: 100%;
      margin-bottom: 20px; padding: 6px; border: 1px solid var(--border);
      border-radius: 14px; background: rgba(8, 16, 30, 0.82);
    }
    .view-tab {
      appearance: none; border: 0; background: transparent; color: var(--muted);
      padding: 9px 16px; border-radius: 10px; font: inherit; font-size: 0.81rem;
      font-weight: 600; cursor: pointer; transition: color 0.2s, background 0.2s, box-shadow 0.2s;
    }
    .view-tab:hover { color: var(--text); }
    .view-tab.active {
      color: #04111f; background: linear-gradient(135deg, var(--cyan), var(--teal));
      box-shadow: 0 0 18px rgba(34, 211, 238, 0.34);
    }
    .view-tab:focus-visible { outline: 2px solid var(--amber); outline-offset: 2px; }
    .view-panel { display: none; }
    .view-panel.active { display: block; animation: view-in 0.4s cubic-bezier(0.2, 0.7, 0.2, 1); }
    @keyframes view-in {
      from { opacity: 0; transform: translateY(10px) scale(0.995); }
      to { opacity: 1; transform: none; }
    }
    .card, .kpi, .tile {
      position: relative; background: linear-gradient(160deg, rgba(17, 29, 51, 0.93), rgba(10, 18, 34, 0.95));
      border: 1px solid var(--border); border-radius: 16px; padding: 18px;
      transform-style: preserve-3d;
      transition: transform 0.24s cubic-bezier(0.2, 0.7, 0.2, 1),
                  border-color 0.24s ease, box-shadow 0.24s ease;
    }
    .card { margin-bottom: 18px; }
    .kpi-grid, .feature-grid, .tile-grid, .two-col { perspective: 1000px; }
    .kpi-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
      gap: 16px; margin: 4px 0 20px; padding: 4px;
    }
    .feature-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 18px; padding: 4px;
    }
    .tile-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px; padding: 4px;
    }
    .two-col {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 18px; padding: 4px;
    }
    .kpi, .feature, .tile { overflow: visible; }
    .kpi:hover, .kpi:focus-visible, .feature:hover, .tile:hover, .tile:focus-visible {
      transform: perspective(1000px) translateY(-4px) scale(1.045);
      border-color: rgba(34, 211, 238, 0.68);
      box-shadow: 0 18px 42px rgba(0, 0, 0, 0.5), 0 0 26px rgba(34, 211, 238, 0.22);
      z-index: 3; outline: none;
    }
    .kpi { cursor: default; }
    .kpi .kpi-label {
      color: var(--muted); font-size: 0.71rem; font-weight: 700;
      text-transform: uppercase; letter-spacing: 0.1em;
    }
    .kpi .kpi-value {
      margin-top: 10px; font-size: 1.9rem; font-weight: 800;
      font-variant-numeric: tabular-nums; color: var(--cyan);
      text-shadow: 0 0 18px rgba(34, 211, 238, 0.36); transform: translateZ(18px);
    }
    .kpi .kpi-hint { margin-top: 7px; color: var(--muted); font-size: 0.73rem; line-height: 1.45; }
    .kpi.teal .kpi-value { color: var(--teal); text-shadow: 0 0 18px rgba(45, 212, 191, 0.34); }
    .kpi.amber .kpi-value { color: var(--amber); text-shadow: 0 0 18px rgba(245, 158, 11, 0.32); }
    .kpi.violet .kpi-value { color: var(--violet); text-shadow: 0 0 18px rgba(167, 139, 250, 0.34); }
    .section-title {
      display: flex; flex-wrap: wrap; align-items: flex-start;
      justify-content: space-between; gap: 12px; margin: 0 0 14px;
    }
    .section-title h2 { margin: 0; font-size: 1rem; letter-spacing: 0.01em; }
    .section-title h3 { margin: 0; font-size: 0.95rem; }
    .hint { color: var(--muted); font-size: 0.75rem; line-height: 1.5; }
    .small { color: var(--muted); font-size: 0.78rem; line-height: 1.5; }
    .bars { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }
    .bar-row .bar-top {
      display: flex; justify-content: space-between; gap: 12px;
      color: var(--muted); font-size: 0.76rem;
    }
    .bar-row .bar-top strong { color: var(--text); font-weight: 600; }
    .bar-track {
      height: 9px; margin-top: 8px; border-radius: 999px;
      background: #081120; border: 1px solid var(--border-soft); overflow: hidden;
    }
    .bar-fill {
      height: 100%; width: 0%; border-radius: 999px;
      background: linear-gradient(90deg, var(--cyan), var(--teal));
      box-shadow: 0 0 12px rgba(34, 211, 238, 0.55);
      transition: width 0.55s cubic-bezier(0.2, 0.7, 0.2, 1);
    }
    .bar-fill.amber { background: linear-gradient(90deg, var(--teal), var(--amber)); }
    .bar-fill.red { background: linear-gradient(90deg, var(--amber), var(--red)); }
    .chart-box { position: relative; height: 280px; margin-top: 4px; }
    .table-wrap {
      overflow-x: auto; border: 1px solid var(--border-soft); border-radius: 12px;
    }
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; font-variant-numeric: tabular-nums; }
    th {
      background: rgba(17, 29, 51, 0.94); padding: 10px; text-align: right;
      color: var(--cyan); font-weight: 600; white-space: nowrap;
    }
    th:first-child, td:first-child { text-align: left; }
    td {
      padding: 9px 10px; text-align: right; white-space: nowrap;
      border-top: 1px solid rgba(30, 48, 77, 0.55); color: #cfe1f7;
    }
    tbody tr { transition: background 0.18s ease; }
    tbody tr:hover { background: rgba(34, 211, 238, 0.055); }
    .badge {
      display: inline-block; padding: 4px 11px; border-radius: 999px;
      font-size: 0.78rem; font-weight: 700; letter-spacing: 0.02em;
    }
    .status-running { background: rgba(52, 211, 153, 0.16); color: var(--emerald); box-shadow: 0 0 14px rgba(52, 211, 153, 0.16); }
    .status-completed { background: rgba(34, 211, 238, 0.16); color: var(--cyan); }
    .status-failed { background: rgba(244, 63, 94, 0.16); color: var(--red); }
    .status-idle { background: rgba(245, 158, 11, 0.16); color: var(--amber); }
    .topology-shell {
      position: relative; overflow: hidden; border-radius: 16px;
      border: 1px solid var(--border-soft);
      background:
        radial-gradient(ellipse at 50% 45%, rgba(34, 211, 238, 0.09), transparent 62%),
        linear-gradient(180deg, #081120, #050b16);
    }
    #topology { display: block; width: 100%; height: auto; min-height: 300px; }
    #topology .edge { fill: none; stroke: rgba(94, 234, 212, 0.16); stroke-width: 1.6; }
    #topology .edge.beam-upload {
      stroke: var(--cyan); stroke-dasharray: 9 12;
      filter: drop-shadow(0 0 5px rgba(34, 211, 238, 0.85));
      animation: dash-flow 0.9s linear;
    }
    #topology .edge.beam-download {
      stroke: var(--emerald); stroke-dasharray: 9 12;
      filter: drop-shadow(0 0 5px rgba(52, 211, 153, 0.85));
      animation: dash-flow-rev 0.9s linear;
    }
    #topology .edge.beam-alert {
      stroke: var(--amber);
      filter: drop-shadow(0 0 6px rgba(245, 158, 11, 0.9));
    }
    @keyframes dash-flow { from { stroke-dashoffset: 42; } to { stroke-dashoffset: 0; } }
    @keyframes dash-flow-rev { from { stroke-dashoffset: 0; } to { stroke-dashoffset: 42; } }
    #topology .node { cursor: pointer; }
    #topology .node:focus { outline: none; }
    #topology .node:focus-visible .node-core { stroke: var(--amber); stroke-width: 3; }
    #topology .node-halo { opacity: 0.18; }
    #topology .node-send .node-halo, #topology .node-receive .node-halo {
      animation: halo-flash 0.9s ease;
    }
    @keyframes halo-flash { 0%, 100% { opacity: 0.18; } 50% { opacity: 0.9; } }
    #topology .node-label { fill: #e6f1ff; font-size: 12px; font-weight: 700; }
    #topology .node-sub { fill: #8aa4c8; font-size: 10px; letter-spacing: 0.06em; }
    #topology .hub-title { fill: #e6f1ff; font-size: 15px; font-weight: 800; letter-spacing: 0.03em; }
    #topology .hub-sub { fill: #8aa4c8; font-size: 10px; letter-spacing: 0.14em; text-transform: uppercase; }
    .legend {
      display: flex; flex-wrap: wrap; gap: 16px; margin-top: 14px;
      color: var(--muted); font-size: 0.75rem;
    }
    .legend span::before {
      content: ""; display: inline-block; width: 9px; height: 9px;
      border-radius: 50%; margin-right: 7px; background: var(--dot, var(--cyan));
      box-shadow: 0 0 10px var(--dot, var(--cyan)); vertical-align: middle;
    }
    .tile { cursor: pointer; }
    .tile-top { display: flex; align-items: center; gap: 9px; }
    .tile-dot { width: 9px; height: 9px; border-radius: 50%; box-shadow: 0 0 10px currentColor; }
    .tile-state {
      margin-top: 8px; font-size: 0.79rem; font-weight: 700;
      text-transform: uppercase; letter-spacing: 0.08em; color: var(--cyan);
    }
    .tile-alert .tile-state { color: var(--amber); }
    .tile-meta { margin-top: 6px; color: var(--muted); font-size: 0.74rem; line-height: 1.45; }
    .event-log { list-style: none; margin: 0; padding: 0; display: grid; gap: 8px; max-height: 320px; overflow: auto; }
    .event-log li {
      padding: 9px 12px; border-radius: 10px; border: 1px solid var(--border-soft);
      background: rgba(8, 16, 30, 0.72); color: #bcd2ec; font-size: 0.77rem;
      border-left: 3px solid var(--muted);
    }
    .event-log li.cyan { border-left-color: var(--cyan); }
    .event-log li.teal { border-left-color: var(--teal); }
    .event-log li.amber { border-left-color: var(--amber); }
    .event-log li.red { border-left-color: var(--red); }
    .benchmark-plot {
      max-width: 100%; border-radius: 12px; border: 1px solid var(--border);
      background: #fff; display: block;
    }
    .meta-row { display: flex; flex-wrap: wrap; gap: 14px; color: var(--muted); font-size: 0.76rem; margin-top: 6px; }
    @media (hover: none) {
      .kpi:hover, .feature:hover, .tile:hover { transform: none; box-shadow: none; }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {
        animation-duration: 0.001ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.001ms !important;
        scroll-behavior: auto !important;
      }
      .kpi:hover, .kpi:focus-visible, .feature:hover, .tile:hover, .tile:focus-visible {
        transform: none;
      }
      .view-panel.active { animation: none; }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">TF</div>
      <div>
        <h1>TrustFed Control Center</h1>
        <p class="subtitle">Federated fraud detection · secure aggregation · differential privacy</p>
      </div>
    </div>
    <div class="status-strip">
      <span class="badge status-idle" id="m-status">idle</span>
      <span class="chip">Round <strong id="top-round">0/0</strong></span>
      <span class="chip">ε <strong id="top-eps">0.0000</strong></span>
      <span class="chip"><strong id="top-clients">0</strong> banks online</span>
    </div>
    <div class="actions">
      <a class="btn" href="/export/json" download>JSON report</a>
      <a class="btn" href="/export/csv" download>CSV report</a>
    </div>
  </header>

  <div class="session-bar">
    <span id="session-meta">Connecting to orchestrator…</span>
    <span class="chip">Latest checkpoint <strong id="top-checkpoint">none</strong></span>
  </div>

  <nav class="view-tabs" role="tablist" aria-label="Dashboard views">
    <button type="button" class="view-tab active" data-view="overview" role="tab" aria-selected="true">Overview</button>
    <button type="button" class="view-tab" data-view="consortium" role="tab" aria-selected="false">Consortium &amp; Privacy</button>
    <button type="button" class="view-tab" data-view="benchmarks" role="tab" aria-selected="false">Benchmarks</button>
    <button type="button" class="view-tab" data-view="logs" role="tab" aria-selected="false">Logs &amp; Checkpoints</button>
  </nav>

  <section class="view-panel active" data-view-panel="overview" role="tabpanel" aria-label="Overview">
    <div class="kpi-grid">
      <div class="kpi" tabindex="0">
        <div class="kpi-label">Active Banks &amp; Quorum</div>
        <div class="kpi-value" id="kpi-clients">0 / 0</div>
        <div class="kpi-hint" id="kpi-quorum">Waiting for the consortium…</div>
      </div>
      <div class="kpi amber" tabindex="0">
        <div class="kpi-label">Cumulative Epsilon</div>
        <div class="kpi-value" id="kpi-eps">0.0000</div>
        <div class="kpi-hint" id="kpi-eps-hint">Lower ε means stronger privacy.</div>
      </div>
      <div class="kpi teal" tabindex="0">
        <div class="kpi-label">Latest AUPRC</div>
        <div class="kpi-value" id="kpi-auprc">—</div>
        <div class="kpi-hint" id="kpi-auprc-hint">Fraud precision-recall · closer to 1.0 is better.</div>
      </div>
      <div class="kpi violet" tabindex="0">
        <div class="kpi-label">ROC-AUC</div>
        <div class="kpi-value" id="kpi-auc">—</div>
        <div class="kpi-hint" id="kpi-auc-hint">Ranking quality · 1.0 is perfect, 0.5 is random.</div>
      </div>
    </div>

    <div class="card feature">
      <div class="section-title">
        <h2>Training Pulse</h2>
        <span class="hint">Quorum, rounds and privacy budget in plain English.</span>
      </div>
      <div class="bars">
        <div class="bar-row">
          <div class="bar-top"><span>Privacy budget used</span><strong id="bar-eps-label">0%</strong></div>
          <div class="bar-track"><div class="bar-fill amber" id="bar-eps"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-top"><span>Quorum readiness</span><strong id="bar-quorum-label">0 / 2</strong></div>
          <div class="bar-track"><div class="bar-fill" id="bar-quorum"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-top"><span>Session progress</span><strong id="bar-round-label">Round 0 / 0</strong></div>
          <div class="bar-track"><div class="bar-fill" id="bar-round"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-top"><span>Banks online</span><strong id="bar-active-label">0 online</strong></div>
          <div class="bar-track"><div class="bar-fill" id="bar-active"></div></div>
        </div>
      </div>
    </div>

    <div class="feature-grid">
      <div class="card feature">
        <div class="section-title">
          <h2>Model quality over rounds</h2>
          <span class="hint">Lower loss is better; accuracy and F1 closer to 1.0 is better.</span>
        </div>
        <div class="chart-box"><canvas id="perfChart"></canvas></div>
      </div>
      <div class="card feature">
        <div class="section-title">
          <h2>Privacy budget growth</h2>
          <span class="hint">Cumulative ε — lower means stronger privacy.</span>
        </div>
        <div class="chart-box"><canvas id="epsChart"></canvas></div>
      </div>
    </div>

    <div class="card">
      <div class="section-title">
        <h2>Round-by-round global metrics</h2>
        <span class="hint">AUC-ROC ranks fraud risk across all transactions.</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>Round</th><th>Loss</th><th>Accuracy</th><th>F1</th><th>Precision</th><th>Recall</th><th>AUC-ROC</th><th>Clients</th><th>ε (cumul.)</th><th>Duration</th></tr>
          </thead>
          <tbody id="rounds-body"></tbody>
        </table>
      </div>
    </div>
  </section>

  <section class="view-panel" data-view-panel="consortium" role="tabpanel" aria-label="Consortium and privacy">
    <div class="card feature">
      <div class="section-title">
        <div>
          <h2>Bank ↔ Orchestrator data flow</h2>
          <span class="hint">Cyan beams upload masked updates. Emerald beams broadcast the global model. Amber/red beams flag dropouts and SecAgg recovery.</span>
        </div>
        <button type="button" class="btn btn-primary" id="beam-simulate">Simulate send / receive pulse</button>
      </div>
      <div class="topology-shell">
        <svg id="topology" viewBox="0 0 900 470" role="img" aria-label="Multi-bank consortium topology around the TrustFed orchestrator">
          <defs>
            <radialGradient id="hubGlow" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stop-color="#22d3ee" stop-opacity="0.85"></stop>
              <stop offset="55%" stop-color="#0ea5e9" stop-opacity="0.25"></stop>
              <stop offset="100%" stop-color="#0ea5e9" stop-opacity="0"></stop>
            </radialGradient>
            <linearGradient id="hubCore" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stop-color="#22d3ee"></stop>
              <stop offset="100%" stop-color="#2dd4bf"></stop>
            </linearGradient>
            <filter id="beamGlow" x="-120%" y="-120%" width="340%" height="340%">
              <feGaussianBlur stdDeviation="3.5" result="blur"></feGaussianBlur>
              <feMerge><feMergeNode in="blur"></feMergeNode><feMergeNode in="SourceGraphic"></feMergeNode></feMerge>
            </filter>
          </defs>
          <g id="topology-edges"></g>
          <g id="topology-particles"></g>
          <g id="topology-hub" transform="translate(450,235)">
            <circle r="108" fill="url(#hubGlow)"></circle>
            <circle r="66" fill="#081120" stroke="rgba(34,211,238,0.45)" stroke-width="1.2"></circle>
            <circle r="54" fill="url(#hubCore)" opacity="0.13"></circle>
            <circle r="44" fill="#07101e" stroke="#22d3ee" stroke-width="1.6" filter="url(#beamGlow)"></circle>
            <text y="-4" text-anchor="middle" class="hub-title">TrustFed</text>
            <text y="14" text-anchor="middle" class="hub-sub">Orchestrator</text>
          </g>
          <g id="topology-nodes"></g>
        </svg>
      </div>
      <div class="legend">
        <span style="--dot:#22d3ee">Cyan · masked update upload</span>
        <span style="--dot:#34d399">Emerald · global model broadcast</span>
        <span style="--dot:#f59e0b">Amber · dropout / SecAgg recovery</span>
        <span style="--dot:#64748b">Slate · standby bank</span>
      </div>
    </div>

    <div class="card">
      <div class="section-title">
        <h2>Client status tiles</h2>
        <span class="hint">Hover a bank tile to inspect its role. Tiles enlarge in 3D without shifting the grid.</span>
      </div>
      <div class="tile-grid" id="client-tiles"></div>
    </div>

    <div class="card">
      <div class="section-title">
        <h2>Non-IID bank data shards</h2>
        <span class="hint">Each bank keeps its raw transactions local; only masked updates leave the device.</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Shard</th><th>Total</th><th>Legit</th><th>Fraud</th><th>Fraud %</th></tr></thead>
          <tbody id="shards-body"></tbody>
        </table>
      </div>
    </div>
  </section>

  <section class="view-panel" data-view-panel="benchmarks" role="tabpanel" aria-label="Benchmarks">
    <div class="card feature">
      <div class="section-title">
        <div>
          <h2>Benchmark Comparison (3-Seed)</h2>
          <div class="meta-row" id="benchmark-meta">Loading benchmark artifacts…</div>
        </div>
      </div>
      <div class="table-wrap">
        <table id="benchmark-table" style="display:none;">
          <thead>
            <tr>
              <th>Method</th><th>Loss</th><th>Acc</th><th>Prec</th><th>Rec</th>
              <th>F1</th><th>AUC</th><th>AUPRC</th><th>TP/FP/TN/FN</th><th>ε</th>
            </tr>
          </thead>
          <tbody id="benchmark-body"></tbody>
        </table>
      </div>
      <div id="benchmark-plot-wrap" style="display:none; margin-top: 18px;">
        <h3 style="margin: 0 0 8px; color: var(--cyan);">Privacy–Utility Trade-off</h3>
        <img id="benchmark-plot" class="benchmark-plot" alt="Privacy-utility trade-off plot">
      </div>
    </div>
  </section>

  <section class="view-panel" data-view-panel="logs" role="tabpanel" aria-label="Logs and checkpoints">
    <div class="two-col">
      <div class="card">
        <div class="section-title"><h2>Latest checkpoint</h2></div>
        <div id="latest-checkpoint" class="small">No checkpoint saved yet.</div>
      </div>
      <div class="card">
        <div class="section-title">
          <h2>Live event log</h2>
          <span class="hint">Plain-text telemetry events; never raw HTML.</span>
        </div>
        <ul id="event-log" class="event-log"></ul>
      </div>
    </div>

    <div class="card">
      <div class="section-title">
        <h2>Checkpoint history</h2>
        <span class="hint">Weights-only model snapshots saved after each aggregated round.</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Round</th><th>Checkpoint path</th><th>Duration</th></tr></thead>
          <tbody id="checkpoints-body"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="section-title">
        <h2>Per-client update log</h2>
        <span class="hint">Sample counts, local loss and ε spent as reported by each bank.</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Client ID</th><th>Round</th><th>Samples</th><th>Local Loss</th><th>Local Acc</th><th>ε Spent</th></tr></thead>
          <tbody id="clients-body"></tbody>
        </table>
      </div>
    </div>
  </section>

<script>
  const $ = (id) => document.getElementById(id);
  const REDUCED_MOTION = !!(window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const SVG_NS = 'http://www.w3.org/2000/svg';
  let perfChart = null, epsChart = null;

  // Escape untrusted strings before inserting any innerHTML markup.
  // session-meta and other plain-text fields use textContent instead.
  function escapeHtml(value) {
    return String(value ?? '').replace(/[&<>"']/g, ch => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    })[ch]);
  }

  // Render "mean ± std" while tolerating missing metrics or std values.
  function fmtMeanStd(value, std, digits) {
    if (value == null || value === '') return '-';
    const mean = Number(value);
    if (!Number.isFinite(mean)) return '-';
    const spread = Number(std);
    const meanStr = mean.toFixed(digits);
    return (std == null || !Number.isFinite(spread))
      ? meanStr
      : `${meanStr} ± ${spread.toFixed(digits)}`;
  }

  // Confusion-matrix counts are integers; their across-seed std stays decimal.
  function fmtCount(value, std) {
    if (value == null || value === '') return '-';
    const mean = Number(value);
    if (!Number.isFinite(mean)) return '-';
    const spread = Number(std);
    const meanStr = String(Math.round(mean));
    return (std == null || !Number.isFinite(spread))
      ? meanStr
      : `${meanStr} ± ${spread.toFixed(1)}`;
  }

  function fmtNumber(value, digits = 4, fallback = '—') {
    if (value == null || value === '') return fallback;
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(digits) : fallback;
  }

  // -- View switching ------------------------------------------------------
  function switchView(name) {
    document.querySelectorAll('[data-view-panel]').forEach(panel => {
      panel.classList.toggle('active', panel.dataset.viewPanel === name);
    });
    document.querySelectorAll('[data-view]').forEach(tab => {
      const active = tab.dataset.view === name;
      tab.classList.toggle('active', active);
      tab.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    if (name === 'overview') {
      window.setTimeout(() => {
        if (perfChart) perfChart.resize();
        if (epsChart) epsChart.resize();
      }, 80);
    }
  }

  function initViewTabs() {
    document.querySelectorAll('[data-view]').forEach(tab => {
      tab.addEventListener('click', () => switchView(tab.dataset.view));
    });
  }

  // -- Charts --------------------------------------------------------------
  function initCharts() {
    if (typeof Chart === 'undefined') return;
    const commonOpts = {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { labels: { color: '#c9d1d9', boxWidth: 12, boxHeight: 12 } },
        tooltip: { backgroundColor: '#081120', borderColor: '#1e304d', borderWidth: 1 }
      },
      scales: {
        x: { ticks: { color: '#8aa4c8' }, grid: { color: 'rgba(30,48,77,0.55)' } },
        y: { ticks: { color: '#8aa4c8' }, grid: { color: 'rgba(30,48,77,0.55)' } }
      }
    };
    perfChart = new Chart($('perfChart'), {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          { label: 'Loss', data: [], borderColor: '#f43f5e', backgroundColor: 'rgba(244,63,94,0.08)', tension: 0.3, pointRadius: 2 },
          { label: 'Accuracy', data: [], borderColor: '#34d399', tension: 0.3, pointRadius: 2 },
          { label: 'F1-Score', data: [], borderColor: '#22d3ee', tension: 0.3, pointRadius: 2 },
          { label: 'ROC-AUC', data: [], borderColor: '#a78bfa', borderDash: [5, 4], tension: 0.3, pointRadius: 2 }
        ]
      },
      options: commonOpts
    });
    epsChart = new Chart($('epsChart'), {
      type: 'line',
      data: {
        labels: [],
        datasets: [{
          label: 'Cumulative ε', data: [], borderColor: '#f59e0b',
          backgroundColor: 'rgba(245,158,11,0.12)', fill: true, tension: 0.3, pointRadius: 2
        }]
      },
      options: commonOpts
    });
  }

  // -- Benchmark panel -----------------------------------------------------
  async function refreshBenchmarks() {
    const meta = $('benchmark-meta');
    const table = $('benchmark-table');
    const plotWrap = $('benchmark-plot-wrap');
    const plot = $('benchmark-plot');
    try {
      const res = await fetch('/api/benchmarks');
      const data = await res.json();
      if (!data || data.available !== true) {
        meta.textContent = (data && (data.message || data.error)) ||
          'No benchmark artifacts yet. Run the benchmark script to populate this panel.';
        table.style.display = 'none';
        plotWrap.style.display = 'none';
        return;
      }

      const methods = data.methods || [];
      const metadata = data.metadata || {};
      const seeds = Array.isArray(metadata.seeds) ? metadata.seeds.join(', ') : 'n/a';
      meta.textContent =
        `${methods.length} methods · seeds [${seeds}] · ${metadata.num_rounds ?? '?'} rounds · directory: ${data.benchmark_dir || 'unknown'}`;

      $('benchmark-body').innerHTML = methods.map(m => `
        <tr>
          <td>${escapeHtml(m.label || m.key)}</td>
          <td>${fmtMeanStd(m.loss, m.loss_std, 4)}</td>
          <td>${fmtMeanStd(m.accuracy, m.accuracy_std, 4)}</td>
          <td>${fmtMeanStd(m.precision, m.precision_std, 4)}</td>
          <td>${fmtMeanStd(m.recall, m.recall_std, 4)}</td>
          <td>${fmtMeanStd(m.f1, m.f1_std, 4)}</td>
          <td>${fmtMeanStd(m.auc_roc, m.auc_roc_std, 4)}</td>
          <td>${fmtMeanStd(m.auprc, m.auprc_std, 4)}</td>
          <td>${fmtCount(m.tp, m.tp_std)}/${fmtCount(m.fp, m.fp_std)}/${fmtCount(m.tn, m.tn_std)}/${fmtCount(m.fn, m.fn_std)}</td>
          <td>${fmtMeanStd(m.cumulative_epsilon, m.cumulative_epsilon_std, 4)}</td>
        </tr>`).join('');
      table.style.display = '';

      const plotUrl = data.plots && data.plots['privacy_utility_tradeoff.png'];
      if (plotUrl) {
        plot.src = '/api/benchmarks/plot?name=' + encodeURIComponent('privacy_utility_tradeoff.png');
        plotWrap.style.display = 'block';
      } else {
        plotWrap.style.display = 'none';
      }
    } catch (e) {
      meta.textContent = 'Benchmark fetch error: ' + e;
      table.style.display = 'none';
      plotWrap.style.display = 'none';
    }
  }

  // -- Event log (safe textContent) ---------------------------------------
  function logEvent(message, tone = 'info') {
    const list = $('event-log');
    if (!list) return;
    const item = document.createElement('li');
    item.className = tone;
    const time = new Date().toLocaleTimeString([], {
      hour: '2-digit', minute: '2-digit', second: '2-digit'
    });
    item.textContent = `[${time}] ${message}`;
    list.prepend(item);
    while (list.children.length > 40) list.removeChild(list.lastChild);
  }

  // -- 3D consortium topology + light-beam particles ----------------------
  const TOPO = {
    hub: { x: 450, y: 235 },
    radiusX: 320,
    radiusY: 170,
    clients: [],
    statusById: new Map(),
    edges: new Map(),
    nodes: new Map(),
    signature: '',
    tileSignature: '',
    particles: [],
    raf: null
  };

  const STATUS_COLORS = {
    active: '#22d3ee',
    standby: '#64748b',
    dropped: '#f59e0b',
    recovering: '#f43f5e'
  };

  function statusColor(status) {
    return STATUS_COLORS[status] || STATUS_COLORS.standby;
  }

  function statusLabel(status) {
    return {
      active: 'online', standby: 'standby', dropped: 'dropped', recovering: 'recovering'
    }[status] || 'standby';
  }

  function makeSvg(tag, attrs = {}) {
    const element = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([key, value]) => {
      element.setAttribute(key, String(value));
    });
    return element;
  }

  function nodePosition(index, count) {
    const angle = (-Math.PI / 2) + (2 * Math.PI * index) / Math.max(count, 1);
    return {
      x: TOPO.hub.x + TOPO.radiusX * Math.cos(angle),
      y: TOPO.hub.y + TOPO.radiusY * Math.sin(angle)
    };
  }

  function buildTopologyClients(summary, session) {
    const active = Array.isArray(summary.active_client_ids) ? summary.active_client_ids.slice() : [];
    const dropped = Array.isArray(summary.dropped_client_ids) ? summary.dropped_client_ids.slice() : [];
    const ids = [...new Set([...active, ...dropped])];
    const expected = Number(summary.expected_clients || summary.registered_clients || 0);
    const recovery = !!(session && session.secagg_recovery);
    const target = ids.length ? Math.max(ids.length, expected) : Math.max(expected, 3);

    for (let index = 0; index < 26 && ids.length < target; index += 1) {
      const candidate = `bank_${String.fromCharCode(65 + index)}`;
      if (!ids.includes(candidate)) ids.push(candidate);
    }

    return ids.map(id => ({
      id,
      status: dropped.includes(id)
        ? (recovery ? 'recovering' : 'dropped')
        : active.includes(id) ? 'active' : 'standby'
    }));
  }

  function renderClientTiles(clients) {
    const host = $('client-tiles');
    if (!host) return;
    const signature = clients.map(c => `${c.id}:${c.status}`).join('|');
    if (signature === TOPO.tileSignature) return;
    TOPO.tileSignature = signature;

    if (!clients.length) {
      host.innerHTML = '';
      return;
    }

    host.innerHTML = clients.map(c => {
      const alert = c.status === 'dropped' || c.status === 'recovering';
      const detail = c.status === 'active'
        ? 'Masked update path is live'
        : c.status === 'recovering'
          ? 'SecAgg recovery share requested'
          : c.status === 'dropped'
            ? 'Missed the round deadline'
            : 'Waiting for round activity';
      return `
        <div class="tile${alert ? ' tile-alert' : ''}" tabindex="0">
          <div class="tile-top">
            <span class="tile-dot" style="background:${statusColor(c.status)};color:${statusColor(c.status)}"></span>
            <strong>${escapeHtml(c.id)}</strong>
          </div>
          <div class="tile-state">${escapeHtml(statusLabel(c.status))}</div>
          <div class="tile-meta">${escapeHtml(detail)}</div>
        </div>`;
    }).join('');
  }

  function rebuildTopology(clients) {
    const edgeLayer = $('topology-edges');
    const nodeLayer = $('topology-nodes');
    edgeLayer.replaceChildren();
    nodeLayer.replaceChildren();
    TOPO.edges.clear();
    TOPO.nodes.clear();

    clients.forEach((client, index) => {
      const position = nodePosition(index, clients.length);
      const dx = TOPO.hub.x - position.x;
      const dy = TOPO.hub.y - position.y;
      const distance = Math.hypot(dx, dy) || 1;
      const bend = 28;
      const controlX = (position.x + TOPO.hub.x) / 2 + (-dy / distance) * bend;
      const controlY = (position.y + TOPO.hub.y) / 2 + (dx / distance) * bend;
      const color = statusColor(client.status);

      const path = makeSvg('path', {
        class: 'edge',
        d: `M ${position.x.toFixed(1)} ${position.y.toFixed(1)} Q ${controlX.toFixed(1)} ${controlY.toFixed(1)} ${TOPO.hub.x} ${TOPO.hub.y}`
      });
      edgeLayer.appendChild(path);
      TOPO.edges.set(client.id, path);

      const group = makeSvg('g', {
        class: 'node', tabindex: '0', role: 'button',
        'aria-label': `Bank ${client.id}`
      });
      const halo = makeSvg('circle', {
        class: 'node-halo', cx: position.x, cy: position.y, r: 44, fill: color
      });
      const core = makeSvg('circle', {
        class: 'node-core', cx: position.x, cy: position.y, r: 26,
        fill: '#0b1324', stroke: color, 'stroke-width': 1.7
      });
      const inner = makeSvg('circle', {
        class: 'node-inner', cx: position.x, cy: position.y, r: 10,
        fill: color, opacity: 0.9, filter: 'url(#beamGlow)'
      });
      const label = makeSvg('text', {
        class: 'node-label', x: position.x, y: position.y + 48, 'text-anchor': 'middle'
      });
      label.textContent = client.id;
      const sub = makeSvg('text', {
        class: 'node-sub', x: position.x, y: position.y + 64, 'text-anchor': 'middle'
      });
      sub.textContent = statusLabel(client.status);

      group.append(halo, core, inner, label, sub);
      group.addEventListener('click', () => pulseDirection([client.id], 'upload'));
      group.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          pulseDirection([client.id], 'upload');
        }
      });
      nodeLayer.appendChild(group);
      TOPO.nodes.set(client.id, group);
    });

    TOPO.signature = clients.map(c => c.id).join('|');
  }

  function updateTopologyNodes(clients) {
    clients.forEach(client => {
      const group = TOPO.nodes.get(client.id);
      if (!group) return;
      const color = statusColor(client.status);
      const halo = group.querySelector('.node-halo');
      const core = group.querySelector('.node-core');
      const inner = group.querySelector('.node-inner');
      const sub = group.querySelector('.node-sub');
      if (halo) halo.setAttribute('fill', color);
      if (core) core.setAttribute('stroke', color);
      if (inner) inner.setAttribute('fill', color);
      if (sub) sub.textContent = statusLabel(client.status);
      group.classList.toggle('is-dropped', client.status === 'dropped' || client.status === 'recovering');
      group.classList.toggle('is-active', client.status === 'active');
    });
  }

  function renderTopology(clients) {
    TOPO.clients = clients;
    TOPO.statusById = new Map(clients.map(client => [client.id, client.status]));
    const signature = clients.map(client => client.id).join('|');
    if (signature !== TOPO.signature) rebuildTopology(clients);
    updateTopologyNodes(clients);
    renderClientTiles(clients);
  }

  function spawnBeamParticle(path, direction, color, delay, duration, radius) {
    if (!path || REDUCED_MOTION) return;
    const total = path.getTotalLength();
    if (!total) return;
    const particle = makeSvg('circle', {
      r: radius, fill: color, filter: 'url(#beamGlow)', opacity: 0
    });
    $('topology-particles').appendChild(particle);
    TOPO.particles.push({
      path, total, direction, circle: particle,
      start: performance.now() + delay,
      duration, done: false
    });
    ensureParticleLoop();
  }

  function ensureParticleLoop() {
    if (TOPO.raf != null) return;
    const step = (now) => {
      TOPO.particles.forEach(particle => {
        if (particle.done) return;
        if (now < particle.start) return;
        const progress = Math.min(1, (now - particle.start) / particle.duration);
        const eased = progress < 0.5
          ? 2 * progress * progress
          : -1 + (4 - 2 * progress) * progress;
        const position = particle.direction === 'upload' ? eased : 1 - eased;
        const point = particle.path.getPointAtLength(particle.total * position);
        particle.circle.setAttribute('cx', point.x.toFixed(1));
        particle.circle.setAttribute('cy', point.y.toFixed(1));
        particle.circle.setAttribute('opacity',
          (Math.sin(Math.PI * progress) * 0.9 + 0.08).toFixed(2));
        if (progress >= 1) {
          particle.circle.remove();
          particle.done = true;
        }
      });
      TOPO.particles = TOPO.particles.filter(particle => !particle.done);
      if (TOPO.particles.length) {
        TOPO.raf = requestAnimationFrame(step);
      } else {
        TOPO.raf = null;
      }
    };
    TOPO.raf = requestAnimationFrame(step);
  }

  function pulseDirection(ids, direction, options = {}) {
    const requested = (Array.isArray(ids) ? ids : []).filter(id => TOPO.edges.has(id));
    const targets = requested.length ? requested : TOPO.clients.map(client => client.id);
    const color = options.color || (direction === 'upload' ? '#22d3ee' : '#34d399');

    targets.forEach((id, index) => {
      const path = TOPO.edges.get(id);
      if (!path) return;
      path.classList.remove('beam-upload', 'beam-download', 'beam-alert');
      path.classList.add(direction === 'upload' ? 'beam-upload' : 'beam-download');
      const status = TOPO.statusById.get(id) || 'standby';
      if (options.alert || status === 'dropped' || status === 'recovering') {
        path.classList.add('beam-alert');
      }

      const node = TOPO.nodes.get(id);
      if (node) {
        const nodeClass = direction === 'upload' ? 'node-send' : 'node-receive';
        node.classList.add(nodeClass);
        window.setTimeout(() => node.classList.remove(nodeClass), 1100);
      }

      window.setTimeout(() => {
        path.classList.remove('beam-upload', 'beam-download', 'beam-alert');
      }, 1150);

      for (let particle = 0; particle < 4; particle += 1) {
        spawnBeamParticle(
          path, direction, color,
          index * 55 + particle * 85,
          900 + particle * 40,
          particle === 0 ? 4 : 2.5
        );
      }
    });

    logEvent(
      `${direction === 'upload' ? 'Client → server' : 'Server → client'} light pulse · ${targets.length} bank${targets.length === 1 ? '' : 's'}`,
      options.tone || (direction === 'upload' ? 'cyan' : 'teal')
    );
  }

  function simulateBeams() {
    const ids = TOPO.clients.map(client => client.id);
    pulseDirection(ids, 'upload', { tone: 'cyan' });
    window.setTimeout(() => pulseDirection(ids, 'broadcast', { tone: 'teal' }), 900);
    logEvent('Manual simulation triggered: upload + broadcast beams', 'amber');
  }

  // -- Automatic beam triggers from live polling --------------------------
  const beamMemory = {
    initialized: false, round: 0, responded: 0, dropped: 0,
    recoveryKey: null, recoveryActive: false
  };

  function autoBeamFromTelemetry(summary, session, clients) {
    const round = Number(summary.current_round || 0);
    const responded = Number(summary.responded_this_round || 0);
    const droppedCount = Number(summary.dropped_clients || 0);
    const recovery = session && session.secagg_recovery;
    const recoveryKey = recovery
      ? `${recovery.round}:${(recovery.dropped || []).join(',')}`
      : null;
    const activeIds = clients.filter(c => c.status === 'active').map(c => c.id);
    const droppedIds = clients
      .filter(c => c.status === 'dropped' || c.status === 'recovering')
      .map(c => c.id);
    const allIds = clients.map(c => c.id);

    if (!beamMemory.initialized) {
      beamMemory.initialized = true;
      window.setTimeout(() => pulseDirection(allIds, 'broadcast'), 350);
    } else {
      if (round > beamMemory.round) {
        pulseDirection(activeIds.length ? activeIds : allIds, 'broadcast', { tone: 'teal' });
        logEvent(`Round ${round} complete — global weights broadcast`, 'teal');
      } else if (responded > beamMemory.responded) {
        pulseDirection(activeIds.length ? activeIds : allIds, 'upload', { tone: 'cyan' });
        logEvent('Masked bank update received', 'cyan');
      }
      if (droppedCount > beamMemory.dropped && droppedIds.length) {
        pulseDirection(droppedIds, 'upload', {
          color: '#f59e0b', alert: true, tone: 'amber'
        });
        logEvent('Bank dropout detected — SecAgg recovery may be required', 'amber');
      }
    }

    if (recoveryKey && recoveryKey !== beamMemory.recoveryKey) {
      pulseDirection(recovery.active || activeIds, 'upload', {
        color: '#f43f5e', alert: true, tone: 'red'
      });
      pulseDirection(recovery.dropped || droppedIds, 'broadcast', {
        color: '#f59e0b', alert: true, tone: 'amber'
      });
      logEvent('SecAgg recovery shares exchanged', 'amber');
    } else if (!recovery && beamMemory.recoveryActive && activeIds.length) {
      pulseDirection(activeIds, 'broadcast', { color: '#34d399', tone: 'teal' });
      logEvent('SecAgg recovery complete — round resumed', 'teal');
    }

    beamMemory.round = round;
    beamMemory.responded = responded;
    beamMemory.dropped = droppedCount;
    beamMemory.recoveryKey = recoveryKey;
    beamMemory.recoveryActive = !!recovery;
  }

  // -- Live telemetry ------------------------------------------------------
  function setBar(id, percent, label) {
    const fill = $(id);
    if (fill) fill.style.width = `${Math.max(0, Math.min(100, percent))}%`;
    const text = $(`${id}-label`);
    if (text) text.textContent = label;
  }

  async function refresh() {
    try {
      const res = await fetch('/api/telemetry');
      const data = await res.json();
      const s = data.summary || {};
      const session = data.session || {};
      const rounds = (data.rounds && data.rounds.rounds) || [];
      const clients = (data.clients && data.clients.clients) || [];

      if (s.error) {
        document.getElementById('session-meta').textContent = 'Orchestrator offline: ' + s.error;
        return;
      }

      const status = ['running', 'completed', 'failed', 'idle'].includes(s.status) ? s.status : 'idle';
      const round = Number(s.current_round || 0);
      const total = Number(s.total_rounds || 0);
      const eps = Number(s.cumulative_epsilon || 0);
      const maxEps = Number(s.max_epsilon || 10.0);
      const epsPct = Math.max(0, Math.min(100, (eps / maxEps) * 100));
      const active = Array.isArray(s.active_client_ids) ? s.active_client_ids : [];
      const dropped = Array.isArray(s.dropped_client_ids) ? s.dropped_client_ids : [];
      const expected = Number(s.expected_clients || s.registered_clients || active.length + dropped.length);
      const quorum = Number(s.quorum_size || 2);
      const responded = Number(s.responded_this_round || 0);
      const latest = s.latest_metrics || {};
      const latestAuprc = s.latest_auprc ?? latest.auprc;
      const latestAuc = s.latest_auc_roc ?? latest.auc_roc
        ?? (rounds.length ? rounds[rounds.length - 1].auc_roc : null);

      const badge = document.getElementById('m-status');
      badge.textContent = status;
      badge.className = 'badge status-' + status;
      $('top-round').textContent = `${round}/${total}`;
      $('top-eps').textContent = eps.toFixed(4);
      $('top-clients').textContent = String(active.length);
      $('top-checkpoint').textContent = s.latest_checkpoint || 'none';

      $('kpi-clients').textContent = `${active.length} / ${expected || '—'}`;
      $('kpi-quorum').textContent =
        `Quorum ${quorum} · ${responded} responded this round · ${dropped.length} dropped`;
      $('kpi-eps').textContent = eps.toFixed(4);
      $('kpi-eps-hint').textContent =
        `${epsPct.toFixed(1)}% of budget ε_max=${maxEps} · δ=${Number(s.delta || 1e-5).toExponential(1)}`;
      $('kpi-auprc').textContent = fmtNumber(latestAuprc, 4, '—');
      $('kpi-auprc-hint').textContent = latestAuprc == null
        ? 'Available after the first round completes.'
        : 'Latest round · closer to 1.0 is better for imbalanced fraud data.';
      $('kpi-auc').textContent = fmtNumber(latestAuc, 4, '—');
      $('kpi-auc-hint').textContent = latestAuc == null
        ? 'Available after the first round completes.'
        : 'ROC-AUC · 1.0 is perfect, 0.5 is random ranking.';

      setBar('bar-eps', epsPct, `${epsPct.toFixed(1)}% of ε budget used`);
      setBar('bar-quorum', quorum > 0 ? Math.min(100, (responded / quorum) * 100) : 0,
        `${responded} of ${quorum} quorum responses`);
      setBar('bar-round', total > 0 ? Math.min(100, (round / total) * 100) : 0,
        `Round ${round} of ${total}`);
      setBar('bar-active', expected > 0 ? Math.min(100, (active.length / expected) * 100) : 0,
        `${active.length} of ${expected} banks online`);

      document.getElementById('session-meta').textContent =
        `Session ${s.session_id ?? 'none'} · ${s.session_name ?? 'default'} · ` +
        `Active [${active.join(', ') || '—'}] · Dropped [${dropped.join(', ') || '—'}]`;
      $('latest-checkpoint').textContent = s.latest_checkpoint || 'No checkpoint saved yet.';

      $('rounds-body').innerHTML = rounds.slice().reverse().slice(0, 30).map(r => `
        <tr>
          <td>${escapeHtml(r.round)}</td>
          <td>${fmtNumber(r.loss)}</td>
          <td>${fmtNumber(r.accuracy)}</td>
          <td>${fmtNumber(r.f1)}</td>
          <td>${fmtNumber(r.precision)}</td>
          <td>${fmtNumber(r.recall)}</td>
          <td>${fmtNumber(r.auc_roc)}</td>
          <td>${escapeHtml(r.clients)}</td>
          <td>${fmtNumber(r.cumulative_epsilon)}</td>
          <td>${fmtNumber(r.duration_s, 1)}s</td>
        </tr>`).join('');

      $('shards-body').innerHTML = (s.non_iid_partitions || []).map(sh => `
        <tr>
          <td>Shard ${escapeHtml(sh.client_id)}</td>
          <td>${escapeHtml(sh.total_samples)}</td>
          <td>${escapeHtml(sh.legit)}</td>
          <td>${escapeHtml(sh.fraud)}</td>
          <td>${(Number(sh.fraud_ratio) * 100).toFixed(2)}%</td>
        </tr>`).join('');

      $('clients-body').innerHTML = clients.slice().reverse().slice(0, 30).map(c => `
        <tr>
          <td>${escapeHtml(c.client_id)}</td>
          <td>${escapeHtml(c.round)}</td>
          <td>${escapeHtml(c.n_samples)}</td>
          <td>${c.local_loss != null ? fmtNumber(c.local_loss) : '-'}</td>
          <td>${c.local_accuracy != null ? fmtNumber(c.local_accuracy) : '-'}</td>
          <td>${c.epsilon_spent != null ? fmtNumber(c.epsilon_spent) : '0.0000'}</td>
        </tr>`).join('');

      $('checkpoints-body').innerHTML = rounds
        .filter(r => r.checkpoint_path)
        .slice()
        .reverse()
        .slice(0, 30)
        .map(r => `
          <tr>
            <td>${escapeHtml(r.round)}</td>
            <td>${escapeHtml(r.checkpoint_path)}</td>
            <td>${fmtNumber(r.duration_s, 1)}s</td>
          </tr>`).join('');

      if (perfChart && epsChart) {
        const labels = rounds.map(r => 'R' + r.round);
        perfChart.data.labels = labels;
        perfChart.data.datasets[0].data = rounds.map(r => r.loss);
        perfChart.data.datasets[1].data = rounds.map(r => r.accuracy);
        perfChart.data.datasets[2].data = rounds.map(r => r.f1);
        perfChart.data.datasets[3].data = rounds.map(r => r.auc_roc);
        perfChart.update('none');

        epsChart.data.labels = labels;
        epsChart.data.datasets[0].data = rounds.map(r => r.cumulative_epsilon);
        epsChart.update('none');
      }

      const topoClients = buildTopologyClients(s, session);
      renderTopology(topoClients);
      autoBeamFromTelemetry(s, session, topoClients);
    } catch (e) {
      document.getElementById('session-meta').textContent = 'Dashboard fetch error: ' + e;
    }
  }

  // -- Bootstrap -----------------------------------------------------------
  initViewTabs();
  initCharts();
  logEvent('Dashboard connected — polling every 3 seconds', 'teal');
  const simulateButton = $('beam-simulate');
  if (simulateButton) simulateButton.addEventListener('click', simulateBeams);
  renderTopology(buildTopologyClients({}, {}));
  refresh();
  refreshBenchmarks();
  setInterval(refresh, 3000);
  setInterval(refreshBenchmarks, 15000);
</script>
</body>
</html>
"""
