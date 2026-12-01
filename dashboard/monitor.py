"""
TrustFed live CLI and web monitoring dashboard.

Polls the orchestrator's REST API and renders:
  - Web mode     : Dark command-center UI with switchable Overview,
                   Consortium & Privacy, Benchmarks, and Logs & Checkpoints
                   views; 3D hover cards; Chart.js curves; an interactive
                   multi-bank SVG topology with send/receive light-beam
                   animations; and JSON/CSV report downloads.
  - Terminal mode: Rich auto-refreshing metrics table + ASCII loss curve.

Usage
-----
    python -m dashboard.monitor                 # web dashboard on 127.0.0.1:8080
    python -m dashboard.monitor --cli           # terminal dashboard
    python -m dashboard.monitor --web-port 8091 # custom web port
    python -m dashboard.monitor --host 0.0.0.0  # expose on the LAN

The orchestrator must be running first (default http://127.0.0.1:8000):
    python -m trustfed.server.run_server
"""
from __future__ import annotations

import argparse
import os
import sys
import time

try:
    import requests
    from rich.console import Console
    from rich.layout import Layout
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich import box
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from trustfed.config import DP_CONFIG, SERVER_CONFIG
from dashboard.web_ui import WEB_HTML  # noqa: F401  (re-exported for callers/tests)

BASE_URL = f"http://{SERVER_CONFIG.host}:{SERVER_CONFIG.port}"
DEFAULT_WEB_HOST = "127.0.0.1"
DEFAULT_WEB_PORT = 8080
HEADERS = {"X-API-Key": SERVER_CONFIG.api_secret}


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

def _get(path: str) -> dict:
    try:
        resp = requests.get(BASE_URL + path, headers=HEADERS, timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        return {"error": str(exc)}


def _get_raw(path: str) -> tuple[bytes, str, int]:
    try:
        resp = requests.get(BASE_URL + path, headers=HEADERS, timeout=10)
        return resp.content, resp.headers.get("content-type", "application/octet-stream"), resp.status_code
    except Exception as exc:
        return str(exc).encode("utf-8"), "text/plain", 502


# ---------------------------------------------------------------------------
# Rich terminal dashboard
# ---------------------------------------------------------------------------

def _build_header(summary: dict) -> Panel:
    status = summary.get("status", "idle")
    status_color = {
        "running": "green",
        "completed": "blue",
        "failed": "red",
        "idle": "yellow",
    }.get(status, "white")

    text = Text()
    text.append("TrustFed  ", style="bold cyan")
    text.append("Privacy-Preserving Federated Learning\n", style="dim")
    text.append(f"Session: {summary.get('session_id') or 'N/A'} ({summary.get('session_name', '-')})  ", style="bold")
    text.append(f"Round: {summary.get('current_round', 0)}/{summary.get('total_rounds', 0)}  ")
    text.append(f"Status: {status}", style=f"bold {status_color}")
    text.append(
        f"\nClients: {summary.get('registered_clients', 0)} active, "
        f"{summary.get('dropped_clients', 0)} dropped, "
        f"{summary.get('responded_this_round', 0)} responded this round"
    )
    eps = summary.get("cumulative_epsilon", 0.0)
    max_eps = summary.get("max_epsilon", DP_CONFIG.max_epsilon) or DP_CONFIG.max_epsilon
    eps_pct = eps / max_eps * 100
    text.append(f"\nCumulative ε = {eps:.4f}  δ = {summary.get('delta', DP_CONFIG.delta):.1e}  ")
    text.append(f"Budget used: {eps_pct:.1f}%", style="bold red" if eps_pct > 80 else "")
    return Panel(text, title="[bold]TrustFed Dashboard[/bold]", border_style="cyan")


def _build_metrics_table(rounds: list[dict]) -> Panel:
    table = Table(box=box.SIMPLE_HEAVY, expand=True)
    table.add_column("Round", style="bold", justify="right")
    table.add_column("Loss", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("AUC-ROC", justify="right")
    table.add_column("Clients", justify="right")
    table.add_column("ε (cumul.)", justify="right")
    table.add_column("Duration(s)", justify="right")

    for r in rounds[-15:]:
        table.add_row(
            str(r.get("round", "")),
            f"{r.get('loss', 0.0):.4f}",
            f"{r.get('accuracy', 0.0):.4f}",
            f"{r.get('f1', 0.0):.4f}",
            f"{r.get('precision', 0.0):.4f}",
            f"{r.get('recall', 0.0):.4f}",
            f"{r.get('auc_roc', 0.0):.4f}",
            str(r.get("clients", "")),
            f"{r.get('cumulative_epsilon', 0.0):.4f}",
            f"{r.get('duration_s', 0.0):.1f}",
        )
    return Panel(table, title="[bold]Round Metrics[/bold]", border_style="green")


def _build_ascii_loss_chart(rounds: list[dict]) -> Panel:
    if not rounds:
        return Panel("No data yet…", title="Loss Curve")
    losses = [r.get("loss", 0.0) for r in rounds]
    max_loss = max(losses) or 1.0
    height = 8
    width = min(len(losses), 50)
    chart_rows = []
    for row in range(height, 0, -1):
        threshold = max_loss * row / height
        line = "".join("█" if loss >= threshold else " " for loss in losses[-width:])
        chart_rows.append(f"{threshold:5.3f} │{line}")
    chart_rows.append("      └" + "─" * width)
    chart_rows.append("       Round →")
    return Panel("\n".join(chart_rows), title="[bold]Loss Curve[/bold]", border_style="yellow")


def run_terminal_dashboard(interval: int = 3) -> None:
    """Live refreshing terminal dashboard using Rich."""
    if not RICH_AVAILABLE:
        print("Install 'rich' and 'requests': pip install rich requests")
        sys.exit(1)

    console = Console()
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=9),
        Layout(name="metrics"),
        Layout(name="chart", size=12),
    )

    with Live(layout, refresh_per_second=1, console=console, screen=True):
        while True:
            summary = _get("/metrics/summary")
            rounds = _get("/metrics/rounds").get("rounds", [])

            layout["header"].update(_build_header(summary))
            layout["metrics"].update(_build_metrics_table(rounds))
            layout["chart"].update(_build_ascii_loss_chart(rounds))

            if summary.get("status") == "completed":
                time.sleep(interval)
                break
            time.sleep(interval)

    console.print("[bold green]Training session completed![/bold green]")


# ---------------------------------------------------------------------------
# Web Dashboard (FastAPI + Chart.js + JSON/CSV Export)
# ---------------------------------------------------------------------------

def create_dashboard_app():
    """
    Build the FastAPI dashboard app without starting a server.

    Kept separate from :func:`run_web_dashboard` so tests can exercise the
    routes through ``TestClient`` and so embedders can mount the app.
    """
    try:
        from fastapi import FastAPI
        from fastapi.responses import HTMLResponse, JSONResponse, Response
    except ImportError:
        print("Install FastAPI and Uvicorn: pip install fastapi uvicorn")
        sys.exit(1)

    dash_app = FastAPI(title="TrustFed Monitor")

    @dash_app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return WEB_HTML

    @dash_app.get("/api/telemetry")
    def telemetry() -> JSONResponse:
        return JSONResponse({
            "summary": _get("/metrics/summary"),
            "session": _get("/session/status"),
            "rounds": _get("/metrics/rounds"),
            "clients": _get("/metrics/clients"),
        })

    _benchmark_plots = {"privacy_utility_tradeoff.png", "accuracy_f1_rounds.png"}

    @dash_app.get("/api/benchmarks")
    def benchmarks() -> JSONResponse:
        """Proxy the orchestrator's read-only benchmark summary."""
        return JSONResponse(_get("/benchmarks/latest"))

    @dash_app.get("/api/benchmarks/plot")
    def benchmark_plot(name: str = "privacy_utility_tradeoff.png") -> Response:
        """Proxy an allow-listed benchmark PNG (auth is added server-side)."""
        safe_name = name if name in _benchmark_plots else "privacy_utility_tradeoff.png"
        content, ctype, code = _get_raw(f"/benchmarks/plot/{safe_name}")
        if code >= 400:
            return Response(status_code=code)
        return Response(
            content=content,
            media_type=ctype,
            status_code=code,
            headers={"Cache-Control": "no-store"},
        )

    @dash_app.get("/export/{fmt}")
    def export_report(fmt: str) -> Response:
        fmt_clean = "csv" if fmt == "csv" else "json"
        content, ctype, code = _get_raw(f"/metrics/export?format={fmt_clean}")
        return Response(
            content=content,
            media_type=ctype,
            status_code=code,
            headers={"Content-Disposition": f"attachment; filename=trustfed_report.{fmt_clean}"},
        )

    return dash_app


def run_web_dashboard(
    port: int = DEFAULT_WEB_PORT, host: str = DEFAULT_WEB_HOST
) -> None:
    """Serve the interactive TrustFed web dashboard on ``host:port``."""
    try:
        import uvicorn
    except ImportError:
        print("Install FastAPI and Uvicorn: pip install fastapi uvicorn")
        sys.exit(1)

    dash_app = create_dashboard_app()
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    print(f"Starting TrustFed web dashboard on http://{display_host}:{port}")
    print(f"Orchestrator API expected at {BASE_URL}")
    print("Open the dashboard URL in your browser; press Ctrl+C to stop.")
    uvicorn.run(dash_app, host=host, port=port, log_level="warning")


def build_parser() -> argparse.ArgumentParser:
    """Build the dashboard CLI parser (web mode is the default)."""
    parser = argparse.ArgumentParser(description="TrustFed Monitoring Dashboard")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--web", dest="mode", action="store_const", const="web",
        help="Launch the web dashboard (default)",
    )
    mode.add_argument(
        "--cli", dest="mode", action="store_const", const="cli",
        help="Launch the terminal dashboard instead of the web UI",
    )
    parser.set_defaults(mode="web")
    parser.add_argument(
        "--host", default=DEFAULT_WEB_HOST,
        help=f"Web dashboard bind host (default: {DEFAULT_WEB_HOST})",
    )
    parser.add_argument(
        "--web-port", type=int, default=DEFAULT_WEB_PORT,
        help=f"Web dashboard port (default: {DEFAULT_WEB_PORT})",
    )
    parser.add_argument(
        "--interval", type=int, default=3,
        help="CLI refresh interval in seconds (default: 3)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.mode == "cli":
        run_terminal_dashboard(interval=args.interval)
    else:
        run_web_dashboard(host=args.host, port=args.web_port)


if __name__ == "__main__":
    main()
