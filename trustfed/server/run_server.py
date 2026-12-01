"""
Server entrypoint — start the TrustFed FastAPI orchestrator with Uvicorn.

Usage
-----
    python -m trustfed.server.run_server
    python -m trustfed.server.run_server --with-dashboard
    python -m trustfed.server.run_server --port 8011 --dashboard-port 8091

The orchestrator serves the REST API only.  The browser dashboard is a separate
process (default http://127.0.0.1:8080):

    python -m dashboard.monitor

Use ``--with-dashboard`` to launch both from one command.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import uvicorn
from trustfed.config import SERVER_CONFIG


def build_parser() -> argparse.ArgumentParser:
    """Build the orchestrator CLI parser."""
    parser = argparse.ArgumentParser(description="Run the TrustFed orchestrator.")
    parser.add_argument(
        "--host", default=SERVER_CONFIG.host,
        help=f"Orchestrator bind host (default: {SERVER_CONFIG.host})",
    )
    parser.add_argument(
        "--port", type=int, default=SERVER_CONFIG.port,
        help=f"Orchestrator port (default: {SERVER_CONFIG.port})",
    )
    parser.add_argument(
        "--reload", action="store_true", default=SERVER_CONFIG.reload,
        help="Reload the orchestrator on code changes (dev mode)",
    )
    parser.add_argument(
        "--with-dashboard", action="store_true",
        help="Also launch the web dashboard in a child process",
    )
    parser.add_argument(
        "--dashboard-host", default="127.0.0.1",
        help="Dashboard bind host when using --with-dashboard (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--dashboard-port", type=int, default=8080,
        help="Dashboard port when using --with-dashboard (default: 8080)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    orchestrator_url = f"http://{display_host}:{args.port}"
    dashboard_url = f"http://{args.dashboard_host}:{args.dashboard_port}"

    print(f"TrustFed orchestrator API: {orchestrator_url}")
    print(f"TrustFed web dashboard:    {dashboard_url}")

    dashboard_proc: subprocess.Popen | None = None
    if args.with_dashboard:
        # The dashboard proxies the orchestrator, so point it at this instance.
        env = os.environ.copy()
        env["SERVER_HOST"] = (
            "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
        )
        env["SERVER_PORT"] = str(args.port)
        dashboard_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "dashboard.monitor",
                "--host",
                args.dashboard_host,
                "--web-port",
                str(args.dashboard_port),
            ],
            env=env,
        )
        print(f"Launched dashboard child process (pid {dashboard_proc.pid}).")
    else:
        print("Start the dashboard in a second terminal:")
        print(
            f"  python -m dashboard.monitor --host {args.dashboard_host} "
            f"--web-port {args.dashboard_port}"
        )

    try:
        uvicorn.run(
            "trustfed.server.orchestrator:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            log_level="info",
        )
    finally:
        if dashboard_proc is not None:
            dashboard_proc.terminate()
            try:
                dashboard_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                dashboard_proc.kill()


if __name__ == "__main__":
    main()
