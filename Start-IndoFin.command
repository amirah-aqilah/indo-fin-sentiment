#!/bin/bash
# Double-click in Finder to launch the local dashboard.
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export GRADIO_ANALYTICS_ENABLED=False
if [ ! -x .venv/bin/python ]; then
    export PATH="$HOME/.local/bin:$PATH"
    uv sync
fi
exec .venv/bin/python - <<'PY'
import socket
import webbrowser

import uvicorn

from indofin.app import build_app

app = build_app()


class DashboardServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            print(f"IndoFin is ready at {url}", flush=True)
            webbrowser.open(url)


with socket.socket() as listener:
    try:
        listener.bind(("127.0.0.1", 7860))
    except OSError:
        # Another terminal might still be serving the previous dashboard.
        listener.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{listener.getsockname()[1]}/"
    DashboardServer(uvicorn.Config(app)).run(sockets=[listener])
PY
