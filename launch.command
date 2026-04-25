#!/bin/bash
# Double-click in Finder to launch the Marble Track Generator web UI.
# macOS runs .command files in Terminal. Closing the Terminal window quits the server.
# The browser is opened automatically to the local server URL.

set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    echo "No .venv found in $(pwd). First time setup:"
    echo "  /usr/local/bin/python3.13 -m venv .venv"
    echo "  .venv/bin/pip install -e ."
    echo "  .venv/bin/pip install -r requirements.txt"
    read -n 1 -s -r -p "Press any key to close"
    exit 1
fi

exec ./.venv/bin/python -m marble_track.web.app
