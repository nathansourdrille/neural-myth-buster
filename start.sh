#!/usr/bin/env bash
# start.sh — Launch the Neural Myth Buster backend + desktop frontend.
#
# Usage:
#   chmod +x start.sh
#   ./start.sh

set -e

PORT=${PORT:-8000}
BACKEND_CMD="python -m uvicorn src.backend.main:app --reload --port $PORT"
#FRONTEND_CMD="python -m src.interface.desktop_app"
WEB_URL="http://localhost:$PORT/"

echo " Starting backend on port $PORT ..."
$BACKEND_CMD &
BACKEND_PID=$!

# Clean up the backend process when this script exits
cleanup() {
    echo ""
    echo " Shutting down backend (PID $BACKEND_PID) ..."
    kill "$BACKEND_PID" 2>/dev/null || true
    wait "$BACKEND_PID" 2>/dev/null || true
    echo "Done."
}
trap cleanup EXIT

# Wait for the backend to be ready
echo " Waiting for backend to be ready ..."
for i in $(seq 1 30); do
    if curl -sf "http://localhost:$PORT/" > /dev/null 2>&1; then
        echo "✅ Backend is up!"
        break
    fi
    sleep 0.5
done

# Open the web frontend in the default browser
echo "Opening web app at $WEB_URL ..."
if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$WEB_URL" >/dev/null 2>&1 || true
elif command -v open >/dev/null 2>&1; then
    open "$WEB_URL" >/dev/null 2>&1 || true
else
    echo "Could not auto-open browser. Open this URL manually: $WEB_URL"
fi

echo "Press Ctrl+C to stop the server. "
wait $BACKEND_PID
# Launch the desktop frontend (blocks until the window is closed)
#echo "Launching desktop#$FRONTEND_CMD

