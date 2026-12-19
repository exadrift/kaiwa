#!/bin/sh
# Regenerate the app's runtime configuration — /usr/share/nginx/html/env.js,
# loaded by index.html before the bundle — from the container environment.
#
#   BACKEND_URL  public address browsers use to reach the backend's signaling
#                and WebRTC endpoints (default: http://localhost:7860)
#
# Run by the nginx image's entrypoint (/docker-entrypoint.d/*.sh) before
# nginx starts.
: "${BACKEND_URL:=http://localhost:7860}"
cat > /usr/share/nginx/html/env.js <<EOF
window.__KAIWA_CONFIG__ = { backendUrl: "${BACKEND_URL}" };
EOF