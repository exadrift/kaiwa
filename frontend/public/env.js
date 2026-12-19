// Runtime configuration for the app bundle, loaded by index.html before it.
//
// In the Docker image this file is regenerated at container startup from the
// BACKEND_URL environment variable (docker-entrypoint.d/10-runtime-config.sh);
// this checked-in copy is what the Vite dev server (and any static host
// without the entrypoint script) serves.
window.__KAIWA_CONFIG__ = { backendUrl: 'http://localhost:7860' };