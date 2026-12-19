# Builds the static Svelte/Vite bundle, then serves it with nginx.
FROM node:22-alpine AS build

WORKDIR /app

# Install dependencies from the lockfile first (cached across source changes).
COPY package.json package-lock.json ./
RUN npm ci

COPY . .

RUN npm run build

# Serve the static bundle with nginx.
FROM nginx:alpine

COPY --from=build /app/dist /usr/share/nginx/html

# Runtime configuration: the nginx entrypoint runs the scripts in
# /docker-entrypoint.d before starting nginx. 10-runtime-config.sh
# regenerates /usr/share/nginx/html/env.js (loaded by index.html before the
# bundle) from the container environment — BACKEND_URL is the public address
# browsers use to reach the backend (default http://localhost:7860):
#   docker run -e BACKEND_URL=https://backend.example.com -p 8080:80 <image>
COPY docker-entrypoint.d/ /docker-entrypoint.d/

EXPOSE 80