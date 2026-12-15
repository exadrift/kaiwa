# Builds the static Svelte/Vite bundle, then serves it with nginx.
FROM node:22-alpine AS build

WORKDIR /app

# Install dependencies from the lockfile first (cached across source changes).
COPY package.json package-lock.json ./
RUN npm ci

COPY . .

# The backend URL is baked into the bundle at build time. Pass the public
# URL of the backend; when unset the app falls back to http://localhost:7860:
#   docker build --build-arg VITE_BACKEND_URL=https://backend.example.com .
ARG VITE_BACKEND_URL
ENV VITE_BACKEND_URL=$VITE_BACKEND_URL

RUN npm run build

# Serve the static bundle with nginx.
FROM nginx:alpine

COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 80