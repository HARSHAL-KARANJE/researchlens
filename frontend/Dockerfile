# Frontend image: build the React app with Node, serve the static files with nginx.
# nginx also proxies /api to the API, so the browser sees one origin (no CORS, the
# refresh cookie stays SameSite=Strict).
#
#   docker build -t researchlens-web frontend

FROM node:24-slim AS build
WORKDIR /web
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm run build

FROM nginx:1.29-alpine AS runtime
COPY --from=build /web/dist /usr/share/nginx/html
# The nginx configuration is mounted by docker-compose (deploy/nginx/)
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD wget -qO- http://127.0.0.1:8080/nginx-health || exit 1
