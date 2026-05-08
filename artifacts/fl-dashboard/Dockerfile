# ── Stage 1: Build React app ──────────────────────────────────────────────────
FROM node:24-slim AS builder

RUN npm install -g pnpm --no-fund --no-audit

WORKDIR /workspace

# Copy workspace manifest files for layer caching
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY tsconfig.base.json tsconfig.json ./

# Strip the pnpm user-agent preinstall guard — not applicable inside Docker
RUN node -e "const fs=require('fs'),p=JSON.parse(fs.readFileSync('package.json')); delete p.scripts.preinstall; fs.writeFileSync('package.json',JSON.stringify(p))"

# Copy all packages needed by the dashboard's dependency tree
COPY lib/ lib/
COPY artifacts/fl-dashboard/ artifacts/fl-dashboard/

RUN pnpm install --frozen-lockfile --ignore-scripts

# PORT and BASE_PATH are required by vite.config.ts even during build
ENV PORT=3000 BASE_PATH=/ NODE_ENV=production

RUN pnpm --filter @workspace/fl-dashboard run build

# ── Stage 2: Serve via nginx with reverse-proxy config ────────────────────────
FROM nginx:alpine

# Copy built static files
COPY --from=builder /workspace/artifacts/fl-dashboard/dist/public /usr/share/nginx/html

# Copy the production nginx reverse-proxy config
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80
