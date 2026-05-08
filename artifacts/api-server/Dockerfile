# ── Stage 1: Build ────────────────────────────────────────────────────────────
FROM node:24-slim AS builder

RUN npm install -g pnpm --no-fund --no-audit

WORKDIR /workspace

# Copy workspace manifest files first for layer caching
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY tsconfig.base.json tsconfig.json ./

# Strip the pnpm user-agent preinstall guard — not applicable inside Docker
RUN node -e "const fs=require('fs'),p=JSON.parse(fs.readFileSync('package.json')); delete p.scripts.preinstall; fs.writeFileSync('package.json',JSON.stringify(p))"

COPY lib/ lib/
COPY artifacts/api-server/ artifacts/api-server/

RUN pnpm install --frozen-lockfile --ignore-scripts

RUN pnpm --filter @workspace/api-server run build

# ── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM node:24-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the esbuild bundle (includes all JS deps except native modules)
COPY --from=builder /workspace/artifacts/api-server/dist ./dist

ENV NODE_ENV=production
ENV PORT=8080
EXPOSE 8080

CMD ["node", "--enable-source-maps", "./dist/index.mjs"]
