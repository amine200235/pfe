# FL MEDIC-NET Dashboard

A federated learning monitoring dashboard for a heterogeneous medical imaging system — visualizes training convergence, client status, differential privacy budgets, and communication costs across 6 simulated hospital clients.

## Run & Operate

- `pnpm --filter @workspace/api-server run dev` — run the API server (port 8080)
- `pnpm --filter @workspace/fl-dashboard run dev` — run the frontend (port from PORT env)
- `pnpm run typecheck` — full typecheck across all packages
- `pnpm run build` — typecheck + build all packages
- `pnpm --filter @workspace/api-spec run codegen` — regenerate API hooks and Zod schemas from the OpenAPI spec
- `pnpm --filter @workspace/db run push` — push DB schema changes (dev only)
- `pnpm --filter @workspace/scripts run seed-fl` — seed 30 rounds of simulated FL training data
- Required env: `DATABASE_URL` — Postgres connection string

## Stack

- pnpm workspaces, Node.js 24, TypeScript 5.9
- API: Express 5
- DB: PostgreSQL + Drizzle ORM
- Validation: Zod (`zod/v4`), `drizzle-zod`
- API codegen: Orval (from OpenAPI spec)
- Build: esbuild (CJS bundle)
- Frontend: React + Vite, Recharts, TailwindCSS, shadcn/ui

## Where things live

- `lib/api-spec/openapi.yaml` — OpenAPI contract (source of truth)
- `lib/db/src/schema/` — Drizzle schema: `rounds.ts`, `clients.ts`, `clientMetrics.ts`
- `artifacts/api-server/src/routes/` — Express routes: `rounds.ts`, `clients.ts`, `metrics.ts`
- `artifacts/fl-dashboard/src/` — React frontend (pages: Dashboard, Clients, Rounds, Privacy, Communication)
- `scripts/src/seed-fl.ts` — Seed script for 30-round FL training simulation

## Architecture decisions

- Contract-first OpenAPI design — spec gates codegen which gates the frontend
- Simulated FL data using Dirichlet-like Non-IID distribution: Tier A accuracy ~+2%, Tier C ~-5% vs global
- client_6 simulates dropout after round 27 (FedProx resilience demo)
- Tier C clients use INT8 compression, shown as ~88% lower bytes/round in communication view
- Differential privacy tracked per-round: σ=Gaussian noise, ε budget accumulates to ~1.0 over 30 rounds

## Product

- Overview: global accuracy (86.75%), privacy budget (ε≈0.96), active nodes, convergence chart
- Clients: 6 hospital nodes across 3 tiers (A/B/C) with compute limits, compression status
- Training Rounds: full ledger of 30 completed rounds with accuracy, loss, duration, active clients
- Privacy Budget: per-round and cumulative epsilon tracker with delta=1e-5
- Communication: bytes-per-round comparison across tiers, showing Tier C compression savings

## User preferences

_Populate as you build — explicit user instructions worth remembering across sessions._

## Gotchas

- After schema changes: run `pnpm run typecheck:libs` before typechecking server packages
- `pg` and `@types/pg` are not in the workspace catalog — pinned directly in `scripts/package.json`
- The `rounds/latest` route fetches via a subquery pattern; works correctly with Drizzle

## Pointers

- See the `pnpm-workspace` skill for workspace structure, TypeScript setup, and package details
