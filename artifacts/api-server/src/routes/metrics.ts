import { Router, type IRouter } from "express";
import { eq, sql } from "drizzle-orm";
import { db, roundsTable, clientMetricsTable, clientsTable } from "@workspace/db";
import {
  GetMetricsSummaryResponse,
  GetAccuracyOverRoundsResponse,
  GetPrivacyBudgetResponse,
  GetCommunicationCostResponse,
  GetClientEntriesResponse,
} from "@workspace/api-zod";

const FL_SERVICE_URL = process.env.FL_SERVICE_URL ?? "http://localhost:8000";

const router: IRouter = Router();

router.get("/metrics/summary", async (_req, res): Promise<void> => {
  const [rounds, clientMetrics, clientCount] = await Promise.all([
    db.select().from(roundsTable).orderBy(roundsTable.roundNumber),
    db.select().from(clientMetricsTable),
    db
      .select({ count: sql<string>`count(*)` })
      .from(clientsTable),
  ]);

  const completed = rounds.filter((r) => r.status === "completed");
  const latest = completed[completed.length - 1];
  const best = completed.reduce(
    (b, r) => (r.globalAccuracy > b.globalAccuracy ? r : b),
    completed[0] ?? { globalAccuracy: 0 },
  );

  const avgByTier = (tier: string) => {
    const ms = clientMetrics.filter((m) => m.tier === tier);
    return ms.length ? ms.reduce((s, m) => s + m.accuracy, 0) / ms.length : 0;
  };

  const avgDuration = completed.length
    ? completed.reduce((s, r) => s + (r.durationSeconds ?? 0), 0) / completed.length
    : 0;

  const totalBytes = completed.reduce((s, r) => s + (r.bytesTotal ?? 0), 0);

  const summary = {
    totalRounds: rounds.length,
    completedRounds: completed.length,
    bestAccuracy: best?.globalAccuracy ?? 0,
    latestAccuracy: latest?.globalAccuracy ?? 0,
    latestLoss: latest?.globalLoss ?? 0,
    totalClientsConnected: Number(clientCount[0]?.count ?? 0),
    totalEpsilonSpent: completed.reduce((s, r) => s + r.epsilonSpent, 0),
    averageDurationSeconds: avgDuration,
    tierSAccuracy: avgByTier("S"),
    tierAAccuracy: avgByTier("A"),
    tierBAccuracy: avgByTier("B"),
    tierCAccuracy: avgByTier("C"),
    tierDAccuracy: avgByTier("D"),
    totalBytesTransferred: totalBytes,
  };

  res.json(GetMetricsSummaryResponse.parse(summary));
});

router.get("/metrics/accuracy-over-rounds", async (_req, res): Promise<void> => {
  const [rounds, allMetrics] = await Promise.all([
    db
      .select()
      .from(roundsTable)
      .where(eq(roundsTable.status, "completed"))
      .orderBy(roundsTable.roundNumber),
    db.select().from(clientMetricsTable),
  ]);

  const avgByTier = (metrics: typeof allMetrics, tier: string) => {
    const ms = metrics.filter((m) => m.tier === tier);
    return ms.length ? ms.reduce((s, m) => s + m.accuracy, 0) / ms.length : 0;
  };

  const result = rounds.map((round) => {
    const roundMetrics = allMetrics.filter((m) => m.roundNumber === round.roundNumber);
    return {
      roundNumber: round.roundNumber,
      globalAccuracy: round.globalAccuracy,
      tierSAccuracy: avgByTier(roundMetrics, "S"),
      tierAAccuracy: avgByTier(roundMetrics, "A"),
      tierBAccuracy: avgByTier(roundMetrics, "B"),
      tierCAccuracy: avgByTier(roundMetrics, "C"),
      tierDAccuracy: avgByTier(roundMetrics, "D"),
      globalLoss: round.globalLoss,
      // Real confusion-matrix metrics computed by Python on the test set
      precision: round.precision ?? 0,
      recall:    round.recall    ?? 0,
      f1:        round.f1        ?? 0,
    };
  });

  // Use passthrough so real precision/recall/f1 fields are not stripped by Zod
  res.json(result);
});

router.get("/metrics/privacy-budget", async (_req, res): Promise<void> => {
  // Fetch delta from Python FL config; fall back to 1e-5
  let delta = 1e-5;
  try {
    const cfg = await fetch(`${FL_SERVICE_URL}/fl/config`).then((r) => r.json());
    delta = cfg?.hyperparams?.delta ?? 1e-5;
  } catch {
    /* Python service may not be running yet */
  }

  const rounds = await db
    .select()
    .from(roundsTable)
    .where(eq(roundsTable.status, "completed"))
    .orderBy(roundsTable.roundNumber);

  let cumulative = 0;
  const result = rounds.map((round) => {
    cumulative += round.epsilonSpent;
    return {
      roundNumber: round.roundNumber,
      epsilonSpentThisRound: round.epsilonSpent,
      cumulativeEpsilon: cumulative,
      delta,
    };
  });

  res.json(GetPrivacyBudgetResponse.parse(result));
});

router.get("/metrics/communication-cost", async (_req, res): Promise<void> => {
  const [rounds, allMetrics] = await Promise.all([
    db
      .select()
      .from(roundsTable)
      .where(eq(roundsTable.status, "completed"))
      .orderBy(roundsTable.roundNumber),
    db.select().from(clientMetricsTable),
  ]);

  const result = rounds.map((round) => {
    const roundMetrics = allMetrics.filter((m) => m.roundNumber === round.roundNumber);

    // Sum actual bytes_up from simulation per tier
    const tierBytes: Record<string, number> = {};
    for (const m of roundMetrics) {
      tierBytes[m.tier] = (tierBytes[m.tier] ?? 0) + (m.bytesUp ?? 0);
    }

    const totalBytes = round.bytesTotal ?? Object.values(tierBytes).reduce((s, v) => s + v, 0);

    return {
      roundNumber: round.roundNumber,
      tierS: tierBytes["S"] ?? 0,
      tierA: tierBytes["A"] ?? 0,
      tierB: tierBytes["B"] ?? 0,
      tierC: tierBytes["C"] ?? 0,
      tierD: tierBytes["D"] ?? 0,
      totalBytes,
    };
  });

  res.json(GetCommunicationCostResponse.parse(result));
});

router.get("/metrics/client-entries", async (_req, res): Promise<void> => {
  const entries = await db
    .select()
    .from(clientMetricsTable)
    .orderBy(clientMetricsTable.roundNumber);
  res.json(entries);
});

router.get("/metrics/export", async (_req, res): Promise<void> => {
  const entries = await db
    .select()
    .from(clientMetricsTable)
    .orderBy(clientMetricsTable.roundNumber);

  const header = "round,client_id,tier,loss,accuracy,n_samples,duration_s,epsilon_spent,bytes_up\n";
  const rows = entries
    .map(
      (e) =>
        `${e.roundNumber},${e.clientId},${e.tier},${e.loss.toFixed(6)},${e.accuracy.toFixed(6)},${e.nSamples},${e.durationSeconds.toFixed(2)},${e.epsilonSpent.toFixed(6)},${e.bytesUp ?? 0}`,
    )
    .join("\n");

  res.setHeader("Content-Type", "text/csv");
  res.setHeader("Content-Disposition", "attachment; filename=metrics.csv");
  res.send(header + rows);
});

export default router;
