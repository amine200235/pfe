import { Router, type IRouter } from "express";
import { eq, sql } from "drizzle-orm";
import { db, roundsTable, clientMetricsTable } from "@workspace/db";
import {
  GetMetricsSummaryResponse,
  GetAccuracyOverRoundsResponse,
  GetPrivacyBudgetResponse,
  GetCommunicationCostResponse,
  GetClientEntriesResponse,
} from "@workspace/api-zod";

const router: IRouter = Router();

router.get("/metrics/summary", async (_req, res): Promise<void> => {
  const rounds = await db
    .select()
    .from(roundsTable)
    .orderBy(roundsTable.roundNumber);

  const completed = rounds.filter((r) => r.status === "completed");
  const latest = completed[completed.length - 1];
  const best = completed.reduce(
    (best, r) => (r.globalAccuracy > best.globalAccuracy ? r : best),
    completed[0] ?? { globalAccuracy: 0 },
  );

  const clientMetrics = await db.select().from(clientMetricsTable);

  const tierAMetrics = clientMetrics.filter((m) => m.tier === "A");
  const tierBMetrics = clientMetrics.filter((m) => m.tier === "B");
  const tierCMetrics = clientMetrics.filter((m) => m.tier === "C");

  const avgAcc = (arr: typeof tierAMetrics) =>
    arr.length ? arr.reduce((s, m) => s + m.accuracy, 0) / arr.length : 0;

  const avgDuration = completed.length
    ? completed.reduce((s, r) => s + (r.durationSeconds ?? 0), 0) /
      completed.length
    : 0;

  const summary = {
    totalRounds: rounds.length,
    completedRounds: completed.length,
    bestAccuracy: best?.globalAccuracy ?? 0,
    latestAccuracy: latest?.globalAccuracy ?? 0,
    latestLoss: latest?.globalLoss ?? 0,
    totalClientsConnected: 6,
    totalEpsilonSpent: completed.reduce((s, r) => s + r.epsilonSpent, 0),
    averageDurationSeconds: avgDuration,
    tierAAccuracy: avgAcc(tierAMetrics),
    tierBAccuracy: avgAcc(tierBMetrics),
    tierCAccuracy: avgAcc(tierCMetrics),
  };

  res.json(GetMetricsSummaryResponse.parse(summary));
});

router.get("/metrics/accuracy-over-rounds", async (_req, res): Promise<void> => {
  const rounds = await db
    .select()
    .from(roundsTable)
    .where(eq(roundsTable.status, "completed"))
    .orderBy(roundsTable.roundNumber);

  const allMetrics = await db.select().from(clientMetricsTable);

  const result = rounds.map((round) => {
    const roundMetrics = allMetrics.filter(
      (m) => m.roundNumber === round.roundNumber,
    );
    const tierA = roundMetrics.filter((m) => m.tier === "A");
    const tierB = roundMetrics.filter((m) => m.tier === "B");
    const tierC = roundMetrics.filter((m) => m.tier === "C");
    const avg = (arr: typeof tierA) =>
      arr.length ? arr.reduce((s, m) => s + m.accuracy, 0) / arr.length : 0;

    return {
      roundNumber: round.roundNumber,
      globalAccuracy: round.globalAccuracy,
      tierAAccuracy: avg(tierA),
      tierBAccuracy: avg(tierB),
      tierCAccuracy: avg(tierC),
      globalLoss: round.globalLoss,
    };
  });

  res.json(GetAccuracyOverRoundsResponse.parse(result));
});

router.get("/metrics/privacy-budget", async (_req, res): Promise<void> => {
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
      delta: 1e-5,
    };
  });

  res.json(GetPrivacyBudgetResponse.parse(result));
});

router.get("/metrics/communication-cost", async (_req, res): Promise<void> => {
  const rounds = await db
    .select()
    .from(roundsTable)
    .where(eq(roundsTable.status, "completed"))
    .orderBy(roundsTable.roundNumber);

  const allMetrics = await db.select().from(clientMetricsTable);

  const result = rounds.map((round) => {
    const roundMetrics = allMetrics.filter(
      (m) => m.roundNumber === round.roundNumber,
    );
    const tierA = roundMetrics.filter((m) => m.tier === "A");
    const tierB = roundMetrics.filter((m) => m.tier === "B");
    const tierC = roundMetrics.filter((m) => m.tier === "C");

    const avgSamples = (arr: typeof tierA) =>
      arr.length ? arr.reduce((s, m) => s + m.nSamples, 0) / arr.length : 0;

    return {
      roundNumber: round.roundNumber,
      tierA: avgSamples(tierA) * 4 * 160 * 160 * 4,
      tierB: avgSamples(tierB) * 4 * 160 * 160 * 4 * 0.75,
      tierC: avgSamples(tierC) * 4 * 160 * 160 * 0.12,
    };
  });

  res.json(GetCommunicationCostResponse.parse(result));
});

router.get("/metrics/client-entries", async (_req, res): Promise<void> => {
  const entries = await db
    .select()
    .from(clientMetricsTable)
    .orderBy(clientMetricsTable.roundNumber);
  res.json(GetClientEntriesResponse.parse(entries));
});

router.get("/metrics/export", async (_req, res): Promise<void> => {
  const entries = await db
    .select()
    .from(clientMetricsTable)
    .orderBy(clientMetricsTable.roundNumber);

  const header = "round,client_id,tier,loss,accuracy,n_samples,duration_s,epsilon_spent\n";
  const rows = entries
    .map(
      (e) =>
        `${e.roundNumber},${e.clientId},${e.tier},${e.loss.toFixed(6)},${e.accuracy.toFixed(6)},${e.nSamples},${e.durationSeconds.toFixed(2)},${e.epsilonSpent.toFixed(6)}`,
    )
    .join("\n");

  res.setHeader("Content-Type", "text/csv");
  res.setHeader("Content-Disposition", "attachment; filename=metrics.csv");
  res.send(header + rows);
});

export default router;
