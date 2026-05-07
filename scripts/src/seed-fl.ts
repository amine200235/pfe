import pg from "pg";

const { Pool } = pg;

if (!process.env.DATABASE_URL) {
  throw new Error("DATABASE_URL not set");
}

const pool = new Pool({ connectionString: process.env.DATABASE_URL });

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

async function seed() {
  const client = await pool.connect();
  try {
    await client.query("BEGIN");

    await client.query("DELETE FROM client_metrics");
    await client.query("DELETE FROM rounds");
    await client.query("DELETE FROM clients");

    const clients = [
      { id: "client_1", tier: "A", status: "connected", nSamples: 1200, cpu: 1.0, ram: 1024, batch: 16, epochs: 3, compress: false, lastRound: 30 },
      { id: "client_2", tier: "A", status: "connected", nSamples: 1050, cpu: 1.0, ram: 1024, batch: 16, epochs: 3, compress: false, lastRound: 30 },
      { id: "client_3", tier: "B", status: "connected", nSamples: 800,  cpu: 0.75, ram: 768, batch: 8, epochs: 2, compress: false, lastRound: 30 },
      { id: "client_4", tier: "B", status: "idle",      nSamples: 750,  cpu: 0.75, ram: 768, batch: 8, epochs: 2, compress: false, lastRound: 29 },
      { id: "client_5", tier: "C", status: "connected", nSamples: 450,  cpu: 0.5,  ram: 384, batch: 4, epochs: 1, compress: true,  lastRound: 30 },
      { id: "client_6", tier: "C", status: "disconnected", nSamples: 400, cpu: 0.5, ram: 384, batch: 4, epochs: 1, compress: true, lastRound: 27 },
    ];

    for (const c of clients) {
      await client.query(
        `INSERT INTO clients (id, client_id, tier, status, n_samples, cpu_limit, ram_limit_mb, batch_size, local_epochs, compression_enabled, last_round)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)`,
        [c.id, c.id, c.tier, c.status, c.nSamples, c.cpu, c.ram, c.batch, c.epochs, c.compress, c.lastRound]
      );
    }

    const clientDefs = [
      { clientId: "client_1", tier: "A", nSamples: 1200, noiseStd: 0.015 },
      { clientId: "client_2", tier: "A", nSamples: 1050, noiseStd: 0.018 },
      { clientId: "client_3", tier: "B", nSamples: 800,  noiseStd: 0.022 },
      { clientId: "client_4", tier: "B", nSamples: 750,  noiseStd: 0.025 },
      { clientId: "client_5", tier: "C", nSamples: 450,  noiseStd: 0.035 },
      { clientId: "client_6", tier: "C", nSamples: 400,  noiseStd: 0.040 },
    ];

    const TOTAL_ROUNDS = 30;
    let currentTime = new Date("2025-05-07T08:00:00Z");

    for (let r = 1; r <= TOTAL_ROUNDS; r++) {
      const progress = (r - 1) / (TOTAL_ROUNDS - 1);
      const globalAcc = 0.50 + 0.37 * sigmoid(10 * (progress - 0.5));
      const globalLoss = Math.max(0.05, 0.69 - 0.52 * progress + 0.02 * (Math.random() - 0.5));
      const epsilonThisRound = 0.030 + 0.004 * Math.random();
      const duration = 45 + 30 * Math.random() + (r % 3 === 0 ? 20 : 0);
      const startedAt = new Date(currentTime);
      const completedAt = new Date(currentTime.getTime() + duration * 1000);
      currentTime = new Date(completedAt.getTime() + 5000);
      const activeClients = r > 27 ? 5 : 6;

      await client.query(
        `INSERT INTO rounds (round_number, global_accuracy, global_loss, active_clients, total_clients, status, started_at, completed_at, duration_seconds, epsilon_spent)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)`,
        [r, globalAcc, globalLoss, activeClients, 6, "completed", startedAt.toISOString(), completedAt.toISOString(), duration, epsilonThisRound]
      );

      for (const c of clientDefs) {
        if (c.clientId === "client_6" && r > 27) continue;
        const tierOffset = c.tier === "A" ? 0.02 : c.tier === "B" ? -0.01 : -0.05;
        const noise = (Math.random() - 0.5) * 2 * c.noiseStd;
        const acc = Math.min(0.99, Math.max(0.30, globalAcc + tierOffset + noise));
        const loss = Math.max(0.03, globalLoss + (c.tier === "C" ? 0.05 : 0) + (Math.random() - 0.5) * 0.04);
        const clientDur = c.tier === "A" ? duration * 0.85 : c.tier === "B" ? duration * 0.95 : duration * 1.15;
        await client.query(
          `INSERT INTO client_metrics (round_number, client_id, tier, loss, accuracy, n_samples, duration_seconds, epsilon_spent)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8)`,
          [r, c.clientId, c.tier, loss, acc, c.nSamples, clientDur, epsilonThisRound]
        );
      }
    }

    await client.query("COMMIT");
    console.log("Seed complete: 6 clients, 30 rounds, ~174 metric entries");
  } catch (err) {
    await client.query("ROLLBACK");
    throw err;
  } finally {
    client.release();
    await pool.end();
  }
}

seed().catch((err) => {
  console.error("Seed failed:", err);
  process.exit(1);
});
