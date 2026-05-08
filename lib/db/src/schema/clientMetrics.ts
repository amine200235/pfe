import { pgTable, serial, integer, real, text, bigint } from "drizzle-orm/pg-core";
import { createInsertSchema } from "drizzle-zod";
import { z } from "zod/v4";

export const clientMetricsTable = pgTable("client_metrics", {
  id: serial("id").primaryKey(),
  roundNumber: integer("round_number").notNull(),
  clientId: text("client_id").notNull(),
  tier: text("tier").notNull(),
  loss: real("loss").notNull(),
  accuracy: real("accuracy").notNull(),
  nSamples: integer("n_samples").notNull(),
  durationSeconds: real("duration_seconds").notNull(),
  epsilonSpent: real("epsilon_spent").notNull(),
  bytesUp: bigint("bytes_up", { mode: "number" }).notNull().default(0),
  capabilityScore: real("capability_score").notNull().default(0),
  widthMult: real("width_mult").notNull().default(0),
  pruningRatio: real("pruning_ratio").notNull().default(0),
  batchSize: integer("batch_size").notNull().default(0),
  epochs: integer("epochs").notNull().default(0),
});

export const insertClientMetricSchema = createInsertSchema(clientMetricsTable).omit({ id: true });
export type InsertClientMetric = z.infer<typeof insertClientMetricSchema>;
export type ClientMetric = typeof clientMetricsTable.$inferSelect;
