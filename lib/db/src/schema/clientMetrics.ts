import { pgTable, serial, integer, real, text } from "drizzle-orm/pg-core";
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
});

export const insertClientMetricSchema = createInsertSchema(clientMetricsTable).omit({ id: true });
export type InsertClientMetric = z.infer<typeof insertClientMetricSchema>;
export type ClientMetric = typeof clientMetricsTable.$inferSelect;
