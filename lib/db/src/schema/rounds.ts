import { pgTable, serial, integer, real, timestamp, text, bigint } from "drizzle-orm/pg-core";
import { createInsertSchema } from "drizzle-zod";
import { z } from "zod/v4";

export const roundsTable = pgTable("rounds", {
  id: serial("id").primaryKey(),
  roundNumber: integer("round_number").notNull().unique(),
  globalAccuracy: real("global_accuracy").notNull().default(0),
  globalLoss: real("global_loss").notNull().default(0),
  activeClients: integer("active_clients").notNull().default(0),
  totalClients: integer("total_clients").notNull().default(0),
  status: text("status").notNull().default("pending"),
  startedAt: timestamp("started_at", { withTimezone: true }).notNull().defaultNow(),
  completedAt: timestamp("completed_at", { withTimezone: true }),
  durationSeconds: real("duration_seconds"),
  epsilonSpent: real("epsilon_spent").notNull().default(0),
  bytesTotal: bigint("bytes_total", { mode: "number" }).notNull().default(0),
  precision: real("precision").notNull().default(0),
  recall: real("recall").notNull().default(0),
  f1: real("f1").notNull().default(0),
});

export const insertRoundSchema = createInsertSchema(roundsTable).omit({ id: true });
export type InsertRound = z.infer<typeof insertRoundSchema>;
export type Round = typeof roundsTable.$inferSelect;
