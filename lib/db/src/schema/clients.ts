import { pgTable, text, integer, real, boolean } from "drizzle-orm/pg-core";
import { createInsertSchema } from "drizzle-zod";
import { z } from "zod/v4";

export const clientsTable = pgTable("clients", {
  id: text("id").primaryKey(),
  clientId: text("client_id").notNull().unique(),
  tier: text("tier").notNull(),
  status: text("status").notNull().default("idle"),
  lastRound: integer("last_round"),
  nSamples: integer("n_samples").notNull().default(0),
  cpuLimit: real("cpu_limit").notNull().default(1.0),
  ramLimitMb: integer("ram_limit_mb").notNull().default(1024),
  batchSize: integer("batch_size").notNull().default(16),
  localEpochs: integer("local_epochs").notNull().default(3),
  compressionEnabled: boolean("compression_enabled").notNull().default(false),
});

export const insertClientSchema = createInsertSchema(clientsTable);
export type InsertClient = z.infer<typeof insertClientSchema>;
export type Client = typeof clientsTable.$inferSelect;
