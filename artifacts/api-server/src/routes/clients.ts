import { Router, type IRouter } from "express";
import { eq } from "drizzle-orm";
import { db, clientsTable } from "@workspace/db";
import {
  ListClientsResponse,
  GetClientParams,
  GetClientResponse,
} from "@workspace/api-zod";

const router: IRouter = Router();

router.get("/clients", async (_req, res): Promise<void> => {
  const clients = await db
    .select()
    .from(clientsTable)
    .orderBy(clientsTable.clientId);
  res.json(clients);
});

router.post("/clients", async (req, res): Promise<void> => {
  try {
    await db.insert(clientsTable).values(req.body);
    res.status(201).json({ message: "Client created" });
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

router.put("/clients/:id", async (req, res): Promise<void> => {
  try {
    await db.update(clientsTable).set(req.body).where(eq(clientsTable.id, req.params.id));
    res.json({ message: "Client updated" });
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

router.delete("/clients/:id", async (req, res): Promise<void> => {
  try {
    await db.delete(clientsTable).where(eq(clientsTable.id, req.params.id));
    res.json({ message: "Client deleted" });
  } catch (err: any) {
    res.status(500).json({ error: err.message });
  }
});

router.get("/clients/:clientId", async (req, res): Promise<void> => {
  const [client] = await db
    .select()
    .from(clientsTable)
    .where(eq(clientsTable.clientId, req.params.clientId));

  if (!client) {
    res.status(404).json({ error: "Client not found" });
    return;
  }

  res.json(client);
});

export default router;
