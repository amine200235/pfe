import { Router, type IRouter } from "express";
import { eq } from "drizzle-orm";
import { db, roundsTable } from "@workspace/db";
import {
  ListRoundsResponse,
  GetLatestRoundResponse,
  GetRoundParams,
  GetRoundResponse,
} from "@workspace/api-zod";

const router: IRouter = Router();

router.get("/rounds", async (_req, res): Promise<void> => {
  const rounds = await db
    .select()
    .from(roundsTable)
    .orderBy(roundsTable.roundNumber);
  res.json(ListRoundsResponse.parse(rounds));
});

router.get("/rounds/latest", async (_req, res): Promise<void> => {
  const [round] = await db
    .select()
    .from(roundsTable)
    .where(eq(roundsTable.status, "completed"))
    .orderBy(roundsTable.roundNumber)
    .limit(1)
    .offset(
      Math.max(
        0,
        (
          await db
            .select()
            .from(roundsTable)
            .where(eq(roundsTable.status, "completed"))
        ).length - 1,
      ),
    );

  if (!round) {
    res.status(404).json({ error: "No completed rounds yet" });
    return;
  }

  res.json(GetLatestRoundResponse.parse(round));
});

router.get("/rounds/:roundId", async (req, res): Promise<void> => {
  const params = GetRoundParams.safeParse(req.params);
  if (!params.success) {
    res.status(400).json({ error: params.error.message });
    return;
  }

  const [round] = await db
    .select()
    .from(roundsTable)
    .where(eq(roundsTable.id, params.data.roundId));

  if (!round) {
    res.status(404).json({ error: "Round not found" });
    return;
  }

  res.json(GetRoundResponse.parse(round));
});

export default router;
