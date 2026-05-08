import { Router, type IRouter } from "express";

const FL_SERVICE_URL = process.env.FL_SERVICE_URL ?? "http://localhost:8000";

const router: IRouter = Router();

// Proxy the FL config from the Python service so the frontend has a single /api base
router.get("/config", async (_req, res): Promise<void> => {
  try {
    const response = await fetch(`${FL_SERVICE_URL}/fl/config`, {
      signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) {
      res.status(502).json({ error: "FL service returned an error" });
      return;
    }
    const config = await response.json();
    res.json(config);
  } catch {
    res.status(503).json({ error: "FL service unavailable" });
  }
});

export default router;
