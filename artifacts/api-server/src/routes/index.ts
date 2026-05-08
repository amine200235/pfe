import { Router, type IRouter } from "express";
import healthRouter from "./health";
import roundsRouter from "./rounds";
import clientsRouter from "./clients";
import metricsRouter from "./metrics";
import configRouter from "./config";

const router: IRouter = Router();

router.use(healthRouter);
router.use(roundsRouter);
router.use(clientsRouter);
router.use(metricsRouter);
router.use(configRouter);

export default router;
