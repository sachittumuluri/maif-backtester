import type { APIRoute } from "astro";
import { terminalRuntime } from "../../lib/server/runs";

export const prerender = false;

export const GET: APIRoute = async () => {
  return Response.json({ terminal: terminalRuntime() });
};
