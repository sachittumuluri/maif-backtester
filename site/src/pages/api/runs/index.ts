import type { APIRoute } from "astro";
import {
  TerminalHttpError,
  assertTerminalAccess,
  createRun,
  listRuns,
} from "../../../lib/server/runs";

export const prerender = false;

export const GET: APIRoute = async ({ request }) => {
  try {
    assertTerminalAccess(request);
    return Response.json({ runs: await listRuns() });
  } catch (error) {
    return errorResponse(error, "Unable to list runs");
  }
};

export const POST: APIRoute = async ({ request }) => {
  try {
    assertTerminalAccess(request);
    const body = await request.json();
    const run = await createRun(body);
    return Response.json({ run }, { status: 202 });
  } catch (error) {
    return errorResponse(error, "Unable to create run");
  }
};

function errorResponse(error: unknown, fallback: string) {
  const status = error instanceof TerminalHttpError ? error.status : 400;
  return Response.json(
    { error: error instanceof Error ? error.message : fallback },
    { status },
  );
}
