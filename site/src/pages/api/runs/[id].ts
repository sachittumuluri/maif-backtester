import type { APIRoute } from "astro";
import { getRun } from "../../../lib/server/runs";

export const prerender = false;

export const GET: APIRoute = async ({ params }) => {
  try {
    const id = params.id || "";
    return Response.json({ run: await getRun(id) });
  } catch (error) {
    return Response.json(
      { error: error instanceof Error ? error.message : "Run not found" },
      { status: 404 },
    );
  }
};
