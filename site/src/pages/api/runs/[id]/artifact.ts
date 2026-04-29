import type { APIRoute } from "astro";
import { readArtifact } from "../../../../lib/server/runs";

export const prerender = false;

export const GET: APIRoute = async ({ params, url }) => {
  try {
    const id = params.id || "";
    const name = url.searchParams.get("name") || "";
    const artifact = await readArtifact(id, name);
    return new Response(artifact.data, {
      headers: {
        "content-type": artifact.contentType,
        "cache-control": "private, max-age=60",
      },
    });
  } catch (error) {
    return Response.json(
      { error: error instanceof Error ? error.message : "Artifact not found" },
      { status: 404 },
    );
  }
};
