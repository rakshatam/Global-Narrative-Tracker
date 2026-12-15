import { type NextRequest } from "next/server";

const ALLOWED_METHODS = new Set(["GET", "POST"]);
const MAX_BODY_BYTES = 65_536;
const ALLOWED_ROUTES = new Set([
  "feed",
  "stats",
  "health",
  "search",
  "search_offline",
  "clear",
  "lancedb/stats",
  "lancedb/clear",
  "auth/status",
  "auth/login",
  "auth/logout",
]);

function resolveBackendBaseUrl(): string {
  const raw = process.env.BACKEND_URL || "http://127.0.0.1:8000";
  return raw.replace(/\/+$/, "");
}

async function proxyToBackend(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<Response> {
  if (!ALLOWED_METHODS.has(request.method)) {
    return Response.json({ detail: "Method not allowed" }, { status: 405 });
  }

  const { path } = await context.params;
  if (!path || path.length === 0 || path.some((seg) => seg === ".." || seg.includes("\\"))) {
    return Response.json({ detail: "Invalid API path" }, { status: 400 });
  }

  const joinedPath = path.join("/");
  if (!ALLOWED_ROUTES.has(joinedPath)) {
    return Response.json({ detail: "Endpoint not allowed" }, { status: 404 });
  }

  const targetUrl = new URL(`${resolveBackendBaseUrl()}/api/${joinedPath}`);
  targetUrl.search = request.nextUrl.search;

  const headers = new Headers();
  const contentType = request.headers.get("content-type");
  if (contentType) {
    headers.set("content-type", contentType);
  }
  const cookieHeader = request.headers.get("cookie");
  if (cookieHeader) {
    headers.set("cookie", cookieHeader);
  }
  const backendApiKey = process.env.BACKEND_API_KEY;
  if (backendApiKey) {
    headers.set("x-api-key", backendApiKey);
  }

  const init: RequestInit = {
    method: request.method,
    headers,
    cache: "no-store",
  };

  if (request.method !== "GET" && request.method !== "HEAD") {
    const bodyText = await request.text();
    if (Buffer.byteLength(bodyText, "utf8") > MAX_BODY_BYTES) {
      return Response.json({ detail: "Payload too large" }, { status: 413 });
    }
    init.body = bodyText;
  }

  try {
    const upstream = await fetch(targetUrl.toString(), init);
    const bodyText = await upstream.text();
    const resHeaders = new Headers();
    const upstreamType = upstream.headers.get("content-type");
    resHeaders.set("content-type", upstreamType || "application/json");
    resHeaders.set("cache-control", "no-store");

    const setCookies =
      typeof upstream.headers.getSetCookie === "function"
        ? upstream.headers.getSetCookie()
        : [];
    if (setCookies.length > 0) {
      for (const cookieVal of setCookies) {
        resHeaders.append("set-cookie", cookieVal);
      }
    } else {
      const singleSetCookie = upstream.headers.get("set-cookie");
      if (singleSetCookie) {
        resHeaders.append("set-cookie", singleSetCookie);
      }
    }

    return new Response(bodyText, {
      status: upstream.status,
      headers: resHeaders,
    });
  } catch (err) {
    const detail =
      err instanceof Error
        ? `Backend unreachable: ${err.message}`
        : "Backend service unavailable.";
    return Response.json({ detail }, { status: 502 });
  }
}

export async function GET(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> }
) {
  return proxyToBackend(request, context);
}

export async function POST(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> }
) {
  return proxyToBackend(request, context);
}
