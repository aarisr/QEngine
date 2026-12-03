"""The cache-admin routes (POST /admin/archive/flush and DELETE /api/cache/session/{session_hash}) that
build_app in app.py used to define inline. build_app calls register_cache_admin_routes once; the route
bodies are the same code that lived in build_app (no output, signature, log or order change)."""
import asyncio
import hmac

from fastapi import Request
from fastapi.responses import JSONResponse

from qe_env import env_str


def register_cache_admin_routes(app, gen, args, session_hash_re, flush_deadline_of):
    """Register the admin archive routes on the FastAPI app (build_app in app.py calls it)."""

    def archive_store_ready():
        return not args.profile.is_flash and bool(args.disk_cache or env_str("QE_CACHE_RAM_DIR") or env_str("QE_CACHE_NVME_DIR"))

    def admin_denied(req):
        """Fail closed: without QE_ADMIN_TOKEN the route is refused (403); with it, the bearer token must match
        (constant-time compare). The token is never logged."""
        tok = env_str("QE_ADMIN_TOKEN")
        if not tok:
            return JSONResponse({"error": "QE_ADMIN_TOKEN is not set: session delete is disabled"}, status_code=403)
        got = req.headers.get("authorization", "")
        if not hmac.compare_digest(got.encode(), f"Bearer {tok}".encode()):
            return JSONResponse({"error": "admin token required"}, status_code=401)
        return None

    @app.post("/admin/archive/flush")
    async def flush_archive(req: Request):
        if args.profile.is_flash:
            return JSONResponse({"error": "archive flush is Qwen3.8-27B only"}, status_code=404)
        client = req.client
        if not client or client.host not in ("127.0.0.1", "::1"):
            return JSONResponse({"error": "loopback only"}, status_code=403)
        if not archive_store_ready():
            return JSONResponse({"error": "no persistent archive directory is configured"}, status_code=503)
        try:
            body = await req.json()
        except Exception:
            return JSONResponse({"error": "expected a JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "expected a JSON object"}, status_code=400)
        if "directory" in body and body["directory"] != args.disk_cache:  # (legacy single-directory form)
            return JSONResponse({"error": "directory must match the configured --disk-cache path"}, status_code=400)
        max_bytes = body.get("max_bytes")
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 0 < max_bytes <= (1 << 40):
            return JSONResponse({"error": "max_bytes must be an integer in 1..1099511627776"}, status_code=400)
        which = body.get("tier", "all")
        if which not in ("all", "ram", "nvme"):
            return JSONResponse({"error": "tier must be all, ram or nvme"}, status_code=400)
        deadline_s, bad = flush_deadline_of(body)
        if bad:
            return JSONResponse({"error": bad}, status_code=400)
        result = {}

        def flush():
            t = -1 if which == "all" else gen.engine.tier_index(which)
            result["bytes"] = 0 if (t < 0 and which != "all") else gen.engine.flush_archives(max_bytes, t, deadline_s)

        await asyncio.to_thread(gen.run_on_engine, flush)
        return {"tier": which, "written_bytes": result.get("bytes", 0), "tiers": gen.engine.tier_stats()}

    @app.delete("/api/cache/session/{session_hash}")
    async def delete_cache_session(session_hash: str, req: Request):
        """The router calls it when a session ends: drops the session's archives (memory and files) on this arm."""
        if args.profile.is_flash:
            return JSONResponse({"error": "archive delete is Qwen3.8-27B only"}, status_code=404)
        if (denied := admin_denied(req)) is not None:
            return denied
        if not session_hash_re.match(session_hash):
            return JSONResponse({"error": "session hash must be 1-32 lowercase hex characters"}, status_code=400)
        if not archive_store_ready():
            return JSONResponse({"error": "no persistent archive directory is configured"}, status_code=503)
        result = {}

        def delete():
            result["bytes"] = gen.engine.delete_session(session_hash)

        await asyncio.to_thread(gen.run_on_engine, delete)
        return {"session": session_hash, "freed_bytes": int(result.get("bytes", 0))}
