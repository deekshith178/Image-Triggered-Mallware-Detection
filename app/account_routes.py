"""Authenticated personal Gmail and deletion endpoints."""
import asyncio
import time
from fastapi import APIRouter, Body, HTTPException, Request, Response

router = APIRouter()


def get_monitor(request):
    monitor = getattr(request.app.state, "monitor", None)
    if not monitor or not request.app.state.cloud:
        raise HTTPException(404, "Gmail requires a Firebase account.")
    return monitor


@router.get("/gmail", tags=["Account"])
async def gmail_status(request: Request):
    return get_monitor(request).status(request.state.user)


@router.post("/gmail/{action}", tags=["Account"])
async def gmail_action(request: Request, action: str, code: str = Body("", embed=True, max_length=4096)):
    monitor = get_monitor(request)
    owner = request.state.user
    if action == "check":
        if request.headers.get("x-requested-with") != "StegoShield":
            raise HTTPException(400, "Invalid check request.")
        await monitor.check(owner, manual=True)
        return monitor.status(owner)
    async with monitor.lock(owner):
        if action == "connect":
            if request.headers.get("x-requested-with") != "StegoShield" or not code:
                raise HTTPException(400, "Missing Google authorization.")
            try:
                await monitor.connect(owner, request.state.identity, code, request.headers.get("origin"))
            except HTTPException:
                raise
            except Exception:
                raise HTTPException(503, "Could not connect to Gmail.") from None
        elif action == "disconnect":
            revoked = await monitor.disconnect(owner)
            return dict(monitor.status(owner), revoked=revoked)
        elif action in ("pause", "resume"):
            info = monitor.vault.read(owner,"gmail")
            if not info:
                raise HTTPException(409, "Connect Gmail first.")
            info["paused"] = action == "pause"
            monitor.vault.save(owner, "gmail", info)
        else:
            raise HTTPException(404, "Unknown action.")
        return monitor.status(owner)


@router.delete("/account", status_code=204, tags=["Account"])
async def delete_account(request: Request):
    monitor = get_monitor(request)
    identity = request.state.identity
    if time.time() - (identity.get("auth_time") or 0) > 300:
        raise HTTPException(403, "Sign out and sign in again before deleting your account.")
    if request.headers.get("x-confirm-delete") != "DELETE":
        raise HTTPException(400, "Confirmation required.")
    owner = request.state.user
    async with monitor.lock(owner):
        await monitor.disconnect(owner)
        request.app.state.reports.forget(owner)
        try:
            await asyncio.to_thread(request.app.state.cloud.erase, owner, identity["uid"])
        except Exception:
            raise HTTPException(503, "Account cleanup incomplete. Sign in again and retry.") from None
    return Response(status_code=204)
