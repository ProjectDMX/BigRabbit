"""Shared startup contract for the terminal clients of br serve and br daemon."""

import asyncio


async def wait_until_ready(health, on_progress=None):
    while True:
        doc = await health()
        status = doc.get("status")
        if status == "ok" and doc.get("maintenance", "serving") == "serving":
            return doc
        if status == "error":
            raise RuntimeError(doc.get("message") or "the server reported an error")
        if on_progress:
            on_progress(doc)
        await asyncio.sleep(0.5)


def format_progress(doc: dict) -> str:
    phase = doc.get("phase") or doc.get("maintenance")
    progress = doc.get("progress") or {}
    if step := progress.get("step"):
        counts = f" {step['done']}/{step['total']}" if step["total"] else ""
        return step["label"] + counts
    # The daemon converts the serve's snake_case keys to camelCase.
    total = progress.get("total_bytes") or progress.get("totalBytes")
    if total:
        done = progress.get("done_bytes") or progress.get("doneBytes") or 0
        label = progress.get("label") or f"loading ({phase})"
        return f"{label}: {done / (1 << 30):.1f}/{total / (1 << 30):.1f} GiB"
    if doc.get("reachable") is False:
        return "Waiting for the API server…"
    return f"loading ({phase})..." if phase and phase != "other" else "Initializing model…"
