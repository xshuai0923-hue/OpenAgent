"""FastAPI application entry point."""

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.core.lifespan import lifespan
from app.transport.http.router import _router

app = FastAPI(title="AOS API", lifespan=lifespan)
app.include_router(_router)
app.mount(
    "/ui",
    StaticFiles(directory=Path(__file__).parent / "frontend", html=True),
    name="frontend",
)


def _prefers_browser_html(request: Request) -> bool:
    """Return true only for an explicit HTML preference without JSON."""
    accept = request.headers.get("accept")
    if not accept:
        return False
    qualities: dict[str, float] = {}
    for item in accept.split(","):
        media_type, *parameters = (part.strip() for part in item.split(";"))
        quality = 1.0
        for parameter in parameters:
            name, separator, value = parameter.partition("=")
            if separator and name.lower() == "q":
                try:
                    quality = float(value)
                except ValueError:
                    quality = 0.0
        qualities[media_type.lower()] = quality
    return (
        qualities.get("text/html", 0.0) > 0
        and qualities.get("application/json", 0.0) <= 0
    )


@app.get("/", response_model=None)
def read_root(request: Request) -> dict[str, str] | RedirectResponse:
    """Return basic API information."""
    if _prefers_browser_html(request):
        return RedirectResponse(url="/ui/", status_code=307)
    return {"message": "AOS API"}


@app.get("/health")
def read_health() -> dict[str, str]:
    """Report whether the API process is healthy."""
    return {"status": "ok"}
