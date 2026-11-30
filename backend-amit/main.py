"""Entry point. Run locally with:  uvicorn main:app --reload"""
import logging
import os

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from models.errors import ApiError
from routes.api import router

logging.basicConfig(level=logging.INFO)   # on AWS these lines appear in CloudWatch Logs

app = FastAPI(title="AgroPilot AI Backend", version="0.1.0")

# CORS decides which websites' JavaScript may call this API from a browser.
origins = [o.strip() for o in os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"])

app.include_router(router)


def _error(status: int, code: str, message: str, details=None) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content={"error": {"code": code, "message": message, "details": details or []}})


@app.exception_handler(ApiError)
async def api_error_handler(_: Request, exc: ApiError):
    return _error(exc.status_code, exc.code, exc.message, exc.details)


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    return _error(422, "INVALID_REQUEST", "The request body is not valid.",
                  [_detail(e) for e in exc.errors()])


def _detail(e) -> str:
    """'body.analysis_period: <message>'. Our own ValueErrors are shown without
    pydantic's 'Value error, ' prefix so the frontend can display them as-is."""
    msg = e["msg"]
    if e.get("type") == "value_error" and "error" in e.get("ctx", {}):
        msg = str(e["ctx"]["error"])
    return f"{'.'.join(str(p) for p in e['loc'])}: {msg}"


@app.exception_handler(Exception)
async def unexpected_handler(_: Request, exc: Exception):
    logging.getLogger("agropilot").exception("unhandled error")
    return _error(500, "INTERNAL_ERROR", "Something went wrong on the server.")
