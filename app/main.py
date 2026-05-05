from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse, Response
import logging
import os

from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import admin, chat, health
from app.api.routes.auth import router as auth_router
from app.api.routes.debug_nlu import router as debug_nlu_router
from app.api.schemas.error_response import ErrorResponse
from app.core.auth_middleware import AuthMiddleware
from app.core.dependency_injection import provide_auth_service, provide_token_provider
from app.core.exceptions import AppError
from app.core.logging import RequestLoggingMiddleware, scaffold_tracing, setup_logging
from app.core.metrics import render_metrics
from app.core.middleware import RequestContextMiddleware
from app.core.session_middleware import SessionMiddleware
from app.core.settings import get_settings
from app.lifespan import bootstrap_runtime_environment, lifespan


bootstrap_runtime_environment()
settings = get_settings()
if settings.enable_observability:
    setup_logging()
if settings.enable_tracing:
    scaffold_tracing()
logger = logging.getLogger(__name__)


app = FastAPI(
    title="Enterprise Chatbot Framework",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    AuthMiddleware,
    token_provider=provide_token_provider(),
    auth_service=provide_auth_service(),
)

if settings.enable_observability:
    app.add_middleware(RequestLoggingMiddleware)

app.add_middleware(SessionMiddleware)

if settings.enable_observability:
    app.add_middleware(RequestContextMiddleware)


@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError):
    request_id = getattr(request.state, "request_id", None)

    logger.warning(
        "app_error",
        extra={
            "request_id": request_id,
            "error_code": exc.code,
            "error_msg": exc.message,
        },
    )

    payload = ErrorResponse(
        code=exc.code,
        message=exc.message,
        request_id=request_id,
    )

    return JSONResponse(
        status_code=exc.status_code,
        content=payload.model_dump(),
    )


@app.exception_handler(Exception)
async def unexpected_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", None)

    logger.exception(
        "unhandled_exception",
        extra={"request_id": request_id},
    )

    return JSONResponse(
        status_code=500,
        content={
            "code": "UNEXPECTED_ERROR",
            "message": "An unexpected error occurred.",
            "request_id": request_id,
        },
    )


if settings.enable_metrics:
    @app.get("/metrics", include_in_schema=False)
    async def metrics(request: Request):
        if settings.environment != "development":
            expected_token = settings.metrics_auth_token
            provided_token = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if not expected_token or provided_token != expected_token:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Metrics endpoint is protected.",
                )

        payload, content_type = render_metrics()
        return Response(content=payload, headers={"Content-Type": content_type})


app.include_router(health.router)
app.include_router(chat.router)
app.include_router(admin.router)
app.include_router(debug_nlu_router)
app.include_router(auth_router)


_UI_DIST = os.path.join(os.path.dirname(__file__), "..", "ui", "dist")

if os.path.isdir(_UI_DIST):
    app.mount(
        "/ui/assets",
        StaticFiles(directory=os.path.join(_UI_DIST, "assets")),
        name="ui-assets",
    )

    @app.get("/ui/{full_path:path}", include_in_schema=False)
    async def serve_frontend(full_path: str):
        return FileResponse(os.path.join(_UI_DIST, "index.html"))

    @app.get("/", include_in_schema=False)
    async def root():
        return FileResponse(os.path.join(_UI_DIST, "index.html"))

else:
    @app.get("/")
    async def root():
        return {
            "status": "ok",
            "service": "Enterprise Chatbot Framework",
            "version": "1.0.0",
            "message": "Frontend not built. Run: cd ui && npm run build",
        }
