import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routers.scrape_router import scrape_router
from .routers.system_router import system_router

app = FastAPI(
    title="WebScraperTool",
    description="General-purpose web scraping tool server (for OpenJiuwen Agent Studio URL plugin).",
    version="0.1.0",
)

# CORS：默认不允许跨域；如需放开，通过 WEB_SCRAPER_CORS_ORIGINS 显式配置允许的来源（逗号分隔）
_cors_origins = [
    origin.strip()
    for origin in os.environ.get("WEB_SCRAPER_CORS_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(system_router, prefix="/system", tags=["system"])
app.include_router(scrape_router, prefix="/scrape", tags=["scrape"])
