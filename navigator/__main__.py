"""Entry point for running the Navigator server directly: python3.9 -m navigator"""
from __future__ import annotations

import sys

import uvicorn

from navigator.config import settings


def main() -> None:
    uvicorn.run(
        "navigator.main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
        reload=False,
    )


if __name__ == "__main__":
    main()
