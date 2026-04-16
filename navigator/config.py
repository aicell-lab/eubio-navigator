from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load .env from the navigator package root (one level above this file)
_root = Path(__file__).parent.parent
load_dotenv(_root / ".env")


class Settings:
    def __init__(self) -> None:
        self.jwt_public_key_path: str = os.getenv("JWT_PUBLIC_KEY_PATH", "keys/jwt_public_key.pem")
        self.cors_origins: list = os.getenv(
            "CORS_ORIGINS", "http://localhost:3000"
        ).split(",")
        self.host: str = os.getenv("HOST", "0.0.0.0")
        self.port: int = int(os.getenv("PORT", "8001"))
        self.log_level: str = os.getenv("LOG_LEVEL", "info")
        self.openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
        self.openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self._jwt_public_key: Optional[str] = None

    @property
    def jwt_public_key(self) -> str:
        if self._jwt_public_key is None:
            key_path = Path(self.jwt_public_key_path)
            if not key_path.is_absolute():
                key_path = _root / key_path
            self._jwt_public_key = key_path.read_text()
        return self._jwt_public_key


settings = Settings()
