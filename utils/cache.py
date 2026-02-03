"""Simple JSON file cache for Tavily search responses."""

import json
import hashlib
from pathlib import Path
from typing import Any, Optional

from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)


def _cache_path(key: str) -> Path:
    digest = hashlib.md5(key.encode()).hexdigest()
    return config.CACHE_DIR / f"{digest}.json"


def get(key: str) -> Optional[Any]:
    """Return cached value or None."""
    if not config.CACHE_ENABLED:
        return None
    path = _cache_path(key)
    if path.exists():
        logger.debug(f"Cache HIT: {key[:60]}")
        return json.loads(path.read_text(encoding="utf-8"))
    logger.debug(f"Cache MISS: {key[:60]}")
    return None


def set(key: str, value: Any) -> None:
    """Persist value to cache."""
    if not config.CACHE_ENABLED:
        return
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(key)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.debug(f"Cache SET: {key[:60]}")
