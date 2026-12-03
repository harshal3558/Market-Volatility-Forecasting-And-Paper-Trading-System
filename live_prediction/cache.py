"""
cache.py
--------
High-performance In-Memory & Redis Caching Layer for real-time stock data and ML predictions.

Reduces external API latency from ~1000ms down to <0.5ms on cache hits and prevents rate-limiting.
"""

import os
import time
import json
import threading
import logging
from typing import Optional, Any, Dict

try:
    from src.volatility_prediction.logger import logging as proj_logger
except ImportError:
    proj_logger = logging.getLogger("live_cache")


class InMemoryTTLCache:
    """Thread-safe in-memory cache with Time-To-Live (TTL)."""

    def __init__(self, default_ttl_sec: int = 5):
        self.default_ttl = default_ttl_sec
        self._store = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            if key not in self._store:
                return None
            val, expiry = self._store[key]
            if time.time() > expiry:
                del self._store[key]
                return None
            return val

    def set(self, key: str, value: Any, ttl_sec: Optional[int] = None):
        ttl = ttl_sec if ttl_sec is not None else self.default_ttl
        with self._lock:
            self._store[key] = (value, time.time() + ttl)

    def clear(self):
        with self._lock:
            self._store.clear()


class LiveMarketCache:
    """
    Unified Cache Manager supporting Redis (if configured) with automatic In-Memory fallback.
    """

    def __init__(self, redis_url: Optional[str] = None):
        self.redis_url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.redis_client = None
        self.use_redis = False
        self.memory_cache = InMemoryTTLCache(default_ttl_sec=5)

        self._init_redis()

    def _init_redis(self):
        try:
            import redis
            self.redis_client = redis.Redis.from_url(self.redis_url, socket_timeout=1, socket_connect_timeout=1)
            self.redis_client.ping()
            self.use_redis = True
            proj_logger.info(f"[LiveMarketCache] Connected to Redis cache at '{self.redis_url}'.")
        except Exception:
            self.use_redis = False
            self.redis_client = None
            proj_logger.info("[LiveMarketCache] Redis not available. Utilizing ultra-fast In-Memory TTL Cache.")

    def get_market_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get cached live market data dictionary for a ticker."""
        key = f"market_data:{ticker.upper()}"
        if self.use_redis and self.redis_client:
            try:
                raw = self.redis_client.get(key)
                if raw:
                    return json.loads(raw.decode("utf-8"))
            except Exception:
                pass
        return self.memory_cache.get(key)

    def set_market_data(self, ticker: str, data: Dict[str, Any], ttl_sec: int = 5):
        """Cache live market data dictionary for a ticker."""
        key = f"market_data:{ticker.upper()}"
        if self.use_redis and self.redis_client:
            try:
                self.redis_client.setex(key, ttl_sec, json.dumps(data, default=str))
            except Exception:
                pass
        self.memory_cache.set(key, data, ttl_sec=ttl_sec)

    def get_prediction(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Get cached prediction result."""
        key = f"pred:{cache_key}"
        if self.use_redis and self.redis_client:
            try:
                raw = self.redis_client.get(key)
                if raw:
                    return json.loads(raw.decode("utf-8"))
            except Exception:
                pass
        return self.memory_cache.get(key)

    def set_prediction(self, cache_key: str, prediction: Dict[str, Any], ttl_sec: int = 10):
        """Cache prediction result."""
        key = f"pred:{cache_key}"
        if self.use_redis and self.redis_client:
            try:
                self.redis_client.setex(key, ttl_sec, json.dumps(prediction, default=str))
            except Exception:
                pass
        self.memory_cache.set(key, prediction, ttl_sec=ttl_sec)


# Global cache instance
live_cache = LiveMarketCache()
