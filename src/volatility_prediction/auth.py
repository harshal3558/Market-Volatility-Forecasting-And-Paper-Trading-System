"""
auth.py
-------
Enterprise API Key Authentication & User Key Management.

Features:
    - Multi-key support: single key (API_KEY), comma-separated keys (API_KEYS).
    - Custom User API Keys: users can register their own API key or auto-generate one.
    - Persistent key registry stored in audit_logs/registered_api_keys.json.
    - Constant-time verification (hmac.compare_digest) to prevent timing attacks.
    - Flexible extraction: X-API-Key header, Authorization: Bearer, query param (?api_key=),
      or JSON/form field (api_key).
    - Dynamic dev/open mode: gracefully passes through when no server keys are configured,
      while still attributing requests to any user-provided key.
"""

import os
import json
import time
import secrets
import hmac
import logging
from functools import wraps
from flask import request, jsonify

try:
    from src.volatility_prediction.logger import logging as proj_logger
except ImportError:
    proj_logger = logging.getLogger("auth")

# Key registry storage file
_KEY_REGISTRY_DIR = os.getenv("AUDIT_LOG_DIR", "audit_logs")
_KEY_REGISTRY_PATH = os.path.join(_KEY_REGISTRY_DIR, "registered_api_keys.json")


def _ensure_registry_dir():
    """Ensure directory for registered keys exists."""
    os.makedirs(_KEY_REGISTRY_DIR, exist_ok=True)


def load_registered_keys() -> dict:
    """Load registered user keys from disk JSON storage."""
    _ensure_registry_dir()
    if not os.path.exists(_KEY_REGISTRY_PATH):
        return {}
    try:
        with open(_KEY_REGISTRY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception as e:
        proj_logger.error("[auth] Failed to read registered keys file: %s", e)
        return {}


def save_registered_keys(keys_dict: dict):
    """Atomically save registered user keys to disk."""
    _ensure_registry_dir()
    tmp_path = _KEY_REGISTRY_PATH + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(keys_dict, f, indent=2)
        os.replace(tmp_path, _KEY_REGISTRY_PATH)
    except Exception as e:
        proj_logger.error("[auth] Failed to save registered keys: %s", e)


def register_user_key(client_name: str = "custom_user", custom_key: str = None) -> dict:
    """
    Register a user's own API key, or auto-generate a secure key for them.

    Args:
        client_name: Human identifier for the user (e.g. "Harshal", "AlgoTrader1").
        custom_key: Optional custom key provided by the user. If None, auto-generates sk-vol-*.

    Returns:
        dict: Metadata containing key, client_name, created_at, key_prefix.
    """
    if custom_key and str(custom_key).strip():
        key = str(custom_key).strip()
    else:
        key = f"sk-vol-{secrets.token_hex(20)}"

    created_at = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    record = {
        "key": key,
        "client_name": client_name.strip() or "custom_user",
        "created_at": created_at,
        "key_prefix": key[:10] + "..." if len(key) > 10 else key,
        "active": True
    }

    keys = load_registered_keys()
    keys[key] = record
    save_registered_keys(keys)
    proj_logger.info("[auth] Registered user API key for '%s' (prefix: %s)", client_name, record["key_prefix"])
    return record


def get_all_valid_keys() -> dict:
    """
    Returns a dictionary mapping all recognized API keys -> their metadata.
    Includes:
        1. API_KEY env var
        2. API_KEYS env var (comma-separated)
        3. Registered user keys from registered_api_keys.json
    """
    valid = {}

    # 1. Environment API_KEY
    env_single = os.getenv("API_KEY", "").strip()
    if env_single:
        valid[env_single] = {
            "key": env_single,
            "client_name": "master_env",
            "key_prefix": env_single[:10] + "..." if len(env_single) > 10 else env_single,
            "source": "env_API_KEY"
        }

    # 2. Environment API_KEYS (comma-separated)
    env_multi = os.getenv("API_KEYS", "").strip()
    if env_multi:
        for k in env_multi.split(","):
            k_clean = k.strip()
            if k_clean and k_clean not in valid:
                valid[k_clean] = {
                    "key": k_clean,
                    "client_name": "env_pool_user",
                    "key_prefix": k_clean[:10] + "..." if len(k_clean) > 10 else k_clean,
                    "source": "env_API_KEYS"
                }

    # 3. User Registered Keys from JSON
    reg_keys = load_registered_keys()
    for k, meta in reg_keys.items():
        if meta.get("active", True) and k not in valid:
            valid[k] = meta

    return valid


def is_auth_enforced() -> bool:
    """
    Returns True if API key authentication is strictly required on the server.
    Controlled by server environment (API_KEY, API_KEYS, or ENFORCE_API_KEY=true).
    """
    return bool(
        os.getenv("API_KEY", "").strip()
        or os.getenv("API_KEYS", "").strip()
        or os.getenv("ENFORCE_API_KEY", "").strip().lower() == "true"
    )



def extract_api_key_from_request() -> str:
    """
    Extract API key from any standard request location:
    1. Header: 'X-API-Key'
    2. Header: 'Authorization: Bearer <key>'
    3. Query parameter: '?api_key=<key>'
    4. Form body: 'api_key'
    5. JSON body: '{"api_key": "..."}'
    """
    # 1. X-API-Key header
    key = request.headers.get("X-API-Key", "").strip()
    if key:
        return key

    # 2. Authorization header
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.startswith("Bearer "):
        return auth_header[7:].strip()
    if auth_header.startswith("ApiKey "):
        return auth_header[7:].strip()

    # 3. Query string
    if "api_key" in request.args:
        return request.args.get("api_key", "").strip()

    # 4. Form data
    if request.form and "api_key" in request.form:
        return request.form.get("api_key", "").strip()

    # 5. JSON body
    if request.is_json:
        try:
            body = request.get_json(silent=True) or {}
            if isinstance(body, dict) and "api_key" in body:
                return str(body.get("api_key", "")).strip()
        except Exception:
            pass

    return ""


def validate_api_key(client_key: str) -> tuple[bool, dict | None]:
    """
    Validate a client-provided API key against all active keys using constant-time comparison.

    Returns:
        (True, key_metadata) if valid.
        (False, None) if invalid.
    """
    if not client_key:
        return False, None

    all_keys = get_all_valid_keys()
    for known_key, meta in all_keys.items():
        if hmac.compare_digest(client_key, known_key):
            return True, meta

    return False, None


def require_api_key(f):
    """
    Decorator that enforces API key authentication on a Flask route.

    - Supports user-provided API keys (via header, query, form, or JSON).
    - If server has keys configured: requires a valid matching key.
    - If server has no keys configured: passes through, attributing to user key if provided.
    """
    @wraps(f)
    def decorated(*args, **kwargs):
        client_key = extract_api_key_from_request()
        server_keys_configured = is_auth_enforced()

        # If server has no key restrictions, allow all requests
        if not server_keys_configured:
            # Store client key in request context if provided by user
            if client_key:
                request.environ["AUTHENTICATED_KEY"] = client_key
                request.environ["AUTHENTICATED_USER"] = "user_provided_key"
            return f(*args, **kwargs)

        # Server has key restrictions -> client MUST provide key
        if not client_key:
            proj_logger.warning(
                "[auth] Rejected request to '%s' — missing API key. IP: %s",
                request.path, request.remote_addr
            )
            return jsonify({
                "error": "Unauthorized",
                "message": "Missing X-API-Key header. Include your API key in the request."
            }), 403

        # Validate provided key
        is_valid, key_meta = validate_api_key(client_key)
        if not is_valid:
            proj_logger.warning(
                "[auth] Rejected request to '%s' — invalid API key ('%s...'). IP: %s",
                request.path, client_key[:6] if len(client_key) >= 6 else "***", request.remote_addr
            )
            return jsonify({
                "error": "Forbidden",
                "message": "Invalid API key."
            }), 403

        # Attach authenticated user info to WSGI request environ
        request.environ["AUTHENTICATED_KEY"] = client_key
        request.environ["AUTHENTICATED_USER"] = key_meta.get("client_name", "registered_user")

        proj_logger.info(
            "[auth] Authenticated request to '%s' using key '%s' (User: %s) from IP: %s",
            request.path, key_meta.get("key_prefix", "key"), key_meta.get("client_name", "user"), request.remote_addr
        )
        return f(*args, **kwargs)

    return decorated


def get_current_api_key_info() -> dict:
    """Returns info about the authenticated user key for the current request, or empty dict."""
    key = request.environ.get("AUTHENTICATED_KEY") or extract_api_key_from_request()
    user = request.environ.get("AUTHENTICATED_USER") or ("custom_user" if key else "anonymous")
    prefix = (key[:10] + "...") if key and len(key) > 10 else (key or "none")
    return {
        "key_provided": bool(key),
        "key_prefix": prefix,
        "client_name": user
    }
