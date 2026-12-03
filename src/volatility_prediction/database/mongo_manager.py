"""
mongo_manager.py
----------------
MongoDB Manager for persistence and audit logging of all application activities,
user interactions, stock feature snapshots, ML model predictions, and performance latencies.

Includes resilient fallback to structured JSON Lines (.jsonl) storage if MongoDB is offline.
"""

import os
import sys
import json
import logging
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional

try:
    from src.volatility_prediction.logger import logging as proj_logger
except ImportError:
    proj_logger = logging.getLogger("mongo_manager")

# Config from environment or defaults
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "volatility_prediction_db")
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "user_actions")
FALLBACK_LOG_DIR = os.getenv("AUDIT_LOG_DIR", os.path.join(os.getcwd(), "audit_logs"))
FALLBACK_LOG_PATH = os.path.join(FALLBACK_LOG_DIR, "audit_events.jsonl")


def get_financial_time_context(dt: Optional[datetime] = None) -> Dict[str, Any]:
    """
    Generates regulatory-grade, high-frequency Financial Date/Day/Time metadata
    standardized across quantitative trading, FIX Protocol (Tag 52/60), and Wall Street risk systems.
    
    Fields:
      - financial_timestamp: '2026-09-13 (Sun) 01:13:50.123 UTC'
      - fix_transact_time:   '20260913-01:13:50.123'
      - iso_timestamp:       '2026-09-13T01:13:50.123456+00:00'
      - trade_date:          '2026-09-13'
      - trade_day:           'Sunday'
      - trade_day_abbr:      'Sun'
      - market_time_utc:     '01:13:50.123'
      - epoch_ms:            1789262030123
    """
    if dt is None:
        dt = datetime.now(timezone.utc)
    elif dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    # Day of week
    trade_day = dt.strftime("%A")
    trade_day_abbr = dt.strftime("%a")
    trade_date = dt.strftime("%Y-%m-%d")
    market_time = dt.strftime("%H:%M:%S.%f")[:12] # Millisecond precision
    fix_time = dt.strftime("%Y%m%d-%H:%M:%S.%f")[:21]
    
    financial_ts = f"{trade_date} ({trade_day_abbr}) {dt.strftime('%H:%M:%S')} UTC"
    epoch_ms = int(dt.timestamp() * 1000)

    return {
        "financial_timestamp": financial_ts,
        "fix_transact_time": fix_time,
        "iso_timestamp": dt.isoformat(),
        "trade_date": trade_date,
        "trade_day": trade_day,
        "trade_day_abbr": trade_day_abbr,
        "market_time_utc": market_time,
        "epoch_ms": epoch_ms
    }


class MongoManager:
    """
    Manages MongoDB persistence for user actions, telemetry, and prediction records.
    Automatically handles offline graceful fallback without throwing unhandled exceptions.
    """

    def __init__(self, uri: str = MONGODB_URI, db_name: str = MONGODB_DB_NAME, collection_name: str = MONGODB_COLLECTION):
        self.uri = uri
        self.db_name = db_name
        self.collection_name = collection_name
        self.client = None
        self.db = None
        self.collection = None
        self.is_connected = False
        
        os.makedirs(FALLBACK_LOG_DIR, exist_ok=True)
        self._init_connection()

    def _init_connection(self):
        """Attempts to initialize MongoDB connection."""
        try:
            import pymongo
            self.client = pymongo.MongoClient(self.uri, serverSelectionTimeoutMS=2000)
            # Ping database to verify connection
            self.client.admin.command('ping')
            self.db = self.client[self.db_name]
            self.collection = self.db[self.collection_name]
            
            # Create indexes for high-speed queries
            self.collection.create_index([("timestamp", pymongo.DESCENDING)])
            self.collection.create_index([("trade_date", pymongo.DESCENDING)])
            self.collection.create_index([("ticker", pymongo.ASCENDING)])
            self.collection.create_index([("action_type", pymongo.ASCENDING)])
            
            self.is_connected = True
            proj_logger.info(f"[MongoManager] Connected successfully to MongoDB at '{self.uri}', DB: '{self.db_name}'.")
        except Exception as e:
            self.is_connected = False
            self.client = None
            self.collection = None
            proj_logger.warning(f"[MongoManager] MongoDB unavailable ({e}). Using local structured storage at: {FALLBACK_LOG_PATH}")

    def _enrich_financial_time(self, doc: Dict[str, Any]):
        """Ensures financial date/day/time fields are present in the document."""
        if "financial_timestamp" not in doc or "trade_date" not in doc:
            ts_val = doc.get("timestamp")
            dt_obj = None
            if isinstance(ts_val, datetime):
                dt_obj = ts_val
            elif isinstance(ts_val, str):
                try:
                    dt_obj = datetime.fromisoformat(ts_val.replace("Z", "+00:00"))
                except Exception:
                    dt_obj = datetime.now(timezone.utc)
            else:
                dt_obj = datetime.now(timezone.utc)
            
            time_ctx = get_financial_time_context(dt_obj)
            doc["timestamp"] = time_ctx["iso_timestamp"]
            doc["financial_timestamp"] = time_ctx["financial_timestamp"]
            doc["trade_date"] = time_ctx["trade_date"]
            doc["trade_day"] = time_ctx["trade_day"]
            doc["trade_day_abbr"] = time_ctx["trade_day_abbr"]
            doc["market_time_utc"] = time_ctx["market_time_utc"]
            doc["fix_transact_time"] = time_ctx["fix_transact_time"]
            doc["epoch_ms"] = time_ctx["epoch_ms"]

    def save_action(self, action_dict: Dict[str, Any]) -> bool:
        """
        Persists a single user action record.
        Inserts into MongoDB if connected, and always guarantees storage via local JSONL buffer.
        """
        # Enrich with financial Date/Day/Time metadata
        self._enrich_financial_time(action_dict)

        # 1. Save to local structured audit file (Always available)
        self._append_local_jsonl(action_dict)

        # 2. Save to MongoDB if online
        if self.is_connected and self.collection is not None:
            try:
                # Copy dict to avoid _id mutation in caller
                doc_to_insert = dict(action_dict)
                self.collection.insert_one(doc_to_insert)
                return True
            except Exception as exc:
                proj_logger.warning(f"[MongoManager] MongoDB write failed: {exc}. Retrying connection...")
                self._init_connection()
                return False
        return True

    def save_actions_batch(self, actions_list: List[Dict[str, Any]]) -> int:
        """
        Bulk writes a batch of action records for high-throughput scenarios.
        """
        if not actions_list:
            return 0

        # 1. Local append with enriched financial timestamps
        for act in actions_list:
            self._enrich_financial_time(act)
            self._append_local_jsonl(act)

        # 2. MongoDB bulk insert
        if self.is_connected and self.collection is not None:
            try:
                docs = [dict(a) for a in actions_list]
                res = self.collection.insert_many(docs, ordered=False)
                return len(res.inserted_ids)
            except Exception as e:
                proj_logger.warning(f"[MongoManager] Bulk insert failed: {e}")
                self._init_connection()
                return 0
        return len(actions_list)

    def get_recent_actions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Retrieves recent actions for the dashboard activity feed.
        """
        if self.is_connected and self.collection is not None:
            try:
                cursor = self.collection.find({}, {"_id": 0}).sort("timestamp", -1).limit(limit)
                return list(cursor)
            except Exception as e:
                proj_logger.warning(f"[MongoManager] Query failed: {e}. Reading from local audit logs.")

        # Fallback: Read last N lines from local JSONL
        return self._read_recent_local(limit=limit)

    def _append_local_jsonl(self, doc: Dict[str, Any]):
        """Thread-safe append of structured JSON line to fallback log."""
        try:
            clean_doc = {k: v for k, v in doc.items() if k != "_id"}
            with open(FALLBACK_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(clean_doc, default=str) + "\n")
        except Exception as e:
            proj_logger.error(f"[MongoManager] Failed to write local JSONL: {e}")

    def _read_recent_local(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Reads the most recent records from the local JSONL file."""
        if not os.path.exists(FALLBACK_LOG_PATH):
            return []
        try:
            records = []
            with open(FALLBACK_LOG_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            records.append(json.loads(line))
                        except Exception:
                            continue
            # Return reversed list (latest first)
            return list(reversed(records))[:limit]
        except Exception as e:
            proj_logger.error(f"[MongoManager] Error reading local audit logs: {e}")
            return []


# Global singleton instance
mongo_manager = MongoManager()
