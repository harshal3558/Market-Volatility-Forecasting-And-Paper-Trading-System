"""
telemetry.py
------------
Asynchronous, non-blocking Telemetry and Action Tracker for the Volatility Prediction platform.

Captures all user interactions, model inferences, market snapshots, and client telemetry
into an in-memory queue. A dedicated background daemon thread batches and flushes
events to MongoDB and local structured JSONL storage without adding latency to the web thread.
"""

import os
import sys
import time
import queue
import threading
import uuid
import logging
from datetime import datetime, timezone
from typing import Dict, Any, Optional

try:
    from src.volatility_prediction.logger import logging as proj_logger
except ImportError:
    proj_logger = logging.getLogger("telemetry")

from src.volatility_prediction.database.mongo_manager import mongo_manager, get_financial_time_context


class TelemetryTracker:
    """
    High-throughput non-blocking telemetry engine.
    Queues events in memory and writes asynchronously in batches.
    """

    def __init__(self, batch_size: int = 50, flush_interval_sec: float = 1.5):
        self.queue = queue.Queue(maxsize=100000)
        self.batch_size = batch_size
        self.flush_interval_sec = flush_interval_sec
        self.running = True
        
        # Start background consumer worker thread
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True, name="TelemetryWorker")
        self.worker_thread.start()
        proj_logger.info("[TelemetryTracker] Background telemetry worker initialized.")

    def track(
        self,
        action_type: str,
        ticker: Optional[str] = None,
        status: str = "SUCCESS",
        session_id: Optional[str] = None,
        latency_ms: Optional[float] = None,
        latency_breakdown: Optional[Dict[str, float]] = None,
        market_data: Optional[Dict[str, Any]] = None,
        macro_sentiment: Optional[Dict[str, Any]] = None,
        prediction: Optional[Dict[str, Any]] = None,
        client_info: Optional[Dict[str, Any]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Non-blocking call to track an action. Returns immediately (<0.1ms).
        """
        time_ctx = get_financial_time_context()
        event = {
            "event_id": str(uuid.uuid4()),
            "timestamp": time_ctx["iso_timestamp"],
            "financial_timestamp": time_ctx["financial_timestamp"],
            "trade_date": time_ctx["trade_date"],
            "trade_day": time_ctx["trade_day"],
            "trade_day_abbr": time_ctx["trade_day_abbr"],
            "market_time_utc": time_ctx["market_time_utc"],
            "fix_transact_time": time_ctx["fix_transact_time"],
            "epoch_ms": time_ctx["epoch_ms"],
            "session_id": session_id or "anonymous",
            "action_type": action_type,
            "ticker": ticker.upper() if ticker else None,
            "status": status,
            "latency": {
                "total_ms": latency_ms or 0.0,
                **(latency_breakdown or {})
            },
            "market_data": market_data or {},
            "macro_sentiment": macro_sentiment or {},
            "prediction": prediction or {},
            "client_info": client_info or {},
            "metadata": extra_metadata or {}
        }

        try:
            self.queue.put_nowait(event)
        except queue.Full:
            proj_logger.warning("[TelemetryTracker] Event queue full; dropping event to protect memory.")

    def _worker_loop(self):
        """Background thread loop that drains the queue and writes batches."""
        batch = []
        last_flush_time = time.time()

        while self.running:
            try:
                # Wait for up to flush_interval_sec for a new item
                timeout = max(0.1, self.flush_interval_sec - (time.time() - last_flush_time))
                try:
                    event = self.queue.get(timeout=timeout)
                    batch.append(event)
                    self.queue.task_done()
                except queue.Empty:
                    pass

                # Check if we should flush
                now = time.time()
                should_flush = (len(batch) >= self.batch_size) or (batch and (now - last_flush_time >= self.flush_interval_sec))

                if should_flush:
                    self._flush_batch(batch)
                    batch = []
                    last_flush_time = now

            except Exception as e:
                proj_logger.error(f"[TelemetryTracker] Worker exception: {e}")
                time.sleep(0.5)

        # Final drain on shutdown
        if batch:
            self._flush_batch(batch)

    def _flush_batch(self, batch):
        """Flushes a batch of events to MongoDB."""
        if not batch:
            return
        try:
            mongo_manager.save_actions_batch(batch)
        except Exception as e:
            proj_logger.error(f"[TelemetryTracker] Batch persistence failed: {e}")

    def get_recent_history(self, limit: int = 50):
        """Retrieves recent action history for dashboard inspection."""
        return mongo_manager.get_recent_actions(limit=limit)

    def shutdown(self):
        """Gracefully shut down background worker."""
        self.running = False
        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)


# Global singleton instance
telemetry_tracker = TelemetryTracker()
