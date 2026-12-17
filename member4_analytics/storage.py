"""PostgreSQL storage for generated aggregate analytics snapshots."""
from __future__ import annotations

import hashlib
import json
import os


def save_snapshot(content: str) -> bool:
    dsn = os.environ.get("MEMBER4_DATABASE_URL")
    if not dsn:
        return False

    import psycopg

    # Deduplicate equivalent results when users download multiple formats.
    payload = json.loads(content)
    generated_at = payload.pop("generated_at")
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    with psycopg.connect(dsn, connect_timeout=5) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT pg_advisory_xact_lock(%s)", (1_208_784_004,))
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS member4_analytics_snapshots (
                    fingerprint text PRIMARY KEY,
                    generated_at timestamptz NOT NULL,
                    report jsonb NOT NULL
                )
            """)
            cursor.execute("""
                INSERT INTO member4_analytics_snapshots (fingerprint, generated_at, report)
                VALUES (%s, %s, %s::jsonb)
                ON CONFLICT (fingerprint) DO NOTHING
            """, (fingerprint, generated_at, content))
    return True
