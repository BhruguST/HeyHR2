"""Bootstrap and verify ALL local databases for the isolated `heyhr-rc` Docker stack.

Targets ONLY the separate local Postgres (`localhost:5433/hr`) and Redis (`localhost:6380/0`).
Refuses to run against any remote / Neon database URL so the original Neon DB can never be touched.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _assert_local_dsn(dsn: str) -> None:
    parsed = urllib.parse.urlparse(dsn)
    host = (parsed.hostname or "").lower()
    if host not in ("localhost", "127.0.0.1", "::1"):
        raise RuntimeError(f"Refusing to initialize non-local database host: {host!r}")
    if "neon.tech" in dsn.lower():
        raise RuntimeError("Refusing to run local DB bootstrap against a Neon URL.")


def main() -> int:
    dsn = (os.environ.get("HEYHR_RC_DATABASE_URL") or "postgresql://hr:hr@localhost:5433/hr").strip()
    redis_url = (os.environ.get("HEYHR_RC_REDIS_URL") or "redis://localhost:6380/0").strip()
    _assert_local_dsn(dsn)

    # Pin environment strictly to the isolated local Docker Postgres/Redis for this bootstrap process
    os.environ["DATABASE_URL"] = dsn
    os.environ["REDIS_URL"] = redis_url
    os.environ.pop("NEON_DATABASE_URL", None)
    os.environ.pop("POSTGRES_URL", None)
    os.environ.pop("POSTGRES_PRISMA_URL", None)

    from hrassist import auth, cloud_app, compliance, neon_persistence, pg_conn, store, workspace_store

    # 1. Verify & initialize core pgvector schema (`chunks`, `cost_log`, `cache`, `domain_versions`, `eval_runs`)
    con = store.connect(dsn)
    try:
        dbs = [
            r["datname"]
            for r in con.execute("SELECT datname FROM pg_database WHERE datistemplate = false ORDER BY datname").fetchall()
        ]
        ext = [
            r["extname"]
            for r in con.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'").fetchall()
        ]
    finally:
        con.close()

    # 2. Initialize all HeyHR application persistence stores on the isolated local Postgres
    db_store = neon_persistence.NeonPersistenceStore()
    db_store._ensure_ready()
    if db_store._backend != "postgres":
        raise RuntimeError(f"Expected postgres backend for NeonPersistenceStore, got {db_store._backend!r}")

    auth_store = auth.AuthStore()
    auth_store._ensure_ready()
    if auth_store._backend != "postgres":
        raise RuntimeError(f"Expected postgres backend for AuthStore, got {auth_store._backend!r}")
    auth_store.ensure_demo_accounts_seeded()

    ws_store = workspace_store.WorkspaceStore()
    ws_store._ensure_ready()
    if ws_store._backend != "postgres":
        raise RuntimeError(f"Expected postgres backend for WorkspaceStore, got {ws_store._backend!r}")

    comp_store = compliance.ComplianceStore()
    comp_store._ensure_ready()
    if not comp_store._dsn:
        raise RuntimeError("Expected postgres DSN for ComplianceStore, got SQLite fallback")

    # 3. Boot CloudRuntime against the isolated local Postgres so `rag_chunk_embeddings` + `heyhr_policy_state` seed cleanly
    rt = cloud_app.CloudRuntime(db_store=db_store)
    rag_pg_ready = rt.rag._ensure_pg_schema()
    if not rag_pg_ready:
        raise RuntimeError("CloudHybridRAG._ensure_pg_schema() returned False against isolated local Postgres")
    policy_state = db_store.load_policy_state()
    if not policy_state:
        rt.persist_policy_state(updated_by="init_local_dbs")
        policy_state = db_store.load_policy_state()

    # 4. Verify all created tables in public schema (+ Langfuse DB tables)
    with pg_conn.connect_pg(dsn) as pgc:
        tables = [
            r["tablename"]
            for r in pgc.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
            ).fetchall()
        ]
        seqs = [
            r["sequencename"]
            for r in pgc.execute(
                "SELECT sequencename FROM pg_sequences WHERE schemaname = 'public' ORDER BY sequencename"
            ).fetchall()
        ]
        users_count = int(pgc.execute("SELECT COUNT(*) AS c FROM heyhr_users").fetchone()["c"])

    langfuse_dsn = dsn.rsplit("/", 1)[0] + "/langfuse"
    with pg_conn.connect_pg(langfuse_dsn) as lfc:
        langfuse_tables = [
            r["tablename"]
            for r in lfc.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
            ).fetchall()
        ]

    # 5. Verify isolated Redis
    rds = store.connect_redis(redis_url)
    redis_ok = bool(rds.ping())

    report = {
        "status": "ok",
        "postgres_target": "localhost:5433/hr (isolated heyhr-rc)",
        "redis_target": "localhost:6380/0 (isolated heyhr-rc)",
        "redis_ping": redis_ok,
        "databases": dbs,
        "pgvector_enabled": "vector" in ext,
        "rag_pgvector_enabled": bool(rt.rag._pg_has_vector_ext),
        "policy_state_revision": policy_state.get("revision") if policy_state else None,
        "seeded_demo_users": users_count,
        "active_policies": rt.active_domains,
        "handbook_chunks": len(rt.chunks),
        "hr_tables_count": len(tables),
        "hr_tables": tables,
        "hr_sequences": seqs,
        "langfuse_tables_count": len(langfuse_tables),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
