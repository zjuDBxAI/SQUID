from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
import time
from typing import Optional

from psycopg2 import sql
from psycopg2.extras import execute_values
from tqdm import tqdm

from controller.dynamic_partition.load_result_to_database import _configure_index_session
from services.config import get_db_connection, get_document_vector_dimension, get_maintenance_settings

from .common import (
    KMEANS_PARTITION_TABLE_PREFIX,
    KMeansPartition,
    KMeansPlan,
    PARTITION_TABLE,
    PATTERN_TABLE,
    PLAN_TABLE,
    ROUTE_TABLE,
    TenantRoute,
    UPDATE_ACL_ROLE_TABLE,
    UPDATE_BATCH_TABLE,
    UPDATE_TOMBSTONE_TABLE,
)
from .hybrid_planner import HybridACLKMeansPlanner
from .repository import KMeansRepository

_CACHED_PLAN_SUMMARY: Optional[dict[str, object]] = None
_CACHED_PARTITIONS: Optional[list[KMeansPartition]] = None
_CACHED_TENANT_ROUTES: dict[int, list[TenantRoute]] = {}
_POSTGRES_IDENTIFIER_LIMIT = 63
_PARTITION_BATCH_SIZE = 8192
_DEFAULT_INDEX_MAX_WORKERS = 6
_MATERIALIZE_ADVISORY_LOCK_KEY = 2026051201


def _default_db_connection_factory():
    return get_db_connection()


def _safe_index_name(table_name: str, suffix: str) -> str:
    candidate = f"{table_name}_{suffix}"
    if len(candidate) <= _POSTGRES_IDENTIFIER_LIMIT:
        return candidate
    digest = hashlib.blake2b(candidate.encode("utf-8"), digest_size=8).hexdigest()
    compact_suffix = suffix.replace("_", "")
    return f"idx_{digest}_{compact_suffix}"[:_POSTGRES_IDENTIFIER_LIMIT]


def _safe_identifier(value: str, *, prefix: str = "") -> str:
    candidate = f"{prefix}{value}"
    candidate = "".join(char if char.isalnum() or char == "_" else "_" for char in candidate.lower()).strip("_")
    if not candidate:
        candidate = "partition"
    if len(candidate) <= _POSTGRES_IDENTIFIER_LIMIT:
        return candidate
    digest = hashlib.blake2b(candidate.encode("utf-8"), digest_size=6).hexdigest()
    return f"{candidate[:_POSTGRES_IDENTIFIER_LIMIT - len(digest) - 1]}_{digest}"


def _versioned_partition_name(table_prefix: str, partition_id: str) -> str:
    return _safe_identifier(f"{table_prefix}_{partition_id}")


def _rename_plan_tables(plan: KMeansPlan, table_prefix: str | None) -> KMeansPlan:
    if not table_prefix:
        return plan
    prefix = _safe_identifier(str(table_prefix))
    table_by_partition = {
        str(partition.partition_id): _versioned_partition_name(prefix, str(partition.partition_id))
        for partition in plan.partitions
    }
    id_by_partition = {
        str(partition.partition_id): _safe_identifier(f"{prefix}_{partition.partition_id}")
        for partition in plan.partitions
    }
    renamed_partitions = [
        KMeansPartition(
            partition_id=id_by_partition[str(partition.partition_id)],
            cluster_id=partition.cluster_id,
            partition_kind=partition.partition_kind,
            table_name=table_by_partition[str(partition.partition_id)],
            tenant_ids=partition.tenant_ids,
            pattern_ids=partition.pattern_ids,
            document_ids=partition.document_ids,
            document_pattern_pairs=partition.document_pattern_pairs,
            vector_count=partition.vector_count,
            metadata={**dict(partition.metadata or {}), "versioned_table_prefix": prefix},
        )
        for partition in plan.partitions
    ]
    renamed_routes = [
        TenantRoute(
            tenant_id=route.tenant_id,
            partition_id=id_by_partition.get(str(route.partition_id), route.partition_id),
            table_name=table_by_partition.get(str(route.partition_id), route.table_name),
            route_kind=route.route_kind,
            cluster_id=route.cluster_id,
            pattern_ids=route.pattern_ids,
            partition_vector_count=route.partition_vector_count,
            accessible_vector_count=route.accessible_vector_count,
        )
        for route in plan.tenant_routes
    ]
    metadata = {**dict(plan.metadata or {}), "versioned_table_prefix": prefix}
    return KMeansPlan(
        partitions=renamed_partitions,
        tenant_routes=renamed_routes,
        tenant_to_cluster=plan.tenant_to_cluster,
        patterns=plan.patterns,
        metadata=metadata,
    )


def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    return value


def _json_dumps(value) -> str:
    return json.dumps(_json_safe(value), allow_nan=False)


def _drop_non_constraint_indexes_for_table(cur, table_name: str) -> None:
    cur.execute(
        """
        SELECT index_class.relname
        FROM pg_index idx
        JOIN pg_class table_class ON table_class.oid = idx.indrelid
        JOIN pg_namespace ns ON ns.oid = table_class.relnamespace
        JOIN pg_class index_class ON index_class.oid = idx.indexrelid
        WHERE ns.nspname = current_schema()
          AND table_class.relname = %s
          AND NOT idx.indisprimary
          AND NOT idx.indisunique;
        """,
        [str(table_name)],
    )
    for (index_name,) in cur.fetchall():
        cur.execute(sql.SQL("DROP INDEX IF EXISTS {} CASCADE;").format(sql.Identifier(str(index_name))))


def _recommended_worker_count(task_count: int, *, max_workers: Optional[int] = None) -> int:
    if task_count <= 1:
        return 1
    if max_workers is not None:
        return max(1, min(int(max_workers), int(task_count)))
    cpu_count = max(1, int(os.cpu_count() or 1))
    return max(1, min(int(task_count), _DEFAULT_INDEX_MAX_WORKERS, max(1, cpu_count // 4)))


def invalidate_cache() -> None:
    global _CACHED_PLAN_SUMMARY, _CACHED_PARTITIONS, _CACHED_TENANT_ROUTES
    _CACHED_PLAN_SUMMARY = None
    _CACHED_PARTITIONS = None
    _CACHED_TENANT_ROUTES = {}


def _acquire_materialize_lock(*, db_connection_factory=_default_db_connection_factory):
    conn = db_connection_factory()
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_lock(%s);", [_MATERIALIZE_ADVISORY_LOCK_KEY])
    except Exception:
        conn.close()
        raise
    return conn


def _release_materialize_lock(conn) -> None:
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_unlock(%s);", [_MATERIALIZE_ADVISORY_LOCK_KEY])
    finally:
        conn.close()


def initialize_schema(*, db_connection_factory=_default_db_connection_factory) -> None:
    conn = db_connection_factory()
    try:
        with conn.cursor() as cur:
            from . import online
            if online.enabled():
                cur.execute('SELECT to_regclass(%s)', [online.STATE])
                if cur.fetchone()[0]:
                    return
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {PLAN_TABLE} (
                    plan_id BIGSERIAL PRIMARY KEY,
                    cluster_count INTEGER NOT NULL,
                    tenant_count INTEGER NOT NULL,
                    partition_count INTEGER NOT NULL,
                    document_count BIGINT NOT NULL,
                    vector_count BIGINT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {PARTITION_TABLE} (
                    partition_id TEXT PRIMARY KEY,
                    plan_id BIGINT NOT NULL REFERENCES {PLAN_TABLE}(plan_id) ON DELETE CASCADE,
                    cluster_id INTEGER NOT NULL,
                    partition_kind TEXT NOT NULL DEFAULT 'private',
                    table_name TEXT NOT NULL,
                    document_count BIGINT NOT NULL,
                    vector_count BIGINT NOT NULL,
                    tenant_ids BIGINT[] NOT NULL,
                    pattern_ids BIGINT[] NOT NULL,
                    document_ids BIGINT[] NOT NULL,
                    document_pattern_pairs JSONB NOT NULL DEFAULT '[]'::jsonb,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb
                );
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {PATTERN_TABLE} (
                    pattern_id BIGINT NOT NULL,
                    plan_id BIGINT NOT NULL REFERENCES {PLAN_TABLE}(plan_id) ON DELETE CASCADE,
                    tenant_ids BIGINT[] NOT NULL,
                    document_ids BIGINT[] NOT NULL,
                    document_count BIGINT NOT NULL,
                    vector_count BIGINT NOT NULL,
                    weight DOUBLE PRECISION NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    PRIMARY KEY (plan_id, pattern_id)
                );
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {ROUTE_TABLE} (
                    tenant_id BIGINT NOT NULL,
                    plan_id BIGINT NOT NULL REFERENCES {PLAN_TABLE}(plan_id) ON DELETE CASCADE,
                    cluster_id INTEGER NOT NULL,
                    route_kind TEXT NOT NULL,
                    partition_id TEXT NOT NULL REFERENCES {PARTITION_TABLE}(partition_id) ON DELETE CASCADE,
                    table_name TEXT NOT NULL,
                    pattern_ids BIGINT[] NOT NULL,
                    PRIMARY KEY (plan_id, tenant_id, partition_id)
                );
                """
            )
            cur.execute(
                sql.SQL("ALTER TABLE {} ADD COLUMN IF NOT EXISTS partition_kind TEXT NOT NULL DEFAULT 'private';").format(
                    sql.Identifier(PARTITION_TABLE)
                )
            )
            cur.execute(
                sql.SQL("ALTER TABLE {} ADD COLUMN IF NOT EXISTS route_kind TEXT NOT NULL DEFAULT 'private';").format(
                    sql.Identifier(ROUTE_TABLE)
                )
            )
            cur.execute(
                sql.SQL("ALTER TABLE {} ADD COLUMN IF NOT EXISTS pattern_ids BIGINT[] NOT NULL DEFAULT '{{}}';").format(
                    sql.Identifier(ROUTE_TABLE)
                )
            )
            cur.execute(sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (cluster_id);").format(
                sql.Identifier(f"idx_{ROUTE_TABLE}_cluster"),
                sql.Identifier(ROUTE_TABLE),
            ))
            cur.execute(sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (tenant_id);").format(
                sql.Identifier(f"idx_{ROUTE_TABLE}_tenant"),
                sql.Identifier(ROUTE_TABLE),
            ))
            cur.execute(sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} USING GIN (tenant_ids);").format(
                sql.Identifier(f"idx_{PATTERN_TABLE}_tenant_ids"),
                sql.Identifier(PATTERN_TABLE),
            ))
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {UPDATE_BATCH_TABLE} (
                    batch_id BIGSERIAL PRIMARY KEY,
                    update_count INTEGER NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {UPDATE_TOMBSTONE_TABLE} (
                    partition_id TEXT NOT NULL,
                    block_id BIGINT NOT NULL,
                    document_id BIGINT NOT NULL,
                    pattern_id BIGINT NOT NULL,
                    batch_id BIGINT REFERENCES {UPDATE_BATCH_TABLE}(batch_id) ON DELETE SET NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (partition_id, block_id, document_id)
                );
                """
            )
            cur.execute(sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (partition_id);").format(
                sql.Identifier(f"idx_{UPDATE_TOMBSTONE_TABLE}_partition"),
                sql.Identifier(UPDATE_TOMBSTONE_TABLE),
            ))
            cur.execute(sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (document_id);").format(
                sql.Identifier(f"idx_{UPDATE_TOMBSTONE_TABLE}_document"),
                sql.Identifier(UPDATE_TOMBSTONE_TABLE),
            ))
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {UPDATE_ACL_ROLE_TABLE} (
                    acl_key TEXT PRIMARY KEY,
                    tenant_ids BIGINT[] NOT NULL,
                    role_id BIGINT NOT NULL UNIQUE,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} USING GIN (tenant_ids);").format(
                sql.Identifier(f"idx_{UPDATE_ACL_ROLE_TABLE}_tenant_ids"),
                sql.Identifier(UPDATE_ACL_ROLE_TABLE),
            ))
        conn.commit()
    finally:
        conn.close()


def clear_current_plan(*, db_connection_factory=_default_db_connection_factory) -> None:
    invalidate_cache()
    initialize_schema(db_connection_factory=db_connection_factory)
    conn = db_connection_factory()
    try:
        with conn.cursor() as cur:
            cur.execute(sql.SQL("DELETE FROM {};").format(sql.Identifier(PLAN_TABLE)))
        conn.commit()
    finally:
        conn.close()


def save_plan(
    plan: KMeansPlan,
    *,
    replace_current: bool = True,
    db_connection_factory=_default_db_connection_factory,
) -> int:
    invalidate_cache()
    initialize_schema(db_connection_factory=db_connection_factory)
    conn = db_connection_factory()
    try:
        with conn.cursor() as cur:
            if replace_current:
                cur.execute(sql.SQL("DELETE FROM {};").format(sql.Identifier(PLAN_TABLE)))
            cur.execute(
                sql.SQL(
                    """
                    INSERT INTO {} (
                        cluster_count, tenant_count, partition_count,
                        document_count, vector_count, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                    RETURNING plan_id;
                    """
                ).format(sql.Identifier(PLAN_TABLE)),
                [
                    int(plan.metadata.get("cluster_count", len(plan.partitions))),
                    int(plan.metadata.get("tenant_count", len(plan.tenant_to_cluster))),
                    int(len(plan.partitions)),
                    int(plan.metadata.get("document_count", 0)),
                    int(plan.metadata.get("partition_vector_count", 0)),
                    _json_dumps(plan.metadata),
                ],
            )
            plan_id = int(cur.fetchone()[0])
            pattern_rows = [
                (
                    int(pattern.pattern_id),
                    plan_id,
                    list(pattern.tenant_ids),
                    list(pattern.document_ids),
                    int(pattern.document_count),
                    int(pattern.vector_count),
                    float(pattern.weight),
                    _json_dumps({"score": float(pattern.score), "zone": str(pattern.zone)}),
                )
                for pattern in plan.patterns
            ]
            if pattern_rows:
                execute_values(
                    cur,
                    f"""
                    INSERT INTO {PATTERN_TABLE} (
                        pattern_id, plan_id, tenant_ids, document_ids,
                        document_count, vector_count, weight, metadata
                    )
                    VALUES %s;
                    """,
                    pattern_rows,
                    template="(%s, %s, %s, %s, %s, %s, %s, %s::jsonb)",
                )
            partition_rows = [
                (
                    partition.partition_id,
                    plan_id,
                    int(partition.cluster_id),
                    str(partition.partition_kind),
                    partition.table_name,
                    int(partition.document_count),
                    int(partition.vector_count),
                    list(partition.tenant_ids),
                    list(partition.pattern_ids),
                    list(partition.document_ids),
                    _json_dumps([[int(d), int(p)] for d, p in partition.document_pattern_pairs]),
                    _json_dumps(partition.metadata),
                )
                for partition in plan.partitions
            ]
            if partition_rows:
                execute_values(
                    cur,
                    f"""
                    INSERT INTO {PARTITION_TABLE} (
                        partition_id, plan_id, cluster_id, partition_kind, table_name,
                        document_count, vector_count, tenant_ids, pattern_ids,
                        document_ids, document_pattern_pairs, metadata
                    )
                    VALUES %s;
                    """,
                    partition_rows,
                    template="(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)",
                )
            route_rows = [
                (
                    int(route.tenant_id),
                    plan_id,
                    int(route.cluster_id),
                    str(route.route_kind),
                    str(route.partition_id),
                    str(route.table_name),
                    list(route.pattern_ids),
                )
                for route in plan.tenant_routes
            ]
            if route_rows:
                execute_values(
                    cur,
                    f"""
                    INSERT INTO {ROUTE_TABLE} (
                        tenant_id, plan_id, cluster_id, route_kind,
                        partition_id, table_name, pattern_ids
                    )
                    VALUES %s;
                    """,
                    route_rows,
                )
        conn.commit()
        return plan_id
    finally:
        conn.close()

def save_plan_delta(
    plan: KMeansPlan, *, plan_id: int, old_patterns, old_partitions, old_routes,
    db_connection_factory=_default_db_connection_factory,
) -> dict[str, int]:
    """Persist only changed rows, retaining the active plan and unrelated rows.

    This is exclusively the incremental-update path.  Initial/versioned builds
    continue to use save_plan.  All metadata changes share one transaction.
    """
    previous_patterns = {p.pattern_id: p for p in old_patterns}
    previous_partitions = {p.partition_id: p for p in old_partitions}
    def route_value(r):
        # Vector counts are derived by load_tenant_routes, not stored in routes.
        return (r.tenant_id, r.cluster_id, r.route_kind, r.partition_id,
                r.table_name, tuple(r.pattern_ids))
    previous_routes = {(r.tenant_id, r.partition_id): route_value(r) for r in old_routes}
    patterns = {p.pattern_id: p for p in plan.patterns}
    partitions = {p.partition_id: p for p in plan.partitions}
    routes = {(r.tenant_id, r.partition_id): route_value(r) for r in plan.tenant_routes}
    deleted_patterns = sorted(previous_patterns.keys() - patterns.keys())
    deleted_partitions = sorted(previous_partitions.keys() - partitions.keys())
    deleted_routes = sorted(previous_routes.keys() - routes.keys())
    pattern_rows = [(p.pattern_id, plan_id, list(p.tenant_ids), list(p.document_ids),
                     p.document_count, p.vector_count, p.weight,
                     _json_dumps({"score": float(p.score), "zone": str(p.zone)}))
                    for key, p in patterns.items() if previous_patterns.get(key) != p]
    partition_rows = [(p.partition_id, plan_id, p.cluster_id, p.partition_kind, p.table_name,
                       p.document_count, p.vector_count, list(p.tenant_ids), list(p.pattern_ids),
                       list(p.document_ids), _json_dumps(p.document_pattern_pairs), _json_dumps(p.metadata))
                      for key, p in partitions.items() if previous_partitions.get(key) != p]
    route_rows = [(value[0], plan_id, *value[1:-1], list(value[-1]))
                  for key, value in routes.items() if previous_routes.get(key) != value]
    stats = {"metadata_patterns_upserted": len(pattern_rows),
             "metadata_patterns_deleted": len(deleted_patterns),
             "metadata_partitions_upserted": len(partition_rows),
             "metadata_partitions_deleted": len(deleted_partitions),
             "metadata_routes_upserted": len(route_rows),
             "metadata_routes_deleted": len(deleted_routes)}
    conn = db_connection_factory()
    try:
        with conn.cursor() as cur:
            cur.execute(sql.SQL(
                "UPDATE {} SET cluster_count=%s, tenant_count=%s, partition_count=%s, "
                "document_count=%s, vector_count=%s, metadata=%s::jsonb WHERE plan_id=%s"
            ).format(sql.Identifier(PLAN_TABLE)), [
                int(plan.metadata.get("cluster_count", len(partitions))), len(plan.tenant_to_cluster),
                len(partitions), int(plan.metadata.get("document_count", 0)),
                int(plan.metadata.get("partition_vector_count", 0)), _json_dumps(plan.metadata), plan_id])
            if cur.rowcount != 1:
                raise RuntimeError("Active plan disappeared during incremental update")
            if deleted_routes:
                execute_values(cur, f"DELETE FROM {ROUTE_TABLE} r USING (VALUES %s) AS d(tenant_id, partition_id) "
                               f"WHERE r.plan_id={int(plan_id)} AND r.tenant_id=d.tenant_id AND r.partition_id=d.partition_id",
                               deleted_routes)
            for table, key, values in ((PARTITION_TABLE, "partition_id", deleted_partitions),
                                       (PATTERN_TABLE, "pattern_id", deleted_patterns)):
                if values:
                    cur.execute(sql.SQL("DELETE FROM {} WHERE plan_id=%s AND {}=ANY(%s)").format(
                        sql.Identifier(table), sql.Identifier(key)), [plan_id, values])
            if pattern_rows:
                execute_values(cur, f"""INSERT INTO {PATTERN_TABLE}
                    (pattern_id, plan_id, tenant_ids, document_ids, document_count, vector_count, weight, metadata)
                    VALUES %s ON CONFLICT (plan_id, pattern_id) DO UPDATE SET
                    tenant_ids=EXCLUDED.tenant_ids, document_ids=EXCLUDED.document_ids,
                    document_count=EXCLUDED.document_count, vector_count=EXCLUDED.vector_count,
                    weight=EXCLUDED.weight, metadata=EXCLUDED.metadata""", pattern_rows,
                    template="(%s,%s,%s,%s,%s,%s,%s,%s::jsonb)")
            if partition_rows:
                execute_values(cur, f"""INSERT INTO {PARTITION_TABLE}
                    (partition_id, plan_id, cluster_id, partition_kind, table_name, document_count,
                     vector_count, tenant_ids, pattern_ids, document_ids, document_pattern_pairs, metadata)
                    VALUES %s ON CONFLICT (partition_id) DO UPDATE SET
                    plan_id=EXCLUDED.plan_id, cluster_id=EXCLUDED.cluster_id, partition_kind=EXCLUDED.partition_kind,
                    table_name=EXCLUDED.table_name, document_count=EXCLUDED.document_count,
                    vector_count=EXCLUDED.vector_count, tenant_ids=EXCLUDED.tenant_ids,
                    pattern_ids=EXCLUDED.pattern_ids, document_ids=EXCLUDED.document_ids,
                    document_pattern_pairs=EXCLUDED.document_pattern_pairs, metadata=EXCLUDED.metadata""",
                    partition_rows, template="(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb)")
            if route_rows:
                execute_values(cur, f"""INSERT INTO {ROUTE_TABLE}
                    (tenant_id, plan_id, cluster_id, route_kind, partition_id, table_name, pattern_ids)
                    VALUES %s ON CONFLICT (plan_id, tenant_id, partition_id) DO UPDATE SET
                    cluster_id=EXCLUDED.cluster_id, route_kind=EXCLUDED.route_kind,
                    table_name=EXCLUDED.table_name, pattern_ids=EXCLUDED.pattern_ids""", route_rows)
        conn.commit()
    finally:
        conn.close()
        invalidate_cache()
    return stats


def get_current_plan_summary(*, refresh: bool = False, db_connection_factory=_default_db_connection_factory) -> Optional[dict[str, object]]:
    global _CACHED_PLAN_SUMMARY
    if not refresh and _CACHED_PLAN_SUMMARY is not None:
        return _CACHED_PLAN_SUMMARY
    initialize_schema(db_connection_factory=db_connection_factory)
    conn = db_connection_factory()
    try:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL(
                    """
                    SELECT plan_id, cluster_count, tenant_count, partition_count,
                           document_count, vector_count, metadata
                    FROM {}
                    ORDER BY plan_id DESC
                    LIMIT 1;
                    """
                ).format(sql.Identifier(PLAN_TABLE))
            )
            row = cur.fetchone()
    finally:
        conn.close()
    if row is None:
        _CACHED_PLAN_SUMMARY = None
        return None
    _CACHED_PLAN_SUMMARY = {
        "plan_id": int(row[0]),
        "cluster_count": int(row[1]),
        "tenant_count": int(row[2]),
        "partition_count": int(row[3]),
        "document_count": int(row[4]),
        "vector_count": int(row[5]),
        "metadata": dict(row[6] or {}),
    }
    return _CACHED_PLAN_SUMMARY


def load_current_partitions(*, refresh: bool = False, db_connection_factory=_default_db_connection_factory) -> list[KMeansPartition]:
    global _CACHED_PARTITIONS
    if not refresh and _CACHED_PARTITIONS is not None:
        return _CACHED_PARTITIONS
    plan_summary = get_current_plan_summary(refresh=refresh, db_connection_factory=db_connection_factory)
    if plan_summary is None:
        _CACHED_PARTITIONS = []
        return []
    conn = db_connection_factory()
    try:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL(
                    """
                    SELECT partition_id, cluster_id, partition_kind, table_name, tenant_ids,
                           pattern_ids, document_ids, document_pattern_pairs,
                           vector_count, metadata
                    FROM {}
                    WHERE plan_id = %s
                    ORDER BY cluster_id;
                    """
                ).format(sql.Identifier(PARTITION_TABLE)),
                [int(plan_summary["plan_id"])],
            )
            rows = cur.fetchall()
    finally:
        conn.close()
    partitions: list[KMeansPartition] = []
    for partition_id, cluster_id, partition_kind, table_name, tenant_ids, pattern_ids, document_ids, pairs, vector_count, metadata in rows:
        partitions.append(
            KMeansPartition(
                partition_id=str(partition_id),
                cluster_id=int(cluster_id),
                partition_kind=str(partition_kind),
                table_name=str(table_name),
                tenant_ids=tuple(int(value) for value in (tenant_ids or ())),
                pattern_ids=tuple(int(value) for value in (pattern_ids or ())),
                document_ids=tuple(int(value) for value in (document_ids or ())),
                document_pattern_pairs=tuple((int(left), int(right)) for left, right in (pairs or [])),
                vector_count=int(vector_count),
                metadata=dict(metadata or {}),
            )
        )
    _CACHED_PARTITIONS = partitions
    return partitions


def load_tenant_routes(tenant_id: int, *, refresh: bool = False, db_connection_factory=_default_db_connection_factory) -> list[TenantRoute]:
    from . import permission_updates,online
    pinned=online.request()
    if pinned is not None:return list(pinned['routes'].get(int(tenant_id),()))
    permission_updates.synchronize(factory=db_connection_factory)
    global _CACHED_TENANT_ROUTES
    tenant_id = int(tenant_id)
    if not refresh and tenant_id in _CACHED_TENANT_ROUTES:
        return _CACHED_TENANT_ROUTES[tenant_id]
    plan_summary = get_current_plan_summary(refresh=refresh, db_connection_factory=db_connection_factory)
    if plan_summary is None:
        _CACHED_TENANT_ROUTES[tenant_id] = []
        return []
    conn = db_connection_factory()
    try:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL(
                    """
                    SELECT
                        r.tenant_id,
                        r.partition_id,
                        r.table_name,
                        r.route_kind,
                        r.cluster_id,
                        r.pattern_ids,
                        p.vector_count AS partition_vector_count,
                        COALESCE(SUM(ap.vector_count), 0)::BIGINT AS accessible_vector_count
                    FROM {} r
                    JOIN {} p
                      ON p.plan_id = r.plan_id
                     AND p.partition_id = r.partition_id
                    LEFT JOIN {} ap
                      ON ap.plan_id = r.plan_id
                     AND ap.pattern_id = ANY(r.pattern_ids)
                    WHERE r.plan_id = %s
                      AND r.tenant_id = %s
                    GROUP BY
                        r.tenant_id, r.partition_id, r.table_name, r.route_kind,
                        r.cluster_id, r.pattern_ids, p.vector_count
                    ORDER BY r.route_kind, r.cluster_id, r.partition_id;
                    """
                ).format(
                    sql.Identifier(ROUTE_TABLE),
                    sql.Identifier(PARTITION_TABLE),
                    sql.Identifier(PATTERN_TABLE),
                ),
                [int(plan_summary["plan_id"]), int(tenant_id)],
            )
            rows = cur.fetchall()
    finally:
        conn.close()
    routes = [
        TenantRoute(
            tenant_id=int(row[0]),
            partition_id=str(row[1]),
            table_name=str(row[2]),
            route_kind=str(row[3]),
            cluster_id=int(row[4]),
            pattern_ids=tuple(int(value) for value in (row[5] or ())),
            partition_vector_count=int(row[6] or 0),
            accessible_vector_count=int(row[7] or 0),
        )
        for row in rows
    ]
    routes=permission_updates.correct_route_counts(routes,
        load_current_partitions(db_connection_factory=db_connection_factory),factory=db_connection_factory)
    _CACHED_TENANT_ROUTES[tenant_id] = routes
    return routes


def load_tenant_pattern_ids(tenant_id: int, *, db_connection_factory=_default_db_connection_factory) -> tuple[int, ...]:
    plan_summary = get_current_plan_summary(db_connection_factory=db_connection_factory)
    if plan_summary is None:
        return ()
    conn = db_connection_factory()
    try:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL(
                    """
                    SELECT pattern_id
                    FROM {}
                    WHERE plan_id = %s
                      AND tenant_ids @> ARRAY[%s]::BIGINT[]
                    ORDER BY pattern_id;
                    """
                ).format(sql.Identifier(PATTERN_TABLE)),
                [int(plan_summary["plan_id"]), int(tenant_id)],
            )
            return tuple(int(row[0]) for row in cur.fetchall())
    finally:
        conn.close()


def list_materialized_partition_tables(*, db_connection_factory=_default_db_connection_factory) -> list[str]:
    conn = db_connection_factory()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = current_schema()
                  AND tablename LIKE %s
                ORDER BY tablename;
                """,
                [f"{KMEANS_PARTITION_TABLE_PREFIX}%"],
            )
            return [str(row[0]) for row in cur.fetchall()]
    finally:
        conn.close()


def list_current_plan_partition_tables(*, db_connection_factory=_default_db_connection_factory) -> list[str]:
    plan_summary = get_current_plan_summary(db_connection_factory=db_connection_factory)
    if plan_summary is None:
        return []
    conn = db_connection_factory()
    try:
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL(
                    """
                    SELECT table_name
                    FROM {}
                    WHERE plan_id = %s
                    ORDER BY cluster_id, partition_id;
                    """
                ).format(sql.Identifier(PARTITION_TABLE)),
                [int(plan_summary["plan_id"])],
            )
            return [str(row[0]) for row in cur.fetchall()]
    finally:
        conn.close()


def materialize_partition(partition: KMeansPartition, *, db_connection_factory=_default_db_connection_factory) -> str:
    conn = db_connection_factory()
    vector_dimension = get_document_vector_dimension()
    try:
        with conn.cursor() as cur:
            cur.execute(sql.SQL("DROP TABLE IF EXISTS {} CASCADE;").format(sql.Identifier(partition.table_name)))
            cur.execute(
                sql.SQL(
                    """
                    CREATE TABLE {} (
                        block_id BIGINT NOT NULL,
                        document_id INT NOT NULL REFERENCES Documents(document_id),
                        pattern_id INT NOT NULL,
                        block_content BYTEA NOT NULL,
                        vector VECTOR({dimension}),
                        PRIMARY KEY (block_id, document_id)
                    );
                    """
                ).format(sql.Identifier(partition.table_name), dimension=sql.SQL(str(vector_dimension)))
            )
            from . import online
            online.labels_for_new_table(cur,partition.table_name)
            cur.execute(
                """
                CREATE TEMP TABLE IF NOT EXISTS temp_kmeans_partition_document_patterns (
                    document_id BIGINT NOT NULL,
                    pattern_id BIGINT NOT NULL
                ) ON COMMIT DROP;
                """
            )
            cur.execute("TRUNCATE TABLE temp_kmeans_partition_document_patterns;")
            execute_values(
                cur,
                """
                INSERT INTO temp_kmeans_partition_document_patterns (document_id, pattern_id)
                VALUES %s;
                """,
                [(int(document_id), int(pattern_id)) for document_id, pattern_id in partition.document_pattern_pairs],
                page_size=_PARTITION_BATCH_SIZE,
            )
            cur.execute(
                sql.SQL(
                    """
                    INSERT INTO {} (block_id, document_id, pattern_id, block_content, vector)
                    SELECT db.block_id, db.document_id, tkp.pattern_id, db.block_content, db.vector
                    FROM documentblocks db
                    JOIN temp_kmeans_partition_document_patterns tkp
                      ON tkp.document_id = db.document_id;
                    """
                ).format(sql.Identifier(partition.table_name))
            )
        conn.commit()
        return partition.table_name
    finally:
        conn.close()


def drop_stale_materialized_partitions(valid_table_names: set[str], *, db_connection_factory=_default_db_connection_factory) -> None:
    existing = set(list_materialized_partition_tables(db_connection_factory=db_connection_factory))
    for table_name in sorted(existing - set(valid_table_names)):
        conn = db_connection_factory()
        try:
            with conn.cursor() as cur:
                cur.execute(sql.SQL("DROP TABLE IF EXISTS {} CASCADE;").format(sql.Identifier(table_name)))
            conn.commit()
        finally:
            conn.close()


def materialize_plan(
    plan: KMeansPlan,
    *,
    create_indexes: bool = False,
    index_type: str = "squidhnsw",
    show_progress: bool = True,
    replace_current: bool = True,
    drop_stale: bool = True,
    db_connection_factory=_default_db_connection_factory,
) -> KMeansPlan:
    print("[kmeans][materialize] waiting for global materialization lock...", flush=True)
    lock_conn = _acquire_materialize_lock(db_connection_factory=db_connection_factory)
    print("[kmeans][materialize] acquired global materialization lock", flush=True)
    try:
        print(f"[kmeans][materialize] saving metadata for {len(plan.partitions)} partitions...", flush=True)
        save_plan(plan, replace_current=replace_current, db_connection_factory=db_connection_factory)
        valid_table_names = {str(partition.table_name) for partition in plan.partitions}
        if drop_stale:
            drop_stale_materialized_partitions(valid_table_names, db_connection_factory=db_connection_factory)
        iterator = tqdm(
            list(enumerate(plan.partitions, start=1)),
            desc="KMeans materialize partitions",
            unit="partition",
            disable=not show_progress,
        )
        for index, partition in iterator:
            started_at = time.time()
            table_name = materialize_partition(partition, db_connection_factory=db_connection_factory)
            elapsed = time.time() - started_at
            print(
                f"[kmeans][materialize] [{index}/{len(plan.partitions)}] materialized {table_name} in {elapsed:.2f}s",
                flush=True,
            )
        if create_indexes:
            if replace_current:
                create_indexes_for_materialized_partitions(index_type=index_type, db_connection_factory=db_connection_factory)
            else:
                for table_name in sorted(valid_table_names):
                    create_index_for_partition(table_name, index_type=index_type, db_connection_factory=db_connection_factory)
        invalidate_cache()
        return plan
    finally:
        _release_materialize_lock(lock_conn)


def create_index_for_partition(
    table_name: str,
    index_type: str = "squidhnsw",
    *,
    hnsw_m: int = 16,
    hnsw_ef_construction: int = 64,
    disable_sync_commit: bool = True,
    db_connection_factory=_default_db_connection_factory,
) -> None:
    conn = db_connection_factory()
    try:
        with conn.cursor() as cur:
            _configure_index_session(cur, disable_sync_commit=disable_sync_commit, hnsw_threads=None)
            cur.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (pattern_id);").format(
                    sql.Identifier(_safe_index_name(table_name, "pattern_idx")),
                    sql.Identifier(table_name),
                )
            )
            cur.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (pattern_id, document_id);").format(
                    sql.Identifier(_safe_index_name(table_name, "pattern_document_idx")),
                    sql.Identifier(table_name),
                )
            )
            normalized_index_type = index_type.lower()
            if normalized_index_type in {"hnsw", "squidhnsw"}:
                include_clause = sql.SQL(" INCLUDE (pattern_id)") if normalized_index_type == "squidhnsw" else sql.SQL("")
                cur.execute(
                    sql.SQL(
                        """
                        CREATE INDEX IF NOT EXISTS {}
                        ON {} USING {} (vector vector_l2_ops){}
                        WITH (m = {m}, ef_construction = {ef});
                        """
                    ).format(
                        sql.Identifier(_safe_index_name(table_name, "vector_idx")),
                        sql.Identifier(table_name),
                        sql.SQL(normalized_index_type),
                        include_clause,
                        m=sql.Literal(int(hnsw_m)),
                        ef=sql.Literal(int(hnsw_ef_construction)),
                    )
                )
            elif normalized_index_type == "ivfflat":
                cur.execute(
                    sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} USING ivfflat (vector vector_l2_ops);").format(
                        sql.Identifier(_safe_index_name(table_name, "vector_idx")),
                        sql.Identifier(table_name),
                    )
                )
            else:
                raise ValueError(f"Unsupported index_type: {index_type}")
        conn.commit()
    finally:
        conn.close()


def _create_index_for_partition_timed(table_name: str, index_type: str) -> tuple[str, float]:
    started_at = time.time()
    create_index_for_partition(table_name, index_type=index_type)
    return table_name, time.time() - started_at


def create_indexes_for_materialized_partitions(
    index_type: str = "squidhnsw",
    *,
    parallel: bool = True,
    max_workers: Optional[int] = None,
    db_connection_factory=_default_db_connection_factory,
) -> None:
    maintenance_settings = get_maintenance_settings()
    table_names = list_current_plan_partition_tables(db_connection_factory=db_connection_factory)
    if not table_names:
        table_names = list_materialized_partition_tables(db_connection_factory=db_connection_factory)
    print(
        "KMeans partition index build: PostgreSQL parameters set: maintenance_work_mem = "
        f"{maintenance_settings['maintenance_work_mem_gb']}GB, "
        f"max_parallel_maintenance_workers = {maintenance_settings['max_parallel_maintenance_workers']}",
        flush=True,
    )
    if not table_names:
        print("KMeans partition index build: no materialized partitions found. Skipping.", flush=True)
        return
    worker_count = _recommended_worker_count(len(table_names), max_workers=max_workers)
    ordered_table_names = sorted(table_names)
    if parallel and worker_count > 1 and db_connection_factory is _default_db_connection_factory:
        print(f"KMeans partition index build: creating {index_type} indexes with {worker_count} workers.", flush=True)
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(_create_index_for_partition_timed, table_name, index_type): table_name
                for table_name in ordered_table_names
            }
            for index, future in enumerate(as_completed(futures), start=1):
                table_name, elapsed = future.result()
                print(f"KMeans partition index build: [{index}/{len(ordered_table_names)}] finished {table_name} in {elapsed:.2f}s", flush=True)
        return
    for index, table_name in enumerate(ordered_table_names, start=1):
        started_at = time.time()
        create_index_for_partition(table_name, index_type=index_type, db_connection_factory=db_connection_factory)
        elapsed = time.time() - started_at
        print(f"KMeans partition index build: [{index}/{len(ordered_table_names)}] finished {table_name} in {elapsed:.2f}s", flush=True)


def _create_index_for_partition_object_timed(partition: KMeansPartition, index_type: str) -> tuple[str, float]:
    started_at = time.time()
    create_index_for_partition(str(partition.table_name), index_type=index_type)
    return str(partition.table_name), time.time() - started_at


def create_indexes_for_partitions(
    partitions: list[KMeansPartition],
    *,
    index_type: str = "squidhnsw",
    vector_index_min_vectors: int = 0,
    parallel: bool = True,
    max_workers: Optional[int] = None,
    db_connection_factory=_default_db_connection_factory,
) -> None:
    eligible = [
        partition
        for partition in partitions
        if int(partition.vector_count) >= int(vector_index_min_vectors)
    ]
    if not eligible:
        return
    worker_count = _recommended_worker_count(len(eligible), max_workers=max_workers)
    if parallel and worker_count > 1 and db_connection_factory is _default_db_connection_factory:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(_create_index_for_partition_object_timed, partition, index_type): partition
                for partition in eligible
            }
            for future in as_completed(futures):
                future.result()
        return
    for partition in eligible:
        create_index_for_partition(
            str(partition.table_name),
            index_type=index_type,
            db_connection_factory=db_connection_factory,
        )


def drop_vector_indexes_below_threshold(
    partitions: list[KMeansPartition],
    *,
    vector_index_min_vectors: int,
    db_connection_factory=_default_db_connection_factory,
) -> None:
    small_tables = [
        str(partition.table_name)
        for partition in partitions
        if int(partition.vector_count) < int(vector_index_min_vectors)
    ]
    if not small_tables:
        return
    conn = db_connection_factory()
    try:
        with conn.cursor() as cur:
            for table_name in small_tables:
                cur.execute(
                    sql.SQL("DROP INDEX IF EXISTS {} CASCADE;").format(
                        sql.Identifier(_safe_index_name(table_name, "vector_idx"))
                    )
                )
        conn.commit()
    finally:
        conn.close()


def drop_indexes_for_materialized_partitions(*, db_connection_factory=_default_db_connection_factory) -> None:
    conn = db_connection_factory()
    try:
        with conn.cursor() as cur:
            table_names = list_current_plan_partition_tables(db_connection_factory=db_connection_factory)
            if not table_names:
                table_names = list_materialized_partition_tables(db_connection_factory=db_connection_factory)
            for table_name in table_names:
                cur.execute(
                    """
                    SELECT index_class.relname
                    FROM pg_index idx
                    JOIN pg_class table_class ON table_class.oid = idx.indrelid
                    JOIN pg_namespace ns ON ns.oid = table_class.relnamespace
                    JOIN pg_class index_class ON index_class.oid = idx.indexrelid
                    WHERE ns.nspname = current_schema()
                      AND table_class.relname = %s
                      AND NOT idx.indisprimary
                      AND NOT idx.indisunique;
                    """,
                    [str(table_name)],
                )
                for (index_name,) in cur.fetchall():
                    cur.execute(sql.SQL("DROP INDEX IF EXISTS {} CASCADE;").format(sql.Identifier(str(index_name))))
        conn.commit()
    finally:
        conn.close()


def build_and_materialize_kmeans_plan(
    *,
    cluster_count: int = 30,
    private_cluster_count: Optional[int] = None,
    shared_cluster_count: int = 5,
    shared_score_ratio: float = 0.10,
    shared_route_limit: int = 3,
    private_replication_budget_ratio: float = 0.0,
    ef_search: int | None = None,
    embedding_dim: Optional[int] = None,
    document_limit: Optional[int] = None,
    query_dataset_path: Optional[str] = None,
    create_indexes: bool = False,
    index_type: str = "squidhnsw",
    show_progress: bool = True,
    enable_split: bool = True,
    private_edge_top_d: int = 32,
    table_prefix: str | None = None,
    replace_current: bool = True,
    drop_stale: bool = True,
    db_connection_factory=_default_db_connection_factory,
) -> KMeansPlan:
    print("[kmeans][planner] loading ACL rows...", flush=True)
    repository = KMeansRepository(db_connection_factory=db_connection_factory)
    acl_rows = repository.fetch_acl_rows(document_limit=document_limit)
    print(f"[kmeans][planner] loaded {len(acl_rows)} ACL rows", flush=True)
    effective_private_cluster_count = int(private_cluster_count) if private_cluster_count is not None else int(cluster_count)
    planner = HybridACLKMeansPlanner()
    print(
        "[kmeans][planner] building cost-guided two-zone split plan: "
        f"private_clusters={int(effective_private_cluster_count)}, "
        f"shared_clusters={int(shared_cluster_count)}, "
        f"shared_score_ratio={float(shared_score_ratio):.4f}, "
        f"shared_route_limit={int(shared_route_limit)}, "
        f"private_replication_budget_ratio={float(private_replication_budget_ratio):.4f}, "
        f"cost_ef={'trained_recall_model' if ef_search is None else int(ef_search)}, "
        f"enable_split={bool(enable_split)}, "
        f"private_edge_top_d={int(private_edge_top_d)}",
        flush=True,
    )
    plan = planner.build_plan(
        acl_rows,
        private_cluster_count=int(effective_private_cluster_count),
        shared_cluster_count=int(shared_cluster_count),
        shared_score_ratio=float(shared_score_ratio),
        shared_route_limit=int(shared_route_limit),
        private_replication_budget_ratio=float(private_replication_budget_ratio),
        ef_search=None if ef_search is None else int(ef_search),
        embedding_dim=embedding_dim,
        query_dataset_path=query_dataset_path,
        show_progress=show_progress,
        enable_split=bool(enable_split),
        private_edge_top_d=int(private_edge_top_d),
    )
    plan = _rename_plan_tables(plan, table_prefix)
    print(
        f"[kmeans][planner] built {len(plan.partitions)} partitions; "
        f"memory_replication_factor={float(plan.metadata.get('memory_replication_factor', 0.0)):.4f}",
        flush=True,
    )
    return materialize_plan(
        plan,
        create_indexes=create_indexes,
        index_type=index_type,
        show_progress=show_progress,
        replace_current=replace_current,
        drop_stale=drop_stale,
        db_connection_factory=db_connection_factory,
    )
