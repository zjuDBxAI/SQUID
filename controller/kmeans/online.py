"""Online publication for incremental maintenance.

Physical replacements are built under fresh names. Readers retain immutable
metadata and selectors in a short MVCC transaction; retirement never waits for
readers and never drops a relation still pinned by an older request.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
import os
import threading
import time
import uuid
import weakref

from psycopg2 import sql
from psycopg2.extensions import TRANSACTION_STATUS_IDLE

from .common import TenantRoute

STATE = 'kmeans_online_state'
RETIRED = 'kmeans_online_retired'
GATE = 2026101801
TABLE_SEED = 2026101802
_request = ContextVar('squid_online_request', default=None)
_bundles = {}
_bundle_lock = threading.RLock()
_available = weakref.WeakKeyDictionary()
_leases = weakref.WeakKeyDictionary()
_telemetry = threading.local()


def telemetry():
    return list(getattr(_telemetry,'events',()))


def record_refresh(kind, error=None):
    if not hasattr(_telemetry,'events'):_telemetry.events=[]
    _telemetry.events.append(dict(kind=kind,ns=time.monotonic_ns(),error=str(error)[:240] if error else None))


def _guard_function(cur):
    cur.execute('''CREATE OR REPLACE FUNCTION kmeans_online_assert_epoch(expected bigint)
        RETURNS boolean LANGUAGE plpgsql STABLE AS $$
        DECLARE actual bigint;
        BEGIN
            SELECT epoch INTO actual FROM kmeans_online_state WHERE singleton=true;
            IF actual IS DISTINCT FROM expected THEN
                RAISE EXCEPTION 'SQUID_STALE_LAYOUT expected %, actual %',expected,actual
                    USING ERRCODE='40001';
            END IF;
            RETURN true;
        END $$''')


def sql_guard():
    pinned=request()
    if pinned is None:return sql.SQL('TRUE')
    return sql.SQL('(SELECT kmeans_online_assert_epoch({}))').format(sql.Literal(pinned['epoch']))


def enabled():
    return os.environ.get('SQUID_ONLINE_MAINTENANCE', '1') == '1'


def request():
    return _request.get()


def tombstone_key(table_name, partition_id):
    return str(table_name) if str(table_name).startswith('sqon_') else str(partition_id)


def _owned(connection):
    from .permission_updates import _OwnedConnection
    return lambda: _OwnedConnection(connection)


def prepare(*, factory):
    """One-time migration, before starting a foreground measurement.

    Existing heaps/indexes are preserved. The physical label column keeps its
    canonical name thereafter; serving-mode changes need no relation DDL.
    """
    from . import storage
    c = factory()
    try:
        with c.cursor() as x:
            x.execute('SELECT to_regclass(%s)', [STATE])
            if x.fetchone()[0]:
                x.execute("SELECT to_regprocedure('kmeans_online_assert_epoch(bigint)')")
                if not x.fetchone()[0]:
                    _guard_function(x)
                    c.commit()
                return
            x.execute(sql.SQL('CREATE TABLE {} (singleton boolean PRIMARY KEY DEFAULT true CHECK(singleton), epoch bigint NOT NULL DEFAULT 0)').format(sql.Identifier(STATE)))
            x.execute(sql.SQL('INSERT INTO {} DEFAULT VALUES').format(sql.Identifier(STATE)))
            _guard_function(x)
            x.execute(sql.SQL('CREATE TABLE {} (table_name text PRIMARY KEY, tombstone_key text NOT NULL, retired_at timestamptz NOT NULL DEFAULT now())').format(sql.Identifier(RETIRED)))
            for table,columns,name in (
                ('permissionassignment','document_id,role_id','idx_squid_update_pa_document_role'),
                ('userroles','role_id,user_id','idx_squid_update_ur_role_user'),
                ('documentblocks','document_id','idx_documentblocks_document_id')):
                x.execute(sql.SQL('CREATE INDEX IF NOT EXISTS {} ON {} ({})').format(sql.Identifier(name),sql.Identifier(table),sql.SQL(columns)))
            x.execute('SELECT table_name FROM kmeans_current_partitions ORDER BY table_name')
            tables = [row[0] for row in x.fetchall()]
            for name in tables:
                _ensure_labels(x, name)
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()
    storage.invalidate_cache()


def _ensure_labels(cur, name):
    cur.execute('SELECT attname FROM pg_attribute WHERE attrelid=%s::regclass AND attnum>0 AND NOT attisdropped', [name])
    columns = {row[0] for row in cur.fetchall()}
    if 'pattern_id' not in columns:
        cur.execute(sql.SQL('ALTER TABLE {} RENAME COLUMN storage_pattern_id TO pattern_id').format(sql.Identifier(name)))


def labels_for_new_table(cur, name):
    if not enabled():
        return
    cur.execute('SELECT to_regclass(%s)', [STATE])
    if cur.fetchone()[0]:
        _ensure_labels(cur, name)


def stage(plan, *, plan_id, old_patterns, old_partitions, old_routes,
          changed_partition_ids, removed_table_names, create_indexes, index_type,
          vector_index_min_vectors, repository):
    from . import storage, update
    started = time.perf_counter()
    changed_ids = set(changed_partition_ids)
    changed = [p for p in plan.partitions if p.partition_id in changed_ids or p.table_name in removed_table_names]
    renamed = {}
    for p in changed:
        renamed[p.partition_id] = storage._safe_identifier('sqon_' + uuid.uuid4().hex[:12] + '_' + p.partition_id)
    plan.partitions[:] = [replace(p,table_name=renamed[p.partition_id]) if p.partition_id in renamed else p
                           for p in plan.partitions]
    changed = [p for p in plan.partitions if p.partition_id in renamed]
    plan.tenant_routes = [replace(r, table_name=renamed.get(r.partition_id, r.table_name)) for r in plan.tenant_routes]
    try:
        for p in changed:
            update.materialize_partition(p, db_connection_factory=repository.db_connection_factory)
        materialize_seconds = time.perf_counter() - started
        started = time.perf_counter()
        if create_indexes and changed:
            update._build_maintenance_indexes(changed, index_type=index_type,
                vector_index_min_vectors=vector_index_min_vectors, parallel=True,
                db_connection_factory=repository.db_connection_factory)
    except Exception:
        c=repository.db_connection_factory()
        try:
            with c.cursor() as x:
                for part in changed:
                    # These unique tables have never appeared in public routes.
                    x.execute(sql.SQL('DROP TABLE IF EXISTS {}').format(sql.Identifier(part.table_name)))
            c.commit()
        finally:c.close()
        raise
    index_seconds = time.perf_counter() - started
    valid = {p.table_name for p in plan.partitions}
    retired = [(p.table_name, tombstone_key(p.table_name, p.partition_id))
               for p in old_partitions if p.table_name not in valid]
    repository._online_pending = dict(plan=plan, plan_id=plan_id,
        old_patterns=old_patterns, old_partitions=old_partitions,
        old_routes=old_routes, retired=retired)
    return dict(partition_metadata_save_seconds=0.0,
        partition_materialize_seconds=materialize_seconds, index_build_seconds=index_seconds,
        stale_partition_drop_seconds=0.0, tombstone_clear_seconds=0.0,
        materialized_partition_count=float(len(changed)),
        requested_changed_partition_id_count=float(len(changed_ids)))


def publish(repository, *, document_ids=()):
    from . import storage, permission_updates
    pending = getattr(repository, '_online_pending', None)
    if pending is None:
        return {}
    c = repository.db_connection_factory()
    started = time.perf_counter()
    try:
        shared = _owned(c)
        counts = storage.save_plan_delta(pending['plan'], plan_id=pending['plan_id'],
            old_patterns=pending['old_patterns'], old_partitions=pending['old_partitions'],
            old_routes=pending['old_routes'], db_connection_factory=shared)
        with c.cursor() as x:
            for name, key in pending['retired']:
                x.execute(sql.SQL('INSERT INTO {}(table_name,tombstone_key) VALUES(%s,%s) ON CONFLICT DO NOTHING').format(sql.Identifier(RETIRED)), [name, key])
        permission_updates.publish_physical_generation(factory=shared, document_ids=document_ids)
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()
    del repository._online_pending
    storage.invalidate_cache()
    return dict(**counts, partition_metadata_save_seconds=time.perf_counter()-started,
                online_publish_seconds=time.perf_counter()-started)


def bump(cur):
    cur.execute(sql.SQL('UPDATE {} SET epoch=epoch+1 WHERE singleton=true').format(sql.Identifier(STATE)))


def collect(*, factory):
    """Opportunistic GC; skip pinned tables and never queue behind queries."""
    c = factory()
    dropped = []
    gate = False
    try:
        with c.cursor() as x:
            x.execute('SELECT pg_try_advisory_lock(%s)', [GATE])
            gate = x.fetchone()[0]
            if not gate:
                return dropped
            x.execute(sql.SQL('SELECT table_name,tombstone_key FROM {} ORDER BY retired_at,table_name').format(sql.Identifier(RETIRED)))
            for name, key in x.fetchall():
                x.execute("SELECT pg_try_advisory_xact_lock(hashtextextended(current_schema()||'.'||%s,%s))", [name, TABLE_SEED])
                if not x.fetchone()[0]:
                    continue
                x.execute('SET LOCAL lock_timeout=\'50ms\'')
                x.execute('SAVEPOINT gc_table')
                try:
                    x.execute(sql.SQL('DROP TABLE IF EXISTS {}').format(sql.Identifier(name)))
                    x.execute('DELETE FROM kmeans_update_tombstones WHERE partition_id=%s', [key])
                    x.execute(sql.SQL('DELETE FROM {} WHERE table_name=%s').format(sql.Identifier(RETIRED)), [name])
                    dropped.append(name)
                except Exception:
                    x.execute('ROLLBACK TO SAVEPOINT gc_table')
                x.execute('RELEASE SAVEPOINT gc_table')
        c.commit()
        return dropped
    finally:
        if gate:
            try:
                c.rollback()
                with c.cursor() as x:
                    x.execute('SELECT pg_advisory_unlock(%s)', [GATE])
                c.commit()
            finally:
                c.close()
        else:
            c.close()


def _bundle(cur, identity, epoch):
    from . import permission_updates as p
    key = (*identity, epoch)
    with _bundle_lock:
        if key in _bundles:
            return _bundles[key]
        cur.execute("SELECT plan_id FROM kmeans_current_plan ORDER BY plan_id DESC LIMIT 1")
        plan_id = cur.fetchone()[0]
        cur.execute('SELECT to_regclass(%s)', [p.STATE])
        active = False
        pe = 0
        docmap = []
        origins = set()
        if cur.fetchone()[0]:
            cur.execute(sql.SQL('SELECT epoch,active FROM {} WHERE singleton=true').format(sql.Identifier(p.STATE)))
            pe, active = cur.fetchone()
            if active:
                cur.execute(sql.SQL('SELECT document_id,origin_pattern_id,current_pattern_id FROM {}').format(sql.Identifier(p.DOCMAP)))
                docmap = cur.fetchall()
                cur.execute(sql.SQL('SELECT pattern_id FROM {}').format(sql.Identifier(p.ORIGIN_IDS)))
                origins = {r[0] for r in cur.fetchall()}
        cur.execute('SELECT partition_id,table_name,vector_count,document_pattern_pairs FROM kmeans_current_partitions WHERE plan_id=%s', [plan_id])
        parts = {pid: (table, n, pairs) for pid, table, n, pairs in cur.fetchall()}
        cur.execute('SELECT pattern_id,vector_count FROM kmeans_current_patterns WHERE plan_id=%s', [plan_id])
        weights = dict(cur.fetchall())
        counts = {}
        if active:
            cur.execute(sql.SQL('SELECT document_id,vector_count FROM {}').format(sql.Identifier(p.COUNTS)))
            counts = dict(cur.fetchall())
        cur.execute('SELECT tenant_id,partition_id,table_name,route_kind,cluster_id,pattern_ids FROM kmeans_current_routes WHERE plan_id=%s ORDER BY tenant_id,route_kind,cluster_id,partition_id', [plan_id])
        routes = {}
        for user, pid, table, kind, cluster, ids in cur.fetchall():
            n = parts[pid][1]
            visible = (sum(counts.get(d, 0) for d, atom in parts[pid][2] if atom in set(ids))
                       if active else sum(weights.get(atom, 0) for atom in ids))
            routes.setdefault(user, []).append(TenantRoute(user, pid, table, kind, cluster, tuple(ids), n, visible))
        bundle = dict(identity=identity, epoch=epoch, context=(*identity, pe, active, plan_id),
            active=active, tables=frozenset(v[0] for v in parts.values()) if active else frozenset(),
            docmap=tuple(docmap), origins=frozenset(origins), selectors={}, routes=routes)
        # Readers retain their bundle object even after it leaves this cache.
        for old in list(_bundles):
            if old[:2] == identity and old != key:
                _bundles.pop(old)
        _bundles[key] = bundle
        return bundle


@contextmanager
def snapshot(cur, user_id):
    """Pin route tables before letting GC proceed; use one MVCC snapshot."""
    if not enabled() or request() is not None:
        yield request()
        return
    c = cur.connection
    if c.get_transaction_status() != TRANSACTION_STATUS_IDLE:
        # Low-level callers may deliberately own a transaction. They retain
        # responsibility for its isolation/lifetime; normal entry points idle.
        yield None
        return
    present = _available.get(c)
    if not present:
        cur.execute('SELECT to_regclass(%s)', [STATE])
        present = cur.fetchone()[0]
        if not c.autocommit:
            c.rollback()
        if present:
            _available[c] = True
    if not present:
        yield None
        return
    gate = False
    token = None
    try:
        cur.execute(sql.SQL('BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY; SELECT current_database(),current_schema(),epoch FROM {} WHERE singleton=true').format(sql.Identifier(STATE)))
        db, schema, epoch = cur.fetchone()
        previous = _leases.get(c)
        if previous is not None and previous['bundle']['identity']==(db,schema) and previous['bundle']['epoch']==epoch:
            bundle=previous['bundle']
        else:
            # Refresh under the short GC gate, with a fresh snapshot. Persistent
            # connections retain table leases across requests in this epoch.
            # The stable path therefore needs no per-request lease SQL.
            c.rollback()
            cur.execute('SELECT pg_advisory_lock_shared(%s)', [GATE])
            gate=True
            if not c.autocommit:c.commit()
            cur.execute(sql.SQL('BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY; SELECT current_database(),current_schema(),epoch FROM {} WHERE singleton=true').format(sql.Identifier(STATE)))
            db,schema,epoch=cur.fetchone()
            bundle=_bundle(cur,(db,schema),epoch)
            names={r.table_name for rs in bundle['routes'].values() for r in rs}
            old_names=previous['tables'] if previous is not None and previous['bundle']['identity']==(db,schema) else set()
            cur.execute("SELECT pg_advisory_lock_shared(hashtextextended(current_schema()||'.'||t,%s)) FROM unnest(%s::text[]) t; "
                        "SELECT pg_advisory_unlock_shared(hashtextextended(current_schema()||'.'||t,%s)) FROM unnest(%s::text[]) t; "
                        "SELECT pg_advisory_unlock_shared(%s)",
                        [TABLE_SEED,sorted(names-old_names),TABLE_SEED,sorted(old_names-names),GATE])
            gate=False
            _leases[c]=dict(bundle=bundle,tables=names)
        token = _request.set(bundle)
        yield bundle
        cur.execute('COMMIT')
    except Exception:
        c.rollback()
        raise
    finally:
        if token is not None:
            _request.reset(token)
        if gate:
            c.rollback()
            cur.execute('SELECT pg_advisory_unlock_shared(%s)', [GATE])
            if not c.autocommit:
                c.commit()


@contextmanager
def statement_snapshot(cur,user_id):
    """Fast path for one ANN SQL statement with an embedded epoch assertion.

    The table lease persists between requests; the SQL statement itself owns
    the MVCC snapshot. Only a stale epoch needs metadata reload/transaction work.
    """
    if not enabled() or request() is not None:
        yield request();return
    c=cur.connection
    previous=_leases.get(c)
    if previous is None:
        with snapshot(cur,user_id) as pinned:
            pass
        previous=_leases.get(c)
    if previous is None:
        yield None;return
    token=_request.set(previous['bundle'])
    try:yield previous['bundle']
    finally:_request.reset(token)


def refresh_statement(cur,user_id):
    with snapshot(cur,user_id):pass
