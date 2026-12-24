"""Permission-only updates preserve physical copies; logical ACL/routes change atomically.

Default strategy: revoke origin inheritance + grant existing-copy reuse.
No sparse overrides, additional replicas, or change to the original memory budget.
"""
from collections import defaultdict
from dataclasses import replace
import time
import threading
from functools import wraps
from psycopg2 import sql
from psycopg2.extras import execute_values
from services.config import get_db_connection
from controller.kmeans import update,storage
from controller.kmeans.common import KMeansPartition,KMeansPlan,TenantRoute

DOCMAP='kmeans_permission_document_patterns'
COUNTS='kmeans_permission_document_counts'
ORIGIN_IDS='kmeans_permission_origin_patterns'
STATE='kmeans_permission_state'
STORAGE_COLUMN='storage_pattern_id'
_docmap=None
_origin_ids=None
_selectors={}
_cache_generation=0
_context=None
_online_ready=False
_tables=set()
_context_lock=threading.RLock()

def _serialize_query_context(function):
    @wraps(function)
    def synchronized(*args,**kwargs):
        with _context_lock:return function(*args,**kwargs)
    return synchronized

class InheritanceNotApplicable(ValueError):
    """The original physical repair is required to keep coverage or budget."""

def initialize(*,inherit=True,factory=get_db_connection,reset=False):
    c=factory()
    try:
        with c.cursor() as x:
            if inherit:
                x.execute(sql.SQL('CREATE TABLE IF NOT EXISTS {} (singleton boolean PRIMARY KEY DEFAULT true CHECK(singleton),epoch bigint NOT NULL DEFAULT 0,active boolean NOT NULL DEFAULT false)').format(sql.Identifier(STATE)))
                x.execute(sql.SQL('INSERT INTO {}(singleton) VALUES(true) ON CONFLICT DO NOTHING').format(sql.Identifier(STATE)))
                x.execute('SELECT EXISTS(SELECT 1 FROM pg_attribute WHERE attrelid=%s::regclass AND attname=%s AND NOT attisdropped)',[STATE,'counts_plan_id'])
                if not x.fetchone()[0]:x.execute(sql.SQL('ALTER TABLE {} ADD COLUMN counts_plan_id bigint').format(sql.Identifier(STATE)))
                x.execute(sql.SQL('CREATE TABLE IF NOT EXISTS {} (document_id integer PRIMARY KEY REFERENCES documents(document_id),origin_pattern_id bigint NOT NULL,current_pattern_id bigint NOT NULL)').format(sql.Identifier(DOCMAP)))
                x.execute(sql.SQL('CREATE TABLE IF NOT EXISTS {} (document_id integer PRIMARY KEY,vector_count bigint NOT NULL)').format(sql.Identifier(COUNTS)))
                if reset:
                    for name in (DOCMAP,):
                        x.execute(sql.SQL('DELETE FROM {}').format(sql.Identifier(name)))
                    x.execute('SELECT to_regclass(%s)',[ORIGIN_IDS])
                    if x.fetchone()[0]:x.execute(sql.SQL('DELETE FROM {}').format(sql.Identifier(ORIGIN_IDS)))
                x.execute('SELECT max(plan_id) FROM kmeans_current_plan');plan_id=x.fetchone()[0]
                x.execute(sql.SQL('SELECT counts_plan_id FROM {} WHERE singleton=true').format(sql.Identifier(STATE)))
                if x.fetchone()[0]!=plan_id:
                    x.execute(sql.SQL('DELETE FROM {}').format(sql.Identifier(COUNTS)))
                x.execute(sql.SQL('SELECT EXISTS(SELECT 1 FROM {})').format(sql.Identifier(COUNTS)))
                if not x.fetchone()[0]:
                    x.execute(sql.SQL('INSERT INTO {} SELECT document_id,count(*) FROM documentblocks GROUP BY document_id').format(sql.Identifier(COUNTS)))
                x.execute(sql.SQL('UPDATE {} SET counts_plan_id=%s WHERE singleton=true').format(sql.Identifier(STATE)),[plan_id])
        c.commit()
    finally:c.close()
    from . import online
    if inherit and not online.enabled():
        # Catalog-only rename: untouched heap/vector index rows. The default
        # physical-pattern query fails closed without the shared query source.
        parts=storage.load_current_partitions(refresh=True,db_connection_factory=factory)
        c=factory()
        try:
            with c.cursor() as x:
                for p in parts:
                    x.execute('SELECT EXISTS(SELECT 1 FROM pg_attribute WHERE attrelid=%s::regclass AND attname=%s AND NOT attisdropped)',[p.table_name,'pattern_id'])
                    if x.fetchone()[0]:
                        x.execute(sql.SQL('ALTER TABLE {} RENAME COLUMN pattern_id TO storage_pattern_id').format(sql.Identifier(p.table_name)))
            c.commit()
        finally:c.close()
        initialize_origin_ids(factory=factory)
    elif inherit:
        initialize_origin_ids(factory=factory)

def initialize_origin_ids(*,factory=get_db_connection):
    """One-time bootstrap outside maintenance and QPS; physical labels are immutable."""
    c=factory()
    try:
        with c.cursor() as x:
            x.execute(sql.SQL('CREATE TABLE IF NOT EXISTS {} (pattern_id bigint PRIMARY KEY)').format(sql.Identifier(ORIGIN_IDS)))
            x.execute(sql.SQL('SELECT EXISTS(SELECT 1 FROM {})').format(sql.Identifier(ORIGIN_IDS)))
            present=x.fetchone()[0]
        if not present:
            ids=set()
            from . import online
            parts=storage.load_current_partitions(refresh=True,db_connection_factory=factory)
            if online.enabled():
                # A missing origin catalog is initialized only from a canonical
                # published layout, before applying new permission inheritance.
                # Tombstoned obsolete labels need not become eligible tokens.
                ids={pid for part in parts for pid in part.pattern_ids}
            else:
                for part in parts:
                    with c.cursor() as x:
                        x.execute(sql.SQL('SELECT DISTINCT storage_pattern_id FROM {}').format(sql.Identifier(part.table_name)))
                        ids.update(r[0] for r in x.fetchall())
            with c.cursor() as x:
                execute_values(x,sql.SQL('INSERT INTO {} VALUES %s ON CONFLICT DO NOTHING').format(sql.Identifier(ORIGIN_IDS)).as_string(x),[(pid,) for pid in sorted(ids)])
        c.commit()
    finally:c.close()

class _OwnedConnection:
    """Metadata/permission helpers share one caller-owned transaction."""
    def __init__(self,c):self.c=c
    def cursor(self,*a,**kw):return self.c.cursor(*a,**kw)
    def commit(self):pass
    def close(self):pass
    def rollback(self):self.c.rollback()
    def __getattr__(self,k):return getattr(self.c,k)

def apply_inherited(items,*,factory=get_db_connection,tau_del=0.2,enable_maintenance=True):
    started=time.perf_counter()
    items=[e if isinstance(e,update.KMeansUpdateItem) else update.KMeansUpdateItem.from_mapping(e) for e in items]
    if not items:raise ValueError('Permission events required')
    if not all(e.operation.lower() in {'acl_update','update_acl','grant','acl_grant','revoke','acl_revoke'} and not e.vectors and e.source_document_id is None for e in items):
        raise ValueError('Inherited path accepts permission-only complete effective ACL updates')
    repo=update.KMeansUpdateRepository(db_connection_factory=factory)
    summary=storage.get_current_plan_summary(refresh=True,db_connection_factory=factory)
    old_patterns=repo.fetch_current_patterns();old_parts=storage.load_current_partitions(refresh=True,db_connection_factory=factory)
    old_routes=repo.fetch_current_routes();old_map=update._document_pattern_map(old_patterns)
    if enable_maintenance:
        dead=repo.tombstone_counts()
        if any(dead.get(p.partition_id,0)/max(1,p.vector_count+dead.get(p.partition_id,0))>=tau_del for p in old_parts):
            raise InheritanceNotApplicable('Existing tombstones require the original compaction policy')
    touched={e.document_id for e in items};counts=repo.fetch_document_vector_counts(touched)
    before=repo.fetch_document_tenant_ids(touched)
    c=factory();shared=lambda:_OwnedConnection(c)
    transaction_repo=update.KMeansUpdateRepository(db_connection_factory=shared)
    try:
        apply_started=time.perf_counter()
        # Serialize inherited writers before reading/publishing their plan.
        initialize(factory=shared,reset='permission_reuse' not in (summary.get('metadata',{}) or {}))
        batch_id=transaction_repo.create_batch(items)
        if all(e.operation.lower() in {'grant','acl_grant','revoke','acl_revoke'} for e in items):
            transaction_repo.apply_permission_batch(items)
        elif len(touched)==len(items):
            transaction_repo.apply_independent_data_batch(items)
        else:
            for e in items:
                if e.operation.lower() in {'grant','acl_grant'}:
                    transaction_repo.grant_document_roles(e.document_id,e.role_ids)
                elif e.operation.lower() in {'revoke','acl_revoke'}:
                    transaction_repo.revoke_document_roles(e.document_id,e.role_ids)
                else:
                    transaction_repo.replace_document_acl(e.document_id,role_ids=e.role_ids,tenant_ids=e.tenant_ids)
        after=transaction_repo.fetch_document_tenant_ids(touched)
        apply_seconds=time.perf_counter()-apply_started
        maintenance_started=time.perf_counter()
        metadata=dict(summary.get('metadata',{}) or {})
        patterns=update._refresh_patterns_incremental(transaction_repo,old_patterns,touched,counts,
            next_pattern_id=max(max((p.pattern_id for p in old_patterns),default=0)+1,int(metadata.get('update_next_pattern_id',1))),
            weight_tenant_count=int(metadata.get('update_weight_tenant_count',summary['tenant_count'])))
        by_id={p.pattern_id:p for p in patterns};doc_map=update._document_pattern_map(patterns)
        with c.cursor() as x:
            x.execute(sql.SQL('SELECT document_id,vector_count FROM {}').format(sql.Identifier(COUNTS)))
            all_counts=dict(x.fetchall())
            assert all(counts.get(d,0)==all_counts.get(d,0) for d in touched)
            x.execute(sql.SQL('SELECT document_id,origin_pattern_id FROM {} WHERE document_id=ANY(%s)').format(sql.Identifier(DOCMAP)),[sorted(touched)])
            origins=dict(x.fetchall())
            rows=[(d,origins.get(d,old_map.get(d,0)),doc_map.get(d,0)) for d in sorted(touched)]
            execute_values(x,sql.SQL('INSERT INTO {} (document_id,origin_pattern_id,current_pattern_id) VALUES %s ON CONFLICT(document_id) DO UPDATE SET current_pattern_id=EXCLUDED.current_pattern_id').format(sql.Identifier(DOCMAP)).as_string(x),rows)
        # Exact fragments: same logical ACL and same physical-copy locations.
        # All members have identical coverage behavior. Weighted fragment bits
        # avoid a dictionary of document-sized one-hot integers (quadratic space).
        doc_parts=defaultdict(set)
        for p in old_parts:
            for d in p.document_ids:doc_parts[d].add(p.partition_id)
        fragment_counts=defaultdict(int)
        for d,pid in doc_map.items():
            fragment_counts[(pid,tuple(sorted(doc_parts[d])))]+=all_counts[d]
        fragments=sorted(fragment_counts)
        weights=[fragment_counts[key] for key in fragments]
        req=defaultdict(int)
        part_bits={p.partition_id:0 for p in old_parts}
        for i,(pattern_id,locations) in enumerate(fragments):
            bit=1<<i
            for u in by_id[pattern_id].tenant_ids:req[u]|=bit
            for pid in locations:part_bits[pid]|=bit
        parts_by_id={p.partition_id:p for p in old_parts}
        old_user_routes=defaultdict(set)
        for r in old_routes:old_user_routes[r.tenant_id].add(r.partition_id)
        routes=[];tenant_patterns=defaultdict(dict)
        def bit_indices(bits):
            while bits:
                b=bits&-bits;yield b.bit_length()-1;bits^=b
        def cover(ids):
            bits=0
            for pid in ids:bits|=part_bits[pid]
            return bits
        count_cache={}
        def vector_count(bits):
            if bits not in count_cache:count_cache[bits]=sum(weights[i] for i in bit_indices(bits))
            return count_cache[bits]
        recipients={u for d in touched for u in set(after.get(d,()))-set(before.get(d,()))}
        for u,required in sorted(req.items()):
            ids={pid for pid in old_user_routes[u] if part_bits[pid]&required}
            missing=required&~cover(ids)
            while missing:
                candidates=set().union(*(fragments[i][1] for i in bit_indices(missing)))
                if not candidates:
                    raise InheritanceNotApplicable('Newly visible document has no existing physical copy')
                def rank(pid):
                    new=vector_count(part_bits[pid]&missing)
                    accessible=vector_count(part_bits[pid]&required)
                    cost=update.estimate_partition_query_cost(partition_vectors=parts_by_id[pid].vector_count,
                        accessible_vectors=accessible,tenant_weight=1.0,ef_search=update._ef_search(summary),use_adaptive_ef=True)
                    return cost/max(1,new),cost,pid
                chosen=min(candidates,key=rank);ids.add(chosen);missing&=~part_bits[chosen]
            # Recipient-only removal of redundant existing routes; revoke never
            # adds a vector copy or requires a new partition to preserve coverage.
            if u in recipients:
                for pid in sorted(ids,key=lambda pid:(-parts_by_id[pid].vector_count,pid)):
                    if not required&~cover(ids-{pid}):ids.remove(pid)
            assert not required&~cover(ids)
            for pid in sorted(ids):
                selected=tuple(sorted({fragments[i][0] for i in bit_indices(part_bits[pid]&required)}))
                tenant_patterns[pid][u]=set(selected)
                p=parts_by_id[pid]
                routes.append(TenantRoute(u,pid,p.table_name,p.partition_kind,p.cluster_id,selected,
                    p.vector_count,vector_count(part_bits[pid]&required)))
        parts=[]
        for p in old_parts:
            pairs=tuple((d,doc_map.get(d,0)) for d in p.document_ids)
            info=dict(p.metadata);info['tenant_patterns']={str(u):sorted(ids) for u,ids in tenant_patterns[p.partition_id].items()}
            info['permission_inherited_storage']=True
            parts.append(KMeansPartition(p.partition_id,p.cluster_id,p.partition_kind,p.table_name,
                tuple(sorted(tenant_patterns[p.partition_id])),tuple(sorted({i for d,i in pairs})),
                p.document_ids,pairs,p.vector_count,info))
        # The existing budget formula is unchanged: no projected-copy subtraction.
        budget=update._memory_budget(summary,patterns)
        memory=sum(p.vector_count for p in parts)+sum(transaction_repo.tombstone_counts().values())
        if memory>budget:
            raise InheritanceNotApplicable('Original memory budget requires physical repair')
        metadata.update(update_next_pattern_id=max(max(by_id,default=0)+1,int(metadata.get('update_next_pattern_id',1))),
            update_weight_tenant_count=int(metadata.get('update_weight_tenant_count',summary['tenant_count'])),
            permission_reuse=dict(revoke_inheritance=True,grant_existing_copy_reuse=True),
            partition_vector_count=sum(p.vector_count for p in parts),pattern_count=len(patterns),
            document_count=len(doc_map),tenant_count=len(req),partition_count=len(parts))
        plan=KMeansPlan(parts,routes,{r.tenant_id:r.cluster_id for r in routes},patterns,metadata)
        stats=storage.save_plan_delta(plan,plan_id=summary['plan_id'],old_patterns=old_patterns,
            old_partitions=old_parts,old_routes=old_routes,db_connection_factory=shared)
        with c.cursor() as x:
            x.execute(sql.SQL('UPDATE {} SET epoch=epoch+1,active=true WHERE singleton=true').format(sql.Identifier(STATE)))
            from . import online
            if online.enabled():online.bump(x)
        c.commit()
    except Exception:c.rollback();raise
    finally:c.close()
    storage.invalidate_cache();invalidate_query_cache()
    synchronize(factory=factory)
    return update.KMeansUpdateResult(batch_id,len(items),tuple(sorted(part_bits)),(),(),dict(
        update_apply_seconds=apply_seconds,maintenance_seconds=time.perf_counter()-maintenance_started,
        total_update_batch_seconds=time.perf_counter()-started,tombstone_count_recorded=0,
        physical_noop_document_count=sum(before.get(d,())==after.get(d,()) for d in touched),
        incremental_insert_document_copies=0,query_maintenance_policy='existing_copy_routes_only',
        partition_vector_row_mutations=0,index_rebuild_vector_entries=0,memory_budget=budget,
        memory_before_selection=memory,source_inheritance='revoke+grant',permission_strategy='reuse',**stats))

@_serialize_query_context
def invalidate_query_cache():
    global _docmap,_origin_ids,_cache_generation,_context
    _docmap=None;_origin_ids=None;_context=None;_selectors.clear()
    _cache_generation+=1

def _load_docmap():
    global _docmap
    if _docmap is None:
        c=get_db_connection()
        try:
            with c.cursor() as x:
                x.execute(sql.SQL('SELECT document_id,origin_pattern_id,current_pattern_id FROM {}').format(sql.Identifier(DOCMAP)))
                _docmap=x.fetchall()
        finally:c.close()
    return _docmap

@_serialize_query_context
def selector(pattern_ids):
    global _origin_ids
    from . import online
    pinned=online.request()
    if pinned is not None:
        key=tuple(pattern_ids)
        if key not in pinned['selectors']:
            allowed=set(key);include=[];exclude=[];origins=set()
            for d,origin,current in pinned['docmap']:
                if origin in allowed and current not in allowed:exclude.append(d)
                if origin not in allowed and current in allowed:include.append(d);origins.add(origin)
            pinned['selectors'][key]=(sorted(allowed & pinned['origins']),sorted(origins),sorted(include),sorted(exclude))
        return pinned['selectors'][key]
    if _origin_ids is None:
        c=get_db_connection()
        try:
            with c.cursor() as x:
                x.execute(sql.SQL('SELECT pattern_id FROM {}').format(sql.Identifier(ORIGIN_IDS)))
                _origin_ids={r[0] for r in x.fetchall()}
        finally:c.close()
    key=tuple(pattern_ids)
    if key not in _selectors:
        allowed=set(key);include=[];exclude=[];origins=set()
        for d,origin,current in _load_docmap():
            if origin in allowed and current not in allowed:exclude.append(d)
            if origin not in allowed and current in allowed:include.append(d);origins.add(origin)
        _selectors[key]=(sorted(allowed&_origin_ids),sorted(origins),sorted(include),sorted(exclude))
    return _selectors[key]

@_serialize_query_context
def query_source(table_name,partition_id,pattern_ids,*,tombstone_table='kmeans_update_tombstones'):
    from . import online
    pinned=online.request()
    context=pinned['context'] if pinned is not None else _context
    base,origins,include,exclude=selector(pattern_ids)
    conditions=[]
    if base:
        physical='p.pattern_id' if pinned is not None or _online_ready else 'p.storage_pattern_id'
        pred=sql.SQL(physical+'=ANY({}::bigint[])').format(sql.Literal(base))
        if exclude:pred+=sql.SQL(' AND p.document_id<>ALL({}::integer[])').format(sql.Literal(exclude))
        conditions.append(sql.SQL('(')+pred+sql.SQL(')'))
    if include:
        physical='p.pattern_id' if pinned is not None or _online_ready else 'p.storage_pattern_id'
        conditions.append(sql.SQL('('+physical+'=ANY({}::bigint[]) AND p.document_id=ANY({}::integer[]))').format(sql.Literal(origins),sql.Literal(include)))
    condition=sql.SQL(' OR ').join(conditions) if conditions else sql.SQL('FALSE')
    # pattern_id here is a route authorization token, not a physical atom label.
    # Authorization has already been applied by the source predicate. Existing
    # outer pattern checks consequently remain valid, without a per-row join.
    token=next(iter(pattern_ids),0)
    # A SQL InitPlan checks the committed database generation once per statement.
    # Cached/prepared queries in another process fail closed after any update.
    epoch_predicate=(online.sql_guard() if pinned is not None else
        sql.SQL('(SELECT epoch FROM {} WHERE singleton=true AND active)={}').format(sql.Identifier(STATE),sql.Literal(context[2])))
    return sql.SQL('(SELECT p.block_id,p.document_id,{}::bigint AS pattern_id,p.block_content,p.vector FROM {} p '
        'WHERE ({}) AND {} '
        'AND NOT EXISTS (SELECT 1 FROM {} dead WHERE dead.partition_id={} AND dead.block_id=p.block_id AND dead.document_id=p.document_id))').format(
        sql.Literal(token),sql.Identifier(table_name),condition,epoch_predicate,
        sql.Identifier(tombstone_table),sql.Literal(online.tombstone_key(table_name,partition_id)))

def uses_inherited_source(table_name):
    from . import online
    pinned=online.request()
    return table_name in (pinned['tables'] if pinned is not None else _tables)

@_serialize_query_context
def synchronize(*,factory=get_db_connection):
    """Refresh compiled selectors and storage caches when a database epoch changes.

    Identity includes database and schema, keeping disposable schemas isolated.
    This runs at route loading, never once per ANN candidate or returned vector.
    """
    global _context,_tables,_docmap,_origin_ids,_cache_generation,_online_ready
    c=factory()
    try:
        with c.cursor() as x:
            from . import online
            x.execute('SELECT current_database(),current_schema(),to_regclass(%s),to_regclass(%s)',[STATE,online.STATE])
            database,schema,present,online_present=x.fetchone()
            _online_ready=bool(online_present and online.enabled())
            epoch=0;active=False
            if present:
                x.execute(sql.SQL("SELECT epoch,active AND COALESCE((SELECT metadata ? 'permission_reuse' FROM kmeans_current_plan ORDER BY plan_id DESC LIMIT 1),false) FROM {} WHERE singleton=true").format(sql.Identifier(STATE)))
                epoch,active=x.fetchone()
            x.execute('SELECT to_regclass(%s)',['kmeans_current_plan'])
            plan_id=None
            if x.fetchone()[0]:
                x.execute('SELECT max(plan_id) FROM kmeans_current_plan');plan_id=x.fetchone()[0]
            context=(database,schema,epoch,active,plan_id,_online_ready)
            if context==_context:return active
            storage.invalidate_cache();_selectors.clear();_cache_generation+=1
            _context=context;_tables=set();_docmap=[];_origin_ids=set()
            if active:
                x.execute(sql.SQL('SELECT document_id,origin_pattern_id,current_pattern_id FROM {}').format(sql.Identifier(DOCMAP)))
                _docmap=x.fetchall()
                x.execute(sql.SQL('SELECT pattern_id FROM {}').format(sql.Identifier(ORIGIN_IDS)))
                _origin_ids={r[0] for r in x.fetchall()}
                x.execute('SELECT table_name FROM kmeans_current_partitions WHERE plan_id=(SELECT max(plan_id) FROM kmeans_current_plan)')
                _tables={r[0] for r in x.fetchall()}
            return active
    finally:c.close()

def correct_route_counts(routes,parts,*,factory=get_db_connection):
    """Count actual document fragments, rather than entire logical atoms."""
    if not _context or not _context[3]:return routes
    c=factory()
    try:
        with c.cursor() as x:
            x.execute(sql.SQL('SELECT document_id,vector_count FROM {}').format(sql.Identifier(COUNTS)))
            counts=dict(x.fetchall())
    finally:c.close()
    by_id={p.partition_id:p for p in parts};result=[]
    for r in routes:
        allowed=set(r.pattern_ids)
        n=sum(counts[d] for d,pid in by_id[r.partition_id].document_pattern_pairs if pid in allowed)
        if n:result.append(replace(r,accessible_vector_count=n))
    return result

def restore_physical_labels(*,factory=get_db_connection):
    """Compatibility bridge before content/insert/delete maintenance.

    Relabel only permission-moved documents in existing copies, without planning
    new partitions or explicitly rebuilding vector indexes. Original 20% compact
    and data-update logic then runs. This cost is reported separately by caller.
    """
    if not synchronize(factory=factory):return dict(relabel_rows=0,inserted_rows=0,deleted_rows=0)
    parts=storage.load_current_partitions(refresh=True,db_connection_factory=factory)
    summary=storage.get_current_plan_summary(refresh=True,db_connection_factory=factory)
    repo=update.KMeansUpdateRepository(db_connection_factory=factory)
    patterns=repo.fetch_current_patterns();routes=repo.fetch_current_routes()
    by_id={pattern.pattern_id:pattern for pattern in patterns}
    c=factory();stats=dict(relabel_rows=0,inserted_rows=0,deleted_rows=0)
    try:
        with c.cursor() as x:
            x.execute(sql.SQL('SELECT document_id,vector_count FROM {}').format(sql.Identifier(COUNTS)))
            counts=dict(x.fetchall())
            from . import online
            x.execute(sql.SQL('SELECT document_id FROM {} WHERE origin_pattern_id<>current_pattern_id').format(sql.Identifier(DOCMAP)))
            moved={r[0] for r in x.fetchall()}
            canonical=[]
            for p in parts:
                if not online.enabled() or moved.intersection(p.document_ids):
                    column='pattern_id' if online.enabled() else 'storage_pattern_id'
                    physical='p.pattern_id' if online.enabled() else 'p.storage_pattern_id'
                    x.execute(sql.SQL('UPDATE {} p SET {}=m.current_pattern_id FROM {} m '
                        'WHERE p.document_id=m.document_id AND '+physical+'<>m.current_pattern_id').format(sql.Identifier(p.table_name),sql.Identifier(column),sql.Identifier(DOCMAP)))
                    stats['relabel_rows']+=x.rowcount
                # Original physical maintenance assumes entire atoms in each
                # partition. Restore only missing fragments, preserving tables
                # and indexes; do not globally rematerialize the layout.
                ids=tuple(pid for pid in p.pattern_ids if pid in by_id)
                pairs=tuple(sorted((d,pid) for pid in ids for d in by_id[pid].document_ids))
                documents={d for d,pid in pairs}
                missing=[(d,pid) for d,pid in pairs if d not in p.document_ids]
                if missing:
                    # A missing logical fragment can still have an old,
                    # tombstoned physical copy with the same primary key.
                    # Replace its rows and generation-local tombstones in this
                    # publication transaction; ON CONFLICT DO NOTHING alone
                    # would leave the new metadata claiming invisible rows.
                    missing_docs=[d for d,pid in missing]
                    x.execute(sql.SQL('DELETE FROM {} WHERE document_id=ANY(%s)')
                        .format(sql.Identifier(p.table_name)),[missing_docs])
                    stats['deleted_rows']+=x.rowcount
                    columns='pattern_id' if online.enabled() else 'storage_pattern_id'
                    values='v.pattern_id'
                    execute_values(x,sql.SQL('INSERT INTO {} (block_id,document_id,'+columns+',block_content,vector) '
                        'SELECT b.block_id,b.document_id,'+values+',b.block_content,b.vector FROM documentblocks b '
                        'JOIN (VALUES %s) AS v(document_id,pattern_id) USING(document_id) ON CONFLICT DO NOTHING').format(sql.Identifier(p.table_name)).as_string(x),missing)
                    stats['inserted_rows']+=sum(counts[d] for d,pid in missing)
                    x.execute(sql.SQL('DELETE FROM kmeans_update_tombstones '
                        'WHERE partition_id=%s AND document_id=ANY(%s)'),
                        [online.tombstone_key(p.table_name,p.partition_id),missing_docs])
                if not online.enabled() or moved.intersection(p.document_ids):
                    label='pattern_id' if online.enabled() else 'storage_pattern_id'
                    x.execute(sql.SQL('DELETE FROM {} WHERE '+label+'=0').format(sql.Identifier(p.table_name)))
                    stats['deleted_rows']+=x.rowcount
                if not online.enabled():
                    x.execute(sql.SQL('ALTER TABLE {} RENAME COLUMN storage_pattern_id TO pattern_id').format(sql.Identifier(p.table_name)))
                info=dict(p.metadata);info.pop('permission_inherited_storage',None)
                canonical.append(replace(p,pattern_ids=ids,document_ids=tuple(sorted(documents)),
                    document_pattern_pairs=pairs,vector_count=sum(counts[d] for d in documents),metadata=info))
            metadata=dict(summary['metadata']);metadata.pop('permission_reuse',None)
            metadata['partition_vector_count']=sum(p.vector_count for p in canonical)
            plan=KMeansPlan(canonical,routes,{r.tenant_id:r.cluster_id for r in routes},patterns,metadata)
            storage.save_plan_delta(plan,plan_id=summary['plan_id'],old_patterns=patterns,old_partitions=parts,
                old_routes=routes,db_connection_factory=lambda:_OwnedConnection(c))
            for t in (DOCMAP,ORIGIN_IDS):
                x.execute(sql.SQL('DELETE FROM {}').format(sql.Identifier(t)))
            x.execute(sql.SQL('UPDATE {} SET epoch=epoch+1,active=false WHERE singleton=true').format(sql.Identifier(STATE)))
            if online.enabled():online.bump(x)
        c.commit()
    except Exception:c.rollback();raise
    finally:c.close()
    invalidate_query_cache();storage.invalidate_cache();synchronize(factory=factory)
    return stats

def publish_physical_generation(*,factory=get_db_connection,document_ids=()):
    """Invalidate other query processes after the original physical update path."""
    from . import online
    c=factory()
    try:
        with c.cursor() as x:
            x.execute(sql.SQL('CREATE TABLE IF NOT EXISTS {} (singleton boolean PRIMARY KEY DEFAULT true CHECK(singleton),epoch bigint NOT NULL DEFAULT 0,active boolean NOT NULL DEFAULT false)').format(sql.Identifier(STATE)))
            x.execute(sql.SQL('INSERT INTO {}(singleton) VALUES(true) ON CONFLICT DO NOTHING').format(sql.Identifier(STATE)))
            x.execute('SELECT EXISTS(SELECT 1 FROM pg_attribute WHERE attrelid=%s::regclass AND attname=%s AND NOT attisdropped)',[STATE,'counts_plan_id'])
            if not x.fetchone()[0]:x.execute(sql.SQL('ALTER TABLE {} ADD COLUMN counts_plan_id bigint').format(sql.Identifier(STATE)))
            x.execute('SELECT max(plan_id) FROM kmeans_current_plan');plan_id=x.fetchone()[0]
            x.execute(sql.SQL('SELECT counts_plan_id FROM {} WHERE singleton=true').format(sql.Identifier(STATE)))
            cached_plan_id=x.fetchone()[0]
            x.execute('SELECT to_regclass(%s)',[COUNTS]);exists=x.fetchone()[0]
            docs=sorted(set(map(int,document_ids)))
            if exists and cached_plan_id==plan_id and docs:
                x.execute('SELECT document_id,count(*) FROM documentblocks WHERE document_id=ANY(%s) GROUP BY document_id',[docs])
                counts=x.fetchall()
                x.execute(sql.SQL('DELETE FROM {} WHERE document_id=ANY(%s)').format(sql.Identifier(COUNTS)),[docs])
                if counts:execute_values(x,sql.SQL('INSERT INTO {} (document_id,vector_count) VALUES %s').format(sql.Identifier(COUNTS)).as_string(x),counts)
            x.execute(sql.SQL('UPDATE {} SET epoch=epoch+1,active=false WHERE singleton=true').format(sql.Identifier(STATE)))
            if online.enabled():online.bump(x)
        c.commit()
    except Exception:c.rollback();raise
    finally:c.close()
    invalidate_query_cache();storage.invalidate_cache()
