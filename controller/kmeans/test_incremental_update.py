"""Database regressions in a disposable schema; never modify dataset tables.

Run: SQUID_UPDATE_DB_TESTS=1 venv/bin/python -m unittest controller.kmeans.test_incremental_update -v
"""
import os
import random
import unittest
import uuid
from dataclasses import replace
from unittest.mock import patch

from psycopg2 import sql

from services.config import get_db_connection
from . import search, storage, update
from .common import ACLPattern, KMeansPlan, TenantRoute


class AtomDeltaTests(unittest.TestCase):
    def test_random_deltas_match_full_grouping(self):
        rng = random.Random(713)
        docs = {d: ((1, 2) if d % 2 else (3,), d % 3 + 1) for d in range(1, 100)}
        class Repository:
            def fetch_document_vector_counts(self, ids):
                return {d: docs[d][1] for d in ids if d in docs}
            def fetch_document_tenant_ids(self, ids):
                return {d: docs[d][0] for d in ids if d in docs}
            def fetch_all_acl_groups(self):
                raise AssertionError("delta refresh must not scan all ACL groups")
        repo = Repository()
        def grouped():
            result = {}
            for d, (acl, n) in docs.items():
                if acl and n:
                    ids, count = result.setdefault(acl, (set(), 0))
                    ids.add(d)
                    result[acl] = ids, count + n
            return result
        patterns = [ACLPattern(i, acl, tuple(sorted(ds)), count, len(ds), 1.0)
                    for i, (acl, (ds, count)) in enumerate(grouped().items(), 1)]
        next_id = 3
        for _ in range(100):
            touched = set(rng.sample(range(1, 120), 8))
            before = repo.fetch_document_vector_counts(touched)
            for d in touched:
                if rng.random() < .2:
                    docs.pop(d, None)
                else:
                    docs[d] = (rng.choice([(), (1,), (2,), (1, 2), (3,), (1, 3)]), rng.randrange(4))
            previous = {p.tenant_ids: p.pattern_id for p in patterns}
            patterns = update._refresh_patterns_incremental(repo, patterns, touched, before,
                next_pattern_id=next_id, weight_tenant_count=3)
            self.assertEqual({p.tenant_ids: (set(p.document_ids), p.vector_count) for p in patterns}, grouped())
            for p in patterns:
                self.assertEqual(p.document_count, len(p.document_ids))
                if p.tenant_ids in previous:
                    self.assertEqual(p.pattern_id, previous[p.tenant_ids])
            next_id = max(next_id, max((p.pattern_id for p in patterns), default=0) + 1)


@unittest.skipUnless(os.environ.get("SQUID_UPDATE_DB_TESTS") == "1", "requires PostgreSQL with vector extension")
class DatabaseUpdateTests(unittest.TestCase):
    def setUp(self):
        self.schema = "squid_update_test_" + uuid.uuid4().hex[:12]
        self.admin = get_db_connection()
        with self.admin.cursor() as cur:
            cur.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        self.admin.commit()
        self.addCleanup(self.cleanup_schema)
        self.dimension_patch = patch.object(storage, "get_document_vector_dimension", return_value=2)
        self.dimension_patch.start()
        self.addCleanup(self.dimension_patch.stop)
        conn = self.connect()
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE Users(user_id integer PRIMARY KEY);
                CREATE TABLE Roles(role_id integer PRIMARY KEY, role_name text);
                CREATE TABLE UserRoles(user_id integer, role_id integer, PRIMARY KEY(user_id,role_id));
                CREATE TABLE Documents(document_id integer PRIMARY KEY, document_name text,
                                       created_at timestamptz, updated_at timestamptz);
                CREATE TABLE PermissionAssignment(role_id integer, document_id integer,
                                                 PRIMARY KEY(role_id,document_id));
                CREATE TABLE documentblocks(block_id bigint, document_id integer, block_content bytea,
                                            hash_value bytea, vector vector(2), PRIMARY KEY(block_id,document_id));
                INSERT INTO Users VALUES(1),(2),(3);
                INSERT INTO Roles VALUES(11,'r1'),(12,'r2'),(13,'r3'),(14,'r1_overlap');
                INSERT INTO UserRoles VALUES(1,11),(2,12),(3,13),(1,14);
                INSERT INTO Documents SELECT d, 'doc', now(), now() FROM generate_series(1,30) d;
                INSERT INTO documentblocks SELECT d, d, ''::bytea, ''::bytea,
                       ('['||d||',0]')::vector FROM generate_series(1,30) d;
                INSERT INTO documentblocks VALUES(1001,1,''::bytea,''::bytea,'[0,0]');
                INSERT INTO PermissionAssignment SELECT 11,d FROM generate_series(1,20) d;
                INSERT INTO PermissionAssignment SELECT 12,d FROM generate_series(1,20) d;
                INSERT INTO PermissionAssignment SELECT 13,d FROM generate_series(21,30) d;
            """)
        conn.commit()
        conn.close()
        storage.invalidate_cache()
        storage.initialize_schema(db_connection_factory=self.connect)
        self.repo = update.KMeansUpdateRepository(db_connection_factory=self.connect)
        patterns = update._refresh_patterns(self.repo, [])
        by_id = {p.pattern_id: p for p in patterns}
        partitions = [update._make_partition(f"private_{p.pattern_id}", cluster_id=p.pattern_id,
                      pattern_ids=[p.pattern_id], tenant_patterns={u: {p.pattern_id} for u in p.tenant_ids},
                      patterns_by_id=by_id) for p in patterns]
        partitions, routes, _ = update._repair_routes_greedy(partitions, by_id,
                                   affected_tenant_ids={1,2,3}, existing_routes=[])
        plan = KMeansPlan(partitions, routes, {r.tenant_id:r.cluster_id for r in routes}, patterns,
                         {"tenant_count":3, "document_count":30, "partition_vector_count":31,
                          "private_replication_budget_ratio":2.0})
        self.plan_id = storage.save_plan(plan, db_connection_factory=self.connect)
        for p in partitions:
            storage.materialize_partition(p, db_connection_factory=self.connect)
        self.route = next(r for r in routes if r.tenant_id == 1)
        self.untouched = next(p for p in partitions if p.tenant_ids == (3,))

    def connect(self):
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(self.schema)))
        conn.commit()
        return conn

    def cleanup_schema(self):
        self.admin.rollback()
        with self.admin.cursor() as cur:
            cur.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))
        self.admin.commit()
        self.admin.close()
        storage.invalidate_cache()

    def apply(self, items, **kwargs):
        with patch.object(self.repo.__class__, "fetch_all_acl_groups", side_effect=AssertionError("full refresh")):
            return update.apply_kmeans_update_batch(items, enable_maintenance=kwargs.pop("enable_maintenance", False), create_indexes=False,
                                                    db_connection_factory=self.connect, **kwargs)

    def query(self, route=None, use_sql_filter=True):
        route = route or self.route
        conn = self.connect()
        try:
            with conn.cursor() as cur:
                stmt, params = search._build_authorized_query(route, query_vector="[0,0]", limit=50,
                                                              use_sql_filter=use_sql_filter)
                cur.execute(stmt, params)
                return cur.fetchall()
        finally:
            conn.close()

    def test_deleted_rows_remain_physical_but_never_return(self):
        conn = self.connect()
        with conn.cursor() as cur:
            cur.execute("SELECT ctid::text,xmin::text FROM kmeans_current_patterns WHERE tenant_ids=ARRAY[3]::bigint[]")
            unchanged = cur.fetchone()
        conn.close()
        result = self.apply([{"op":"delete", "document_id":1}])
        self.assertEqual(result.rewritten_partition_ids, ())
        self.assertEqual(result.metadata["metadata_patterns_upserted"], 1)
        self.assertEqual(result.metadata["metadata_partitions_upserted"], 1)
        self.assertEqual(result.metadata["metadata_routes_upserted"], 0)
        self.assertEqual(storage.get_current_plan_summary(refresh=True, db_connection_factory=self.connect)["plan_id"], self.plan_id)
        conn = self.connect()
        with conn.cursor() as cur:
            cur.execute(sql.SQL("SELECT count(*) FROM {} WHERE document_id=1").format(sql.Identifier(self.route.table_name)))
            self.assertEqual(cur.fetchone()[0], 2)
            cur.execute("SELECT ctid::text,xmin::text FROM kmeans_current_patterns WHERE tenant_ids=ARRAY[3]::bigint[]")
            self.assertEqual(cur.fetchone(), unchanged)
        conn.close()
        for mode in (True, False):
            self.assertNotIn(1, {r[1] for r in self.query(use_sql_filter=mode)})
        self.check_direct_paths()

    def check_direct_paths(self):
        from basic_benchmark import direct_pg_qps as direct
        route = direct.Route(self.route.table_name, self.route.pattern_ids, pure=True,
                             partition_id=self.route.partition_id, tombstone_table="kmeans_update_tombstones")
        conn = self.connect()
        try:
            with conn.cursor() as cur:
                cache = direct.PreparedRouteCache()
                for filtered in (True, False):
                    rows = direct._execute_ann_route(cur, route, query_vector="[0,0]", topk=50, use_sql_filter=filtered)
                    self.assertNotIn(1, {r[1] for r in rows})
                    rows = cache.execute(cur, route, query_vector="[0,0]", topk=50, use_sql_filter=filtered)
                    self.assertNotIn(1, {r[1] for r in rows})
                    # Prepared plans must not retain another user's allowed atoms.
                    rows = cache.execute(cur, replace(route, pattern_ids=()), query_vector="[0,0]", topk=50, use_sql_filter=filtered)
                    self.assertEqual(rows, [])
                    query = direct.Query(1, "[0,0]", 50, frozenset())
                    cur.execute(direct._route_candidate_select(route, use_sql_filter=filtered),
                                direct._route_candidate_params(route, query, use_sql_filter=filtered))
                    self.assertNotIn(1, {r[1] for r in cur.fetchall()})
                    cur.execute(direct._route_candidate_select_with_user_access(route, use_sql_filter=filtered),
                                direct._route_candidate_params_with_user_access(route, query, use_sql_filter=filtered))
                    self.assertNotIn(1, {r[1] for r in cur.fetchall()})
                cur.execute("CREATE TEMP TABLE direct_pg_qps_accessible_docs AS SELECT document_id FROM Documents")
                cur.execute(direct._route_candidate_select_with_access_cte(route, use_sql_filter=False),
                            direct._route_candidate_params_with_access_cte(route, query, use_sql_filter=False))
                self.assertNotIn(1, {r[1] for r in cur.fetchall()})
                rows = direct._execute_ann_route_client_filter(cur, route, query_vector="[0,0]", topk=50, candidate_limit=50)
                self.assertNotIn(1, {r[1] for r in rows})
                direct.install_ours_db_function(cur)
                cur.execute("SELECT * FROM pg_temp.direct_pg_qps_ours_hnsw_search(%s::jsonb,%s::vector,50,20)",
                            [direct._ours_routes_json([route], use_rls=False), "[0,0]"])
                self.assertNotIn(1, {r[1] for r in cur.fetchall()})
        finally:
            conn.close()

    def test_overlapping_roles_and_last_revoke(self):
        self.apply([{"op":"grant", "document_id":1, "role_ids":[14]}])
        self.apply([{"op":"revoke", "document_id":1, "role_ids":[11]}])
        self.assertIn(1, {r[1] for r in self.query()})  # role 14 still grants user 1
        self.apply([{"op":"revoke", "document_id":1, "role_ids":[14]}])
        # Old cached pure route cannot see the new user-2-only atom.
        self.assertNotIn(1, {r[1] for r in self.query(use_sql_filter=False)})
        user2_routes = storage.load_tenant_routes(2, refresh=True, db_connection_factory=self.connect)
        self.assertIn(1, {row[1] for r in user2_routes for row in self.query(r)})
        self.apply([{"op":"revoke", "document_id":1, "role_ids":[12]}])
        self.assertNotIn(1, {d for p in self.repo.fetch_current_patterns() for d in p.document_ids})

    def test_multivector_repeated_events_and_id_high_water(self):
        self.apply([{"op":"vector_update", "document_id":1, "vectors":[[2,3],[3,4],[4,5]]},
                    {"op":"grant", "document_id":1, "role_ids":[13]},
                    {"op":"revoke", "document_id":1, "role_ids":[11]}])
        current = self.repo.fetch_current_patterns()
        migrated = next(p for p in current if 1 in p.document_ids)
        self.assertEqual(migrated.vector_count, 3)
        self.assertEqual(migrated.tenant_ids, (2,3))
        self.assertEqual(sum(p.vector_count for p in current), 32)
        removed_id = migrated.pattern_id
        self.apply([{"op":"delete", "document_id":1}])
        self.apply([{"op":"grant", "document_id":2, "role_ids":[13]}])
        self.assertGreater(next(p.pattern_id for p in self.repo.fetch_current_patterns() if 2 in p.document_ids), removed_id)

    def test_insert_and_remove_entire_atom(self):
        self.apply([{"op":"insert", "document_id":50, "vectors":[[0,1],[1,0]], "role_ids":[11,12]}])
        self.assertIn(50, {r[1] for r in self.query()})
        self.assertEqual(sum(p.vector_count for p in self.repo.fetch_current_patterns()), 33)
        result = self.apply([{"op":"delete", "document_id":d} for d in range(21,31)])
        self.assertEqual(result.metadata["metadata_patterns_deleted"], 1)
        self.assertEqual(result.metadata["metadata_partitions_deleted"], 1)
        self.assertEqual(result.metadata["metadata_routes_deleted"], 1)
        self.assertEqual(storage.load_tenant_routes(3, refresh=True, db_connection_factory=self.connect), [])
        self.assertEqual(self.repo.tombstone_counts(), {})

    def test_compaction_clears_only_rebuilt_tombstones(self):
        result = self.apply([{"op":"delete", "document_id":1}], enable_maintenance=True, tau_del=0.01)
        self.assertIn(self.route.partition_id, result.rewritten_partition_ids)
        self.assertNotIn(1, {r[1] for r in self.query(use_sql_filter=False)})
        self.assertEqual(self.repo.tombstone_counts(), {})

    def test_hnsw_index_path_filters_before_limit(self):
        self.apply([{"op":"delete", "document_id":1}])
        conn = self.connect()
        try:
            with conn.cursor() as cur:
                cur.execute(sql.SQL("CREATE INDEX test_live_hnsw ON {} USING hnsw(vector vector_l2_ops)").format(
                    sql.Identifier(self.route.table_name)))
                cur.execute("SET enable_seqscan=off; SET hnsw.ef_search=100")
                stmt, params = search._build_authorized_query(self.route, query_vector="[0,0]", limit=5, use_sql_filter=False)
                cur.execute(sql.SQL("EXPLAIN ") + stmt, params)
                plan = "\n".join(r[0] for r in cur.fetchall())
                self.assertIn("test_live_hnsw", plan)
                cur.execute(stmt, params)
                rows = cur.fetchall()
                self.assertEqual(len(rows), 5)
                self.assertNotIn(1, {r[1] for r in rows})
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
