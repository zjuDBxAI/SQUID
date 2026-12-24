"""Run DB cases in disposable schemas with SQUID_UPDATE_DB_TESTS=1."""
import unittest
from unittest.mock import patch
from psycopg2 import sql
from . import update, storage
from .test_incremental_update import DatabaseUpdateTests


class BatchPathsTests(DatabaseUpdateTests):
    def test_content_only_preserves_layout_and_updates_search(self):
        before_routes = self.repo.fetch_current_routes()
        before_patterns = self.repo.fetch_current_patterns()
        with (patch.object(update, '_assign_new_patterns', side_effect=AssertionError('assignment')),
              patch.object(update, '_affected_region', side_effect=AssertionError('region')),
              patch.object(update, '_repair_routes_greedy', side_effect=AssertionError('routes'))):
            result = self.apply([{'op':'vector_update','document_id':1,
                                  'vectors':[[100,100],[101,101]]}], enable_maintenance=True)
        self.assertTrue(result.metadata['content_only_layout_fast_path'])
        self.assertEqual(self.repo.fetch_current_routes(), before_routes)
        self.assertEqual(self.repo.fetch_current_patterns(), before_patterns)
        self.assertEqual(result.rewritten_partition_ids, ())
        self.assertEqual(result.metadata['post_update_maintained_partitions'], 1)
        conn=self.connect()
        with conn.cursor() as cur:
            cur.execute(sql.SQL('SELECT vector::text FROM {} WHERE document_id=1 ORDER BY vector::text').format(
                sql.Identifier(self.route.table_name)))
            self.assertEqual(cur.fetchall(), [('[100,100]',),('[101,101]',)])
            cur.execute('SELECT count(*) FROM kmeans_update_tombstones')
            self.assertEqual(cur.fetchone()[0],0)
        conn.close()

    def test_mixed_batch_and_user_acl_replacement(self):
        result=self.apply([
            {'op':'vector_update','document_id':1,'vectors':[[7,8],[8,9]]},
            {'op':'delete','document_id':2},
            {'op':'insert','document_id':51,'vectors':[[4,5]],'role_ids':[11]},
            {'op':'acl_update','document_id':3,'tenant_ids':[2,3]},
            {'op':'grant','document_id':4,'role_ids':[13]},
            {'op':'revoke','document_id':5,'role_ids':[11]},
        ],enable_maintenance=True)
        self.assertEqual(result.metadata['base_data_write_mode'],'independent_batch')
        self.assertFalse(result.metadata['content_only_layout_fast_path'])
        self.assertEqual(self.repo.fetch_document_tenant_ids([3,4,5,51]),
                         {3:(2,3),4:(1,2,3),5:(2,),51:(1,)})
        self.assertEqual(self.repo.fetch_document_vector_counts([1,2,51]),{1:2,51:1})
        for user, expected in [(1,{1,4,51}),(2,{1,3,4,5}),(3,{3,4})]:
            routes=storage.load_tenant_routes(user,refresh=True,db_connection_factory=self.connect)
            visible={row[1] for r in routes for row in self.query(r)} & {1,2,3,4,5,51}
            self.assertEqual(visible,expected)

    def test_independent_batch_rolls_back_vectors_and_auxiliary_role(self):
        conn=self.connect()
        with conn.cursor() as cur:
            cur.execute('SELECT count(*) FROM Roles')
            role_count=cur.fetchone()[0]
            cur.execute('ALTER TABLE PermissionAssignment ADD CONSTRAINT fail_test CHECK(role_id<>13) NOT VALID')
        conn.commit();conn.close()
        items=[update.KMeansUpdateItem.from_mapping(e) for e in [
            {'op':'delete','document_id':1},
            {'op':'acl_update','document_id':2,'tenant_ids':[1,3]},
            {'op':'grant','document_id':3,'role_ids':[13]}]]
        with self.assertRaises(Exception):
            self.repo.apply_independent_data_batch(items)
        self.assertEqual(self.repo.fetch_document_vector_counts([1]),{1:2})
        self.assertEqual(self.repo.fetch_document_tenant_ids([2]),{2:(1,2)})
        conn=self.connect()
        with conn.cursor() as cur:
            cur.execute('SELECT count(*) FROM Roles')
            self.assertEqual(cur.fetchone()[0],role_count)
        conn.close()

    def test_repeated_document_events_keep_order(self):
        result=self.apply([{'op':'vector_update','document_id':1,'vectors':[[1,2]]},
                           {'op':'delete','document_id':1}])
        self.assertEqual(result.metadata['base_data_write_mode'],'ordered_events')
        self.assertEqual(self.repo.fetch_document_vector_counts([1]),{})

    def test_changed_count_does_not_take_content_fast_path(self):
        result=self.apply([{'op':'vector_update','document_id':1,'vectors':[[1,2]]}])
        self.assertFalse(result.metadata['content_only_layout_fast_path'])
        self.assertEqual(sum(p.vector_count for p in self.repo.fetch_current_patterns()),30)

    def test_content_fast_path_still_runs_required_compaction(self):
        result=self.apply([{'op':'vector_update','document_id':1,
                            'vectors':[[70,80],[80,90]]}],enable_maintenance=True,tau_del=0.01)
        self.assertTrue(result.metadata['content_only_layout_fast_path'])
        self.assertIn(self.route.partition_id,result.rewritten_partition_ids)
        self.assertEqual(self.repo.tombstone_counts(),{})

    def test_large_user_acl_has_bounded_index_key_and_is_reused(self):
        conn=self.connect()
        with conn.cursor() as cur:
            cur.execute('INSERT INTO Users SELECT i FROM generate_series(4,1000) i')
        conn.commit();conn.close()
        users=tuple(range(1,1001))
        role=self.repo.ensure_role_for_tenants(users)
        self.assertEqual(len(update._acl_key(users)),71)
        item=update.KMeansUpdateItem('acl_update',1,tenant_ids=users)
        self.repo.apply_independent_data_batch([item])
        self.assertEqual(self.repo.fetch_document_tenant_ids([1]),{1:users})
        self.assertEqual(self.repo.ensure_role_for_tenants(users),role)
        conn=self.connect()
        with conn.cursor() as cur:
            cur.execute('SELECT role_id FROM PermissionAssignment WHERE document_id=1')
            self.assertEqual(cur.fetchall(),[(role,)])
        conn.close()

    def test_legacy_acl_key_migration_preserves_role_and_memberships(self):
        users=(1,3)
        role=self.repo.ensure_role_for_tenants(users)
        conn=self.connect()
        with conn.cursor() as cur:
            cur.execute('UPDATE kmeans_update_acl_roles SET acl_key=%s WHERE role_id=%s',
                        [update._legacy_acl_key(users),role])
        conn.commit();conn.close()
        self.repo.apply_independent_data_batch([update.KMeansUpdateItem('acl_update',1,tenant_ids=users)])
        self.assertEqual(self.repo.ensure_role_for_tenants(users),role)
        conn=self.connect()
        with conn.cursor() as cur:
            cur.execute('SELECT acl_key FROM kmeans_update_acl_roles WHERE role_id=%s',[role])
            self.assertEqual(cur.fetchone()[0],update._acl_key(users))
            cur.execute('SELECT user_id FROM UserRoles WHERE role_id=%s ORDER BY 1',[role])
            self.assertEqual(cur.fetchall(),[(1,),(3,)])
        conn.close()

    def test_corrupt_acl_cache_never_grants_different_user_set(self):
        role=self.repo.ensure_role_for_tenants((1,3))
        conn=self.connect()
        with conn.cursor() as cur:
            cur.execute('UPDATE kmeans_update_acl_roles SET tenant_ids=ARRAY[2]::bigint[] WHERE role_id=%s',[role])
        conn.commit();conn.close()
        with self.assertRaisesRegex(RuntimeError,'complete user set'):
            self.repo.ensure_role_for_tenants((1,3))


if __name__ == '__main__':
    unittest.main()
