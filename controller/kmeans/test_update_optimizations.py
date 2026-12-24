import unittest
from unittest.mock import patch
from controller.kmeans import update
from controller.kmeans import test_incremental_update as regression, test_qps_maintenance as routes
from psycopg2 import sql

class ExtraDatabaseTests(regression.DatabaseUpdateTests):
    def setUp(self):
        super().setUp()
        flags = patch.object(update, '_UPDATE_OPTIMIZATIONS', frozenset({'skip','batch','placement','routes'}))
        flags.start()
        self.addCleanup(flags.stop)

    def test_effective_noop_preserves_physical_rows(self):
        conn = self.connect()
        with conn.cursor() as cur:
            cur.execute(sql.SQL('SELECT block_id,ctid::text FROM {} WHERE document_id=1 ORDER BY block_id').format(sql.Identifier(self.route.table_name)))
            before = cur.fetchall()
        conn.close()
        result = self.apply([{'op':'grant','document_id':1,'role_ids':[14]},
                             {'op':'revoke','document_id':1,'role_ids':[11]}])
        self.assertEqual(result.metadata['physical_noop_document_count'], 1)
        self.assertEqual(result.metadata['tombstone_count_recorded'], 0)
        self.assertEqual(result.metadata['incremental_insert_document_copies'], 0)
        conn = self.connect()
        with conn.cursor() as cur:
            cur.execute(sql.SQL('SELECT block_id,ctid::text FROM {} WHERE document_id=1 ORDER BY block_id').format(sql.Identifier(self.route.table_name)))
            self.assertEqual(before, cur.fetchall())
            cur.execute('SELECT role_id FROM PermissionAssignment WHERE document_id=1 ORDER BY role_id')
            self.assertEqual(cur.fetchall(), [(12,), (14,)])
        conn.close()

    def test_mixed_permission_order_and_rollback(self):
        items = [update.KMeansUpdateItem.from_mapping(x) for x in [
            {'op':'grant','document_id':2,'role_ids':[14]},
            {'op':'grant','document_id':2,'role_ids':[14]},
            {'op':'revoke','document_id':2,'role_ids':[14]},
            {'op':'revoke','document_id':3,'role_ids':[11]},
            {'op':'grant','document_id':3,'role_ids':[11]}]]
        self.assertEqual(self.repo.unchanged_permission_documents(items), {2,3})
        self.repo.apply_permission_batch(items)
        conn=self.connect()
        with conn.cursor() as cur:
            cur.execute('SELECT document_id,role_id FROM PermissionAssignment WHERE document_id IN (2,3) ORDER BY 1,2')
            self.assertEqual(cur.fetchall(), [(2,11),(2,12),(3,11),(3,12)])
        conn.close()
        with self.assertRaises(Exception):
            self.repo.apply_permission_batch([update.KMeansUpdateItem.from_mapping(x) for x in [
                {'op':'revoke','document_id':2,'role_ids':[11]},
                {'op':'grant','document_id':2,'role_ids':[]}]])
        conn=self.connect()
        with conn.cursor() as cur:
            cur.execute('SELECT count(*) FROM PermissionAssignment WHERE document_id=2 AND role_id=11')
            self.assertEqual(cur.fetchone()[0],1)
        conn.close()

    def test_vector_change_not_skipped(self):
        items=[update.KMeansUpdateItem.from_mapping(x) for x in [
            {'op':'grant','document_id':1,'role_ids':[14]},
            {'op':'vector_update','document_id':1,'vectors':[[2,3]]}]]
        self.assertEqual(self.repo.unchanged_permission_documents(items),set())

class PlacementTests(unittest.TestCase):
    def test_existing_readers_change_preferred_placement(self):
        from controller.kmeans.common import ACLPattern
        pats={1:ACLPattern(1,tuple(range(1,501)),(1,),1000,1,1.0),
              2:ACLPattern(2,(999,),(2,),1000,1,1.0),
              3:ACLPattern(3,(1,),(3,),100,1,1.0)}
        parts=[update._make_partition('busy',cluster_id=0,pattern_ids=[1],
                 tenant_patterns={u:{1} for u in pats[1].tenant_ids},patterns_by_id=pats),
               update._make_partition('quiet',cluster_id=1,pattern_ids=[2],
                 tenant_patterns={999:{2}},patterns_by_id=pats)]
        def cost(**kw): return kw['partition_vectors']/kw['accessible_vectors']
        with patch.object(update,'estimate_partition_query_cost',side_effect=cost):
            with patch.object(update,'_UPDATE_OPTIMIZATIONS',frozenset()):
                before,_,_=update._assign_new_patterns(parts,{3},pats,ef_search=22,memory_budget=10000)
            with patch.object(update,'_UPDATE_OPTIMIZATIONS',frozenset({'placement'})):
                after,_,_=update._assign_new_patterns(parts,{3},pats,ef_search=22,memory_budget=10000)
        self.assertEqual([p.partition_id for p in before if 3 in p.pattern_ids],['busy'])
        self.assertEqual([p.partition_id for p in after if 3 in p.pattern_ids],['quiet'])
