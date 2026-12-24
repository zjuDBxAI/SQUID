import unittest
from unittest.mock import patch
from controller.kmeans import update
from controller.kmeans import test_incremental_update as regression,test_qps_maintenance as routes
from psycopg2 import sql
from controller.kmeans.common import UPDATE_TOMBSTONE_TABLE

class PhysicalTests(regression.DatabaseUpdateTests):
    def setUp(self):
        super().setUp()
        flags=patch.object(update,'_UPDATE_OPTIMIZATIONS',frozenset({'skip','batch','server_tombstones','relabel'}))
        flags.start()
        self.addCleanup(flags.stop)

    def test_early_purge_avoids_compaction_rebuild(self):
        with patch.object(update,'_UPDATE_OPTIMIZATIONS',frozenset({'skip','batch','server_tombstones','early_purge','analyze_only','targeted_analyze'})), \
             patch.object(update,'materialize_partition',side_effect=AssertionError('No rebuild expected')):
            result=self.apply([{'op':'delete','document_id':1}],enable_maintenance=True,tau_del=.01)
        self.assertFalse(result.rewritten_partition_ids)
        self.assertEqual(result.metadata['early_purge_rows'],2)
        self.assertIn('post_update_analyze_seconds',result.metadata)
        self.assertEqual(result.metadata['post_update_maintained_partitions'],1)
        self.assertNotIn(1,{row[1] for row in self.query()})
        self.assertFalse(self.repo.tombstone_counts())

    def test_targeted_analyze_includes_older_pending_deletions(self):
        self.apply([{'op':'delete','document_id':21}])
        with patch.object(update,'_UPDATE_OPTIMIZATIONS',frozenset({'skip','batch','server_tombstones','early_purge','analyze_only','targeted_analyze'})):
            result=self.apply([{'op':'delete','document_id':1}],enable_maintenance=True)
        self.assertEqual(result.metadata['early_purge_rows'],3)
        self.assertEqual(result.metadata['post_update_maintained_partitions'],2)
        self.assertFalse(self.repo.tombstone_counts())

    def test_purge_preserves_live_results_and_routes(self):
        from controller.kmeans import storage
        from controller.kmeans import physical_maintenance as helper
        self.apply([{'op':'delete','document_id':1}])
        before=self.query()
        self.assertNotIn(1,{row[1] for row in before})
        routes_before=self.repo.fetch_current_routes()
        parts=storage.load_current_partitions(refresh=True,db_connection_factory=self.connect)
        result=helper.maintain_partition_storage(parts,db_connection_factory=self.connect,purge=True,vacuum=True)
        self.assertEqual(result['deleted_rows'],2)
        self.assertFalse(self.repo.tombstone_counts())
        self.assertEqual(before,self.query())
        self.assertEqual(routes_before,self.repo.fetch_current_routes())
        again=helper.maintain_partition_storage(parts,db_connection_factory=self.connect,purge=True,analyze=False)
        self.assertEqual(again['deleted_rows'],0)

    def test_tombstone_upsert_count_and_batch(self):
        item=update.KMeansUpdateItem.from_mapping({'op':'grant','document_id':1,'role_ids':[14]})
        first=self.repo.create_batch([item]);second=self.repo.create_batch([item])
        kw=dict(table_names={self.route.partition_id:self.route.table_name})
        self.assertEqual(self.repo.record_tombstones_for_documents([self.route.partition_id],[1],batch_id=first,**kw),2)
        self.assertEqual(self.repo.record_tombstones_for_documents([self.route.partition_id],[1],batch_id=second,**kw),2)
        c=self.connect()
        with c.cursor() as x:
            x.execute(sql.SQL('SELECT count(*),min(batch_id),max(batch_id) FROM {}').format(sql.Identifier(UPDATE_TOMBSTONE_TABLE)))
            self.assertEqual(x.fetchone(),(2,second,second))
        c.close()

    def test_mixed_relabel_and_vector_replacement(self):
        c=self.connect()
        with c.cursor() as x:
            x.execute('UPDATE documentblocks SET vector=%s::vector WHERE document_id=2',['[8,8]'])
        c.commit();c.close()
        # The method uses table_name/partition_id only; a route suffices here.
        self.repo.insert_documents_into_partition(self.route,[(1,99),(2,98)],acl_only_document_ids={1})
        c=self.connect()
        with c.cursor() as x:
            x.execute(sql.SQL('SELECT document_id,pattern_id,vector::text FROM {} WHERE document_id IN (1,2) ORDER BY block_id').format(sql.Identifier(self.route.table_name)))
            self.assertEqual(x.fetchall(),[(1,99,'[1,0]'),(2,98,'[8,8]'),(1,99,'[0,0]')])
        c.close()
