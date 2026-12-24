"""Database regressions for the default permission inheritance/reuse strategy."""
import unittest
from unittest.mock import patch
from psycopg2 import sql
from controller.kmeans import update,storage,search,permission_updates as p
from controller.kmeans.test_incremental_update import DatabaseUpdateTests
from basic_benchmark import direct_pg_qps as q

class PermissionReuseTests(unittest.TestCase):
    def setUp(self):
        f=DatabaseUpdateTests('test_insert_and_remove_entire_atom');f.setUp()
        self.addCleanup(f.doCleanups)
        self.connect=f.connect;self.repo=f.repo;self.route=f.route
        self.fixture=f
        from . import online
        online.prepare(factory=self.connect)
        self.patch=patch.object(p,'get_db_connection',self.connect)
        self.patch.start();self.addCleanup(self.patch.stop)
        p.invalidate_query_cache()
        p.synchronize(factory=self.connect)

    def apply(self,events,**kw):
        return update.apply_kmeans_update_batch(events,db_connection_factory=self.connect,
            create_indexes=False,enable_maintenance=kw.pop('enable_maintenance',False),permission_strategy='reuse',**kw)

    def rows(self):
        result=[];c=self.connect()
        with c.cursor() as x:
            for part in storage.load_current_partitions(refresh=True,db_connection_factory=self.connect):
                x.execute('SELECT EXISTS(SELECT 1 FROM pg_attribute WHERE attrelid=%s::regclass AND attname=%s AND NOT attisdropped)',[part.table_name,'storage_pattern_id'])
                column='storage_pattern_id' if x.fetchone()[0] else 'pattern_id'
                x.execute(sql.SQL('SELECT block_id,document_id,{},vector::text,ctid::text FROM {} ORDER BY 1,2').format(sql.Identifier(column),sql.Identifier(part.table_name)))
                result.append((part.partition_id,x.fetchall()))
        c.close();return result

    def visible(self,user):
        routes=storage.load_tenant_routes(user,db_connection_factory=self.connect)
        result=set();c=self.connect()
        with c.cursor() as x:
            for route in routes:
                statement,params=search._build_authorized_query(route,query_vector='[0,0]',limit=100)
                x.execute(statement,params);result.update(row[1] for row in x.fetchall())
        c.close();return result

    def test_default_mixed_grant_revoke_preserves_physical_rows(self):
        before=self.rows()
        result=self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[2]},
                           {'op':'acl_update','document_id':2,'tenant_ids':[1,2,3]}])
        self.assertEqual(self.rows(),before)
        self.assertEqual(result.metadata['partition_vector_row_mutations'],0)
        self.assertEqual(result.rewritten_partition_ids,())
        self.assertNotIn(1,self.visible(1));self.assertIn(1,self.visible(2))
        self.assertIn(2,self.visible(3));self.assertNotIn(3,self.visible(3))

    def test_role_delta_and_multiple_events_use_same_strategy(self):
        before=self.rows()
        self.apply([{'op':'grant','document_id':1,'role_ids':[13]},
                    {'op':'revoke','document_id':2,'role_ids':[11]}])
        self.assertEqual(self.rows(),before)
        self.assertIn(1,self.visible(3));self.assertNotIn(2,self.visible(1))
        self.apply([{'op':'grant','document_id':2,'role_ids':[11]},
                    {'op':'revoke','document_id':2,'role_ids':[11]}])
        self.assertNotIn(2,self.visible(1))

    def test_cross_process_stale_prepared_query_fails_closed(self):
        self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[1,2,3]}])
        route=next(r for r in storage.load_tenant_routes(3,db_connection_factory=self.connect) if 1 in storage.load_current_partitions(db_connection_factory=self.connect)[0].document_ids)
        statement,params=search._build_authorized_query(route,query_vector='[0,0]',limit=100)
        c=self.connect()
        with c.cursor() as x:
            x.execute(statement,params);self.assertIn(1,{r[1] for r in x.fetchall()})
        # Already-built SQL represents the other process's old compiled cache.
        self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[1,2]}])
        with c.cursor() as x:
            x.execute(statement,params);self.assertEqual(x.fetchall(),[])
        c.close();self.assertNotIn(1,self.visible(3))

    def test_permission_then_vector_delete_then_permission(self):
        self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[1,2,3]}])
        result=self.apply([{'op':'vector_update','document_id':1,'vectors':[[2,2],[3,3]]}])
        self.assertGreater(result.metadata['permission_label_bridge_rows'],0)
        self.assertIn(1,self.visible(3))
        self.apply([{'op':'delete','document_id':1}])
        self.assertNotIn(1,self.visible(3))
        self.apply([{'op':'acl_update','document_id':2,'tenant_ids':[2]}])
        self.assertNotIn(2,self.visible(1));self.assertIn(2,self.visible(2))

    def test_complete_revoke_and_regrant(self):
        self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[]}])
        self.assertNotIn(1,self.visible(1));self.assertNotIn(1,self.visible(2))
        self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[3]}])
        self.assertIn(1,self.visible(3));self.assertNotIn(1,self.visible(1))

    def test_atomic_publication_failure_preserves_acl_and_rows(self):
        before=self.rows()
        with patch.object(storage,'save_plan_delta',side_effect=RuntimeError('publication failed')):
            with self.assertRaisesRegex(RuntimeError,'publication failed'):
                self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[2]}])
        self.assertEqual(self.repo.fetch_document_tenant_ids([1]),{1:(1,2)})
        self.assertEqual(self.rows(),before)
        from controller.kmeans.common import UPDATE_BATCH_TABLE
        c=self.connect()
        with c.cursor() as x:
            x.execute(sql.SQL('SELECT count(*) FROM {}').format(sql.Identifier(UPDATE_BATCH_TABLE)))
            self.assertEqual(x.fetchone()[0],0)
        c.close()

    def test_direct_query_no_benchmark_adapter_required(self):
        self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[1,2,3]}])
        route=next(r for r in self.repo.fetch_current_routes() if r.tenant_id==3 and 1 in next(p for p in storage.load_current_partitions(db_connection_factory=self.connect) if p.partition_id==r.partition_id).document_ids)
        route=q.Route(route.table_name,route.pattern_ids,partition_id=route.partition_id,tombstone_table='kmeans_update_tombstones')
        c=self.connect()
        with c.cursor() as x:
            direct=q._execute_ann_route(x,route,query_vector='[0,0]',topk=100,use_sql_filter=True)
            prepared=q.PreparedRouteCache().execute(x,route,query_vector='[0,0]',topk=100,use_sql_filter=True)
            self.assertIn(1,{r[1] for r in direct})
            self.assertEqual({r[1] for r in direct},{r[1] for r in prepared})
        c.close()

    def test_direct_route_loader_counts_atom_fragments_without_schema_lock(self):
        self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[1,2,3]},
                    {'op':'acl_update','document_id':21,'tenant_ids':[1,2,3]}])
        with patch.object(q,'get_db_connection',self.connect):
            loaded=q.load_ours_routes()
            versioned=q.load_ours_routes(q.PlanSelection(method='ours',plan_id=self.fixture.plan_id))
            with self.assertRaisesRegex(RuntimeError,'stale'):
                q.load_ours_routes(q.PlanSelection(method='ours',plan_id=self.fixture.plan_id+1))
        self.assertEqual(loaded,versioned)
        route=next(r for r in loaded[3] if r.table_name==self.route.table_name)
        self.assertEqual(route.accessible_vectors,2)
        self.assertFalse(route.pure)
        query=q.Query(3,'[0,0]',10,frozenset())
        self.assertEqual(q._route_candidate_limit(route,query,use_sql_filter=True),10)

    def test_full_revoke_preserves_original_budget_via_physical_fallback(self):
        c=self.connect()
        with c.cursor() as x:
            x.execute("UPDATE kmeans_current_plan SET metadata=jsonb_set(metadata,'{private_replication_budget_ratio}','0')")
        c.commit();c.close()
        # Enough dead copies to trigger the unchanged default 20% compaction.
        result=self.apply([{'op':'acl_update','document_id':d,'tenant_ids':[]} for d in range(1,11)],enable_maintenance=True)
        self.assertEqual(result.metadata['permission_strategy'],'legacy_physical_repair')
        self.assertTrue(result.metadata['memory_budget_satisfied'])
        self.assertNotIn(1,self.visible(1))

    def test_newly_visible_document_without_existing_copy_uses_physical_fallback(self):
        c=self.connect()
        with c.cursor() as x:
            x.execute("INSERT INTO Documents VALUES(31,'doc31',now(),now()); INSERT INTO documentblocks VALUES(31,31,''::bytea,''::bytea,'[31,0]')")
        c.commit();c.close()
        result=self.apply([{'op':'grant','document_id':31,'role_ids':[13]}])
        self.assertEqual(result.metadata['permission_strategy'],'legacy_physical_repair')
        self.assertIn(31,self.visible(3));self.assertNotIn(31,self.visible(1))

    def test_data_repair_preserves_coverage_when_a_logical_atom_spans_partitions(self):
        self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[1,2,3]},
                    {'op':'acl_update','document_id':21,'tenant_ids':[1,2,3]}])
        result=self.apply([{'op':'delete','document_id':1}])
        self.assertGreater(result.metadata['permission_bridge_inserted_rows'],0)
        for user in (1,2,3):
            self.assertIn(21,self.visible(user));self.assertNotIn(1,self.visible(user))

    def test_grant_after_vector_deletion_does_not_resurrect_old_copies(self):
        self.apply([{'op':'delete','document_id':1}])
        self.apply([{'op':'grant','document_id':1,'role_ids':[13]}])
        self.assertEqual(self.repo.fetch_document_tenant_ids([1]),{1:(3,)})
        for user in (1,2,3):self.assertNotIn(1,self.visible(user))

    def test_five_operation_mixed_batches_reuse_permissions_and_refresh_counts_incrementally(self):
        result=self.apply([
            {'op':'vector_update','document_id':2,'vectors':[[2,2],[3,3]]},
            {'op':'delete','document_id':3},
            {'op':'insert','document_id':31,'vectors':[[31,0]],'tenant_ids':[1,2]},
            {'op':'acl_update','document_id':4,'tenant_ids':[1,2,3]},
            {'op':'acl_update','document_id':5,'tenant_ids':[2]}])
        self.assertTrue(result.metadata['permission_reuse_applied'])
        self.assertEqual(result.metadata['permission_vector_row_mutations'],0)
        self.assertEqual(result.applied_count,5)
        self.assertNotIn(3,self.visible(1));self.assertNotIn(5,self.visible(1))
        self.assertIn(4,self.visible(3));self.assertIn(31,self.visible(1))
        c=self.connect()
        with c.cursor() as x:
            x.execute(sql.SQL('SELECT ctid::text FROM {} WHERE document_id=20').format(sql.Identifier(p.COUNTS)))
            unaffected=x.fetchone()[0]
        c.close()
        result=self.apply([
            {'op':'vector_update','document_id':2,'vectors':[[9,9]]},
            {'op':'delete','document_id':31},
            {'op':'insert','document_id':32,'vectors':[[32,0],[33,0]],'tenant_ids':[1,2]},
            {'op':'acl_update','document_id':6,'tenant_ids':[1,2,3]},
            {'op':'acl_update','document_id':7,'tenant_ids':[2]}])
        self.assertTrue(result.metadata['permission_reuse_applied'])
        self.assertIn(6,self.visible(3));self.assertNotIn(7,self.visible(1))
        self.assertNotIn(31,self.visible(1));self.assertIn(32,self.visible(1))
        c=self.connect()
        with c.cursor() as x:
            x.execute(sql.SQL('SELECT ctid::text FROM {} WHERE document_id=20').format(sql.Identifier(p.COUNTS)))
            self.assertEqual(x.fetchone()[0],unaffected)
            x.execute(sql.SQL('SELECT document_id,vector_count FROM {}').format(sql.Identifier(p.COUNTS)))
            cached=dict(x.fetchall())
            x.execute('SELECT document_id,count(*) FROM documentblocks GROUP BY document_id')
            self.assertEqual(cached,dict(x.fetchall()))
        c.close()

if __name__=='__main__':unittest.main()
