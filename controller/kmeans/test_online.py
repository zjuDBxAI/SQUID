"""Database regressions for publication and readers overlapping maintenance."""
import os
import unittest
from unittest.mock import patch
from psycopg2 import sql

from . import online, storage, update, permission_updates as permissions, search
from .test_incremental_update import DatabaseUpdateTests


@unittest.skipUnless(os.environ.get('SQUID_UPDATE_DB_TESTS')=='1','requires PostgreSQL')
class OnlineTests(unittest.TestCase):
    def setUp(self):
        f=DatabaseUpdateTests('test_insert_and_remove_entire_atom')
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.f=f
        self.connect=f.connect
        self.patch=patch.object(permissions,'get_db_connection',self.connect)
        self.patch.start();self.addCleanup(self.patch.stop)
        online.prepare(factory=self.connect)

    def apply(self, items, **kwargs):
        return update.apply_kmeans_update_batch(items,db_connection_factory=self.connect,
            create_indexes=False,enable_maintenance=kwargs.pop('enable_maintenance',False),**kwargs)

    def visible(self, cur, user):
        routes=online.request()['routes'].get(user,())
        result=set()
        for route in routes:
            statement,args=search._build_authorized_query(route,query_vector='[0,0]',limit=100)
            cur.execute(statement,args)
            result.update(r[1] for r in cur.fetchall())
        return result

    def test_request_keeps_route_and_acl_snapshot_while_revoke_commits(self):
        self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[1,2,3]}])
        c=self.connect();c.autocommit=True
        try:
            with c.cursor() as x:
                with online.snapshot(x,3):
                    self.assertIn(1,self.visible(x,3))
                    self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[1,2]}])
                    self.assertIn(1,self.visible(x,3))
                with online.snapshot(x,3):
                    self.assertNotIn(1,self.visible(x,3))
        finally:c.close()

    def test_replacement_is_invisible_until_publish_and_gc_respects_reader(self):
        c=self.connect();c.autocommit=True
        old=self.f.route.table_name
        try:
            with c.cursor() as x:
                with online.snapshot(x,1):
                    before=self.visible(x,1)
                    result=self.apply([{'op':'delete','document_id':d} for d in range(1,11)],enable_maintenance=True)
                    self.assertTrue(result.rewritten_partition_ids)
                    self.assertEqual(self.visible(x,1),before)
                    self.assertNotIn(old,online.collect(factory=self.connect))
                with online.snapshot(x,1):
                    self.assertNotIn(1,self.visible(x,1))
                self.assertIn(old,online.collect(factory=self.connect))
        finally:c.close()

    def test_failed_index_build_does_not_publish_staging_table(self):
        c=self.connect()
        with c.cursor() as x:
            x.execute('SELECT partition_id,table_name FROM kmeans_current_partitions ORDER BY 1')
            before=x.fetchall()
        c.close()
        with patch.object(update,'_build_maintenance_indexes',side_effect=RuntimeError('index failed')):
            with self.assertRaisesRegex(RuntimeError,'index failed'):
                update.apply_kmeans_update_batch([{'op':'delete','document_id':d} for d in range(1,11)],
                    db_connection_factory=self.connect,create_indexes=True,enable_maintenance=True)
        c=self.connect()
        with c.cursor() as x:
            x.execute('SELECT partition_id,table_name FROM kmeans_current_partitions ORDER BY 1')
            self.assertEqual(x.fetchall(),before)
            x.execute("SELECT count(*) FROM pg_tables WHERE schemaname=current_schema() AND tablename LIKE 'sqon_%'")
            self.assertEqual(x.fetchone()[0],0)
        c.close()

    def test_repeated_replacements_do_not_reuse_old_generation_tombstones(self):
        from .live_rows import live_partition_source
        names=[]
        for n in (4,8,12):
            self.apply([{'op':'vector_update','document_id':1,'vectors':[[n,n],[n+1,n+1]]}],
                       enable_maintenance=True,tau_del=.01)
            c=self.connect();c.autocommit=True
            try:
                with c.cursor() as x:
                    with online.snapshot(x,1) as bundle:
                        route=bundle['routes'][1][0]
                        names.append(route.table_name)
                        source=live_partition_source(route.table_name,route.partition_id,route.pattern_ids)
                        x.execute(sql.SQL('SELECT vector::text FROM {} v WHERE document_id=1').format(source))
                        self.assertEqual({r[0] for r in x.fetchall()},{f'[{n},{n}]',f'[{n+1},{n+1}]'})
            finally:c.close()
            online.collect(factory=self.connect)
        self.assertEqual(len(set(names)),3)

    def test_single_sql_refreshes_stale_route_and_prepared_filter(self):
        from basic_benchmark import direct_pg_qps as q
        c=self.connect();c.autocommit=True
        query=q.Query(3,'[0,0]',100,frozenset())
        cache=q.PreparedRouteCache()
        def run():
            with c.cursor() as x:
                return q.execute_ours_hnsw_query(x,query,{},ef_search=22,sql_batching=True,
                    auth_filter='native',route_limit=0,ours_db_function=False,
                    prepared_cache=cache,native_filter_location='sql')[0]
        try:
            self.assertNotIn(1,{r[1] for r in run()})
            count=len(online.telemetry())
            self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[1,2,3]}])
            self.assertIn(1,{r[1] for r in run()})
            self.assertGreater(len(online.telemetry()),count)
            self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[1,2]}])
            self.assertNotIn(1,{r[1] for r in run()})
            self.apply([{'op':'acl_update','document_id':d,'tenant_ids':[]} for d in range(21,31)])
            self.assertEqual(run(),[])
            self.apply([{'op':'acl_update','document_id':1,'tenant_ids':[1,2,3]}])
            self.assertIn(1,{r[1] for r in run()})
        finally:c.close()


if __name__=='__main__':unittest.main()
