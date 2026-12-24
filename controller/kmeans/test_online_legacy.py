"""Existing inherited databases can still be queried before online migration."""
import os
import unittest
from unittest.mock import patch
from . import permission_updates as p,update
from .test_incremental_update import DatabaseUpdateTests
from basic_benchmark import direct_pg_qps as q


@unittest.skipUnless(os.environ.get('SQUID_UPDATE_DB_TESTS')=='1','requires PostgreSQL')
class LegacyServingTests(unittest.TestCase):
    def test_legacy_inherited_layout_serves_before_and_after_online_migration(self):
        f=DatabaseUpdateTests('test_insert_and_remove_entire_atom');f.setUp()
        self.addCleanup(f.doCleanups)
        with patch.object(p,'get_db_connection',f.connect),patch.object(q,'get_db_connection',f.connect):
            with patch.dict(os.environ,{'SQUID_ONLINE_MAINTENANCE':'0'}):
                update.apply_kmeans_update_batch([{'op':'acl_update','document_id':1,'tenant_ids':[1,2,3]}],
                    db_connection_factory=f.connect,create_indexes=False,enable_maintenance=False)
            p.invalidate_query_cache()
            def visible():
                routes=q.load_ours_routes()
                c=f.connect();c.autocommit=True
                try:
                    with c.cursor() as x:
                        rows,n=q.execute_ours_hnsw_query(x,q.Query(3,'[0,0]',100,frozenset()),routes,
                            ef_search=22,sql_batching=True,auth_filter='native',route_limit=0,
                            ours_db_function=False,native_filter_location='sql')
                    return {r[1] for r in rows}
                finally:c.close()
            self.assertIn(1,visible())
            from . import online
            online.prepare(factory=f.connect)
            self.assertIn(1,visible())
            update.apply_kmeans_update_batch([{'op':'acl_update','document_id':1,'tenant_ids':[1,2]}],
                db_connection_factory=f.connect,create_indexes=False,enable_maintenance=False)
            self.assertNotIn(1,visible())


if __name__=='__main__':unittest.main()
