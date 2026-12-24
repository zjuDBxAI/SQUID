"""Separate searchable publication from optional physical maintenance."""
from contextlib import ExitStack
import os
import unittest
from unittest.mock import patch

from . import update, online, permission_updates as permissions
from .test_incremental_update import DatabaseUpdateTests


@unittest.skipUnless(os.environ.get('SQUID_UPDATE_DB_TESTS') == '1', 'requires PostgreSQL')
class StagedMaintenanceTests(unittest.TestCase):
    def setUp(self):
        fixture = DatabaseUpdateTests('test_insert_and_remove_entire_atom')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.connect = fixture.connect
        self.patch = patch.object(permissions, 'get_db_connection', self.connect)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        online.prepare(factory=self.connect)

    def state(self):
        c = self.connect()
        try:
            with c.cursor() as x:
                x.execute('SELECT block_id,document_id,vector::text,xmin::text FROM documentblocks ORDER BY 1,2')
                vectors = x.fetchall()
                x.execute('SELECT role_id,document_id,xmin::text FROM permissionassignment ORDER BY 1,2')
                return vectors, x.fetchall()
        finally:
            c.close()

    def publish(self, events):
        return update.apply_kmeans_update_batch(events, db_connection_factory=self.connect,
            create_indexes=False, enable_maintenance=False)

    def maintain(self, docs):
        with ExitStack() as stack:
            for method in ('apply_independent_data_batch', 'apply_permission_batch',
                           'grant_document_roles', 'revoke_document_roles',
                           'delete_main_document_data', 'upsert_document_blocks'):
                stack.enter_context(patch.object(update.KMeansUpdateRepository, method,
                    side_effect=AssertionError('maintenance must not replay base updates')))
            return update.maintain_kmeans_layout(document_ids=docs,
                db_connection_factory=self.connect, create_indexes=False)

    def test_compacts_published_deletes_without_replaying_them(self):
        docs = list(range(1, 11))
        published = self.publish([{'op': 'delete', 'document_id': d} for d in docs])
        self.assertFalse(published.accepted_operations)
        before = self.state()
        result = self.maintain(docs)
        self.assertEqual(self.state(), before)
        self.assertEqual(result.applied_count, 0)
        self.assertEqual(result.metadata['tombstone_count_recorded'], 0)
        self.assertTrue(result.metadata['maintenance_only'])
        self.assertTrue(result.rewritten_partition_ids)

    def test_permission_reuse_is_safe_to_maintain_without_replaying_grant(self):
        self.publish([{'op': 'acl_update', 'document_id': 1, 'tenant_ids': [1, 2, 3]}])
        before = self.state()
        self.maintain([1])
        self.assertEqual(self.state(), before)
        repo = update.KMeansUpdateRepository(db_connection_factory=self.connect)
        self.assertEqual(repo.fetch_document_tenant_ids({1})[1], (1, 2, 3))

    def test_rejects_events_in_maintenance_only_mode(self):
        with self.assertRaisesRegex(ValueError, 'cannot contain update events'):
            update.apply_kmeans_update_batch([{'op': 'delete', 'document_id': 1}],
                maintenance_document_ids=[1], db_connection_factory=self.connect)

    def test_fragment_fill_replaces_tombstoned_conflicting_copy(self):
        # Move one document physically out of its original Atom. Its old copy
        # remains tombstoned in the original partition.
        update.apply_kmeans_update_batch([{'op':'acl_update','document_id':1,'tenant_ids':[3]}],
            permission_strategy='legacy',enable_maintenance=False,create_indexes=False,
            db_connection_factory=self.connect)
        # Restore the ACL using inheritance: the serving copy stays in the
        # other partition until the canonical-Atom compatibility bridge runs.
        self.publish([{'op':'acl_update','document_id':1,'tenant_ids':[1,2]}])
        before=self.state()
        from . import search
        reader=self.connect()
        reader.autocommit=True
        def visible(cur):
            docs=set()
            for route in online.request()['routes'].get(1,()):
                statement,args=search._build_authorized_query(route,query_vector='[0,0]',limit=100)
                cur.execute(statement,args)
                docs.update(r[1] for r in cur.fetchall())
            return docs
        try:
            with reader.cursor() as cur:
                with online.snapshot(cur,1):
                    old_visible=visible(cur)
                    self.assertIn(1,old_visible)
                    self.maintain([1])
                    self.assertEqual(visible(cur),old_visible)
                with online.snapshot(cur,1):
                    self.assertIn(1,visible(cur))
        finally:
            reader.close()
        self.assertEqual(self.state(),before)
        from psycopg2 import sql
        from . import storage
        parts=storage.load_current_partitions(refresh=True,db_connection_factory=self.connect)
        c=self.connect()
        try:
            with c.cursor() as x:
                for part in parts:
                    key=online.tombstone_key(part.table_name,part.partition_id)
                    x.execute(sql.SQL('SELECT DISTINCT b.document_id FROM {} b '
                        'WHERE NOT EXISTS(SELECT 1 FROM kmeans_update_tombstones t '
                        'WHERE t.partition_id=%s AND t.document_id=b.document_id AND t.block_id=b.block_id)')
                        .format(sql.Identifier(part.table_name)),[key])
                    self.assertEqual({r[0] for r in x.fetchall()},set(part.document_ids))
        finally:
            c.close()


if __name__ == '__main__':
    unittest.main()
