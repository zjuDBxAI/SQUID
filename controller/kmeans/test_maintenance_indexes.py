"""Index maintenance regressions in disposable schemas.

Run with SQUID_UPDATE_DB_TESTS=1 and the existing PostgreSQL test connection.
"""
from dataclasses import replace
from unittest.mock import patch
from psycopg2 import sql
from . import storage, update, online
from .test_incremental_update import DatabaseUpdateTests


class IndexMaintenanceTests(DatabaseUpdateTests):
    def partition(self):
        return storage.load_current_partitions(refresh=True, db_connection_factory=self.connect)[0]

    def make_index(self, table):
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql.SQL(
                    'CREATE INDEX custom_maintenance_ann ON {} USING hnsw (vector vector_l2_ops) '
                    'WITH (m=8,ef_construction=16)').format(sql.Identifier(table)))

    def test_deferred_index_restores_options_and_vectors(self):
        part = self.partition()
        self.make_index(part.table_name)
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql.SQL('SELECT block_id,vector::text FROM {} WHERE document_id=1 ORDER BY block_id')
                            .format(sql.Identifier(part.table_name)))
                before = cur.fetchall()
        with patch.object(online, 'enabled', return_value=False):
            definitions = self.repo.insert_documents_into_partition(part, [(1, 99)], defer_vector_indexes=True)
        self.assertEqual(len(definitions), 1)
        update._restore_deferred_vector_indexes(definitions, db_connection_factory=self.connect)
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql.SQL('SELECT block_id,vector::text FROM {} WHERE document_id=1 ORDER BY block_id')
                            .format(sql.Identifier(part.table_name)))
                self.assertEqual(before, cur.fetchall())
                cur.execute(sql.SQL('SELECT DISTINCT pattern_id FROM {} WHERE document_id=1')
                            .format(sql.Identifier(part.table_name)))
                self.assertEqual(cur.fetchall(), [(99,)])
                cur.execute('SELECT indexdef FROM pg_indexes WHERE schemaname=%s AND indexname=%s',
                            [self.schema, 'custom_maintenance_ann'])
                definition = cur.fetchone()[0]
                self.assertIn("m='8'", definition)
                self.assertIn("ef_construction='16'", definition)

    def test_online_write_preserves_live_index_even_if_deferral_requested(self):
        part = self.partition()
        self.make_index(part.table_name)
        def index_state():
            with self.connect() as conn, conn.cursor() as cur:
                cur.execute('SELECT c.oid,p.indexdef FROM pg_indexes p '
                    'JOIN pg_namespace n ON n.nspname=p.schemaname '
                    'JOIN pg_class c ON c.relnamespace=n.oid AND c.relname=p.indexname '
                    'WHERE p.schemaname=%s AND p.indexname=%s',
                    [self.schema, 'custom_maintenance_ann'])
                return cur.fetchone()
        before = index_state()
        with patch.object(online, 'enabled', return_value=True):
            definitions = self.repo.insert_documents_into_partition(part, [(1, 99)], defer_vector_indexes=True)
        self.assertEqual(definitions, [])
        self.assertEqual(index_state(), before)
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(sql.SQL('SELECT DISTINCT pattern_id FROM {} WHERE document_id=1')
                .format(sql.Identifier(part.table_name)))
            self.assertEqual(cur.fetchall(), [(99,)])

    def test_failed_write_rolls_back_index_drop(self):
        part = self.partition()
        self.make_index(part.table_name)
        with self.assertRaises(Exception):
            self.repo.insert_documents_into_partition(part, [(1, None)], defer_vector_indexes=True)
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT count(*) FROM pg_indexes WHERE schemaname=%s AND indexname=%s',
                            [self.schema, 'custom_maintenance_ann'])
                self.assertEqual(cur.fetchone()[0], 1)
                cur.execute(sql.SQL('SELECT count(*) FROM {} WHERE document_id=1')
                            .format(sql.Identifier(part.table_name)))
                self.assertEqual(cur.fetchone()[0], 2)

    def test_parallel_indexes_use_supplied_schema(self):
        part = self.partition()
        second = replace(part, table_name='parallel_second', partition_id='parallel_second')
        storage.materialize_partition(second, db_connection_factory=self.connect)
        update._build_maintenance_indexes([part, second], index_type='hnsw',
            vector_index_min_vectors=1, parallel=True, db_connection_factory=self.connect)
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT count(*) FROM pg_indexes WHERE schemaname=%s AND tablename=ANY(%s) AND indexdef LIKE %s',
                            [self.schema, [part.table_name, second.table_name], '%USING hnsw%'])
                self.assertEqual(cur.fetchone()[0], 2)
