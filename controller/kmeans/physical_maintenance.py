"""Physical cleanup experiments; never modify atom assignment or tenant routes.

Call between serialized update batches. VACUUM runs outside transactions.
"""
import time
from psycopg2 import sql
from .common import UPDATE_TOMBSTONE_TABLE


def maintain_partition_storage(partitions, *, db_connection_factory,
                               purge=False, vacuum=False, analyze=True):
    started=time.perf_counter()
    stats={'deleted_rows':0,'cleared_tombstones':0,'cleared_partition_ids':[],'purge_seconds':0.0,
           'vacuum_analyze_seconds':0.0,'tables':len(partitions)}
    if purge:
        t=time.perf_counter()
        conn=db_connection_factory()
        try:
            with conn.cursor() as cur:
                for p in partitions:
                    from .online import tombstone_key
                    key=tombstone_key(p.table_name,p.partition_id)
                    cur.execute(sql.SQL('SELECT EXISTS(SELECT 1 FROM {} WHERE partition_id=%s)').format(sql.Identifier(UPDATE_TOMBSTONE_TABLE)),[key])
                    if not cur.fetchone()[0]:
                        continue
                    cur.execute(sql.SQL('DELETE FROM {} p USING {} t WHERE t.partition_id=%s AND p.block_id=t.block_id AND p.document_id=t.document_id')
                        .format(sql.Identifier(p.table_name),sql.Identifier(UPDATE_TOMBSTONE_TABLE)),[key])
                    stats['deleted_rows']+=cur.rowcount
                    cur.execute(sql.SQL('DELETE FROM {} WHERE partition_id=%s').format(sql.Identifier(UPDATE_TOMBSTONE_TABLE)),[key])
                    stats['cleared_tombstones']+=cur.rowcount
                    stats['cleared_partition_ids'].append(str(p.partition_id))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        stats['purge_seconds']=time.perf_counter()-t
    if vacuum or analyze:
        t=time.perf_counter()
        conn=db_connection_factory()
        try:
            conn.autocommit=True
            with conn.cursor() as cur:
                prefix='VACUUM (ANALYZE) ' if vacuum and analyze else 'VACUUM ' if vacuum else 'ANALYZE '
                for table in [p.table_name for p in partitions]+[UPDATE_TOMBSTONE_TABLE]:
                    cur.execute(sql.SQL(prefix+'{}').format(sql.Identifier(table)))
        finally:
            conn.close()
        stats['vacuum_analyze_seconds']=time.perf_counter()-t
    stats['seconds']=time.perf_counter()-started
    return stats
