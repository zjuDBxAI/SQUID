"""SQL sources shared by SQUID search and the PostgreSQL benchmark."""
from psycopg2 import sql
from .common import UPDATE_TOMBSTONE_TABLE

def live_partition_source(table_name,partition_id,pattern_ids,*,tombstone_table=UPDATE_TOMBSTONE_TABLE):
    from . import permission_updates,online
    partition_id=online.tombstone_key(table_name,partition_id)
    if permission_updates.uses_inherited_source(table_name):
        return permission_updates.query_source(table_name,partition_id,pattern_ids,tombstone_table=tombstone_table)
    return sql.SQL('(SELECT live_row.* FROM {} AS live_row WHERE live_row.pattern_id=ANY({}::bigint[]) AND {} '
        'AND NOT EXISTS (SELECT 1 FROM {} AS dead WHERE dead.partition_id={} AND dead.block_id=live_row.block_id '
        'AND dead.document_id=live_row.document_id))').format(sql.Identifier(table_name),sql.Literal(list(pattern_ids)),
        online.sql_guard(),sql.Identifier(tombstone_table),sql.Literal(str(partition_id)))
