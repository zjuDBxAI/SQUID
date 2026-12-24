import unittest
import os
from unittest.mock import patch

from . import update
from .common import ACLPattern
from . import test_incremental_update as regression


class QueryMaintenanceTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('SQUID_UPDATE_DB_TESTS') == '1', 'requires PostgreSQL')
    def test_batch_default_never_enters_extra_layout_refinement(self):
        fixture = regression.DatabaseUpdateTests()
        try:
            fixture.setUp()
            with patch.object(update._LocalPlanner, 'plan_query_refinement',
                              side_effect=AssertionError('Extra layout refinement must stay disabled')):
                result = fixture.apply([{'op': 'grant', 'document_id': 2, 'role_ids': [13]}],
                                       enable_maintenance=True)
            self.assertEqual(result.metadata['query_maintenance_policy'], 'existing_copy_routes_only')
            self.assertEqual(result.metadata.get('post_budget_query_operation_count', 0), 0)
        finally:
            fixture.doCleanups()

    def setUp(self):
        self.patterns = {
            1: ACLPattern(1, (1,), (1,), 100, 1, 1.0),
            2: ACLPattern(2, (1,), (2,), 100, 1, 1.0),
            3: ACLPattern(3, (2,), (3,), 10000, 1, 1.0),
        }

    def part(self, name, atoms, routes):
        return update._make_partition(name, cluster_id=0, pattern_ids=atoms,
            tenant_patterns=routes, patterns_by_id=self.patterns)

    @staticmethod
    def cost(**kwargs):
        return 1 + kwargs['partition_vectors'] / 1000

    def test_two_routes_replaced_by_existing_copy_without_unauthorized_atoms(self):
        parts = [self.part('a', [1], {1: {1}}), self.part('b', [2], {1: {2}}),
                 self.part('c', [1, 2, 3], {2: {3}})]
        # Make the alternate partition inexpensive, but it still holds an atom
        # forbidden to user 1. Physical copies do not grant authorization.
        self.patterns[3].vector_count = 1
        parts[2].vector_count = 201
        with patch.object(update, 'estimate_partition_query_cost', side_effect=self.cost):
            after, routes, meta = update._repair_routes_greedy(parts, self.patterns,
                affected_tenant_ids={1}, existing_routes=update._build_routes(parts))
        user_routes = [r for r in routes if r.tenant_id == 1]
        self.assertEqual([(r.partition_id, r.pattern_ids) for r in user_routes], [('c', (1, 2))])
        self.assertEqual([p.vector_count for p in after], [p.vector_count for p in parts])
        self.assertEqual(meta['route_optimization_routes_before'] - meta['route_optimization_routes_after'], 1)

    def test_expensive_single_route_does_not_replace_cheaper_cover(self):
        parts = [self.part('a', [1], {1: {1}}), self.part('b', [2], {1: {2}}),
                 self.part('c', [1, 2, 3], {2: {3}})]
        with patch.object(update, 'estimate_partition_query_cost', side_effect=self.cost):
            _, routes, _ = update._repair_routes_greedy(parts, self.patterns,
                affected_tenant_ids={1}, existing_routes=update._build_routes(parts))
        self.assertEqual({r.partition_id for r in routes if r.tenant_id == 1}, {'a', 'b'})

    def test_redundant_route_removed_and_second_pass_stable(self):
        self.patterns.pop(3)
        parts = [self.part('a', [1], {1: {1}}), self.part('b', [1, 2], {1: {1, 2}})]
        with patch.object(update, 'estimate_partition_query_cost', side_effect=self.cost):
            after, routes, _ = update._repair_routes_greedy(parts, self.patterns,
                affected_tenant_ids={1}, existing_routes=update._build_routes(parts))
            _, again, _ = update._repair_routes_greedy(after, self.patterns,
                affected_tenant_ids={1}, existing_routes=routes)
        self.assertEqual([(r.partition_id, r.pattern_ids) for r in routes],
                         [(r.partition_id, r.pattern_ids) for r in again])
        self.assertEqual(len(routes), 1)
        unused = next(p for p in after if p.partition_id == 'a')
        self.assertEqual(update._tenant_patterns_for_partition(unused, self.patterns), {})
