from dataclasses import replace

from gridmark.crew_load.contracts import Cohort
from gridmark.shift_queue.contracts import DisplayPolicy, surviving
from gridmark.shift_queue.service import choose_with_metrics
from gridmark.model import Candidate, Request, record
from tests.fixture import Base, QUERY, SAMPLE


class TestSelection(Base):
    def setUp(self):
        super().setUp()
        self.publish()
        self.snapshot = self.desk.catalog.read()
        self.request = Request.parse(QUERY)
        row = record(SAMPLE)
        self.hit = Candidate(row['key'], row, 1.0, ({'type':'passage','begin':0,'end':len(row['body']),'match':1.0},))

    def select(self, hits, request=None, state=None):
        return choose_with_metrics(state or self.snapshot, request or self.request, Cohort(), hits)

    def test_empty_pool_has_zero_coverage_without_division(self):
        result = self.select([])
        self.assertEqual(result['status'], 'no_match')
        self.assertIsNone(result['selection_metrics']['mean_score'])
        self.assertEqual(result['selection_metrics']['eligible'], 0)

    def test_zero_feature_never_escapes_selection(self):
        response = self.select([replace(self.hit, signal=0.0)])
        self.assertEqual(response['items'], [])
        self.assertEqual(response['below_floor'], 1)

    def test_selection_reports_actual_rows(self):
        out = self.select([self.hit])
        self.assertEqual([item['key'] for item in out['items']], ['first'])
        self.assertEqual(out['selection_metrics']['shown'], 1)
        self.assertEqual(out['selection_metrics']['mean_score'], 1.0)

    def test_selected_rows_do_not_expose_private_attributes(self):
        row = self.hit.row | {'attributes': {'internal_reference':'HIDDEN_TOKEN', 'entity':'xyz'}}
        clean = self.select([replace(self.hit, row=row)])
        self.assertNotIn('HIDDEN_TOKEN', repr(clean))
        self.assertNotIn('attributes', clean['items'][0])

    def test_largest_remainders_conserve_available_slots(self):
        from gridmark.shift_queue.quota import apportion
        self.assertEqual(apportion({'a':3,'b':2,'c':1},7), {'a':4,'b':2,'c':1})
        self.assertEqual(apportion({'z':1,'a':1},1), {'z':0,'a':1})
        self.assertEqual(apportion({}, 0), {})

    def test_redistribution_materializes_requested_slots(self):
        crowd = [replace(self.hit, key='hit-'+str(i), row=self.hit.row | {'group':'other'}) for i in range(3)]
        output = self.select([self.hit, *crowd], request=replace(self.request,limit=3))
        self.assertEqual(sum(output['allocation'].values()),3)
        self.assertEqual(sum(output['planned_allocation'].values()),3)
        self.assertEqual(output['unused_slots'],0)


def _hit(key, group, score, revision=1):
    row = record(SAMPLE)
    return Candidate(key, row | {'group': group, 'title': key}, score,
                     ({'type': 'passage', 'begin': 0, 'end': 1, 'match': score},))


def _policy(**overrides):
    settings = {'weights': {'telecom': 3, 'electric': 2}, 'max_per_group': 10}
    settings.update(overrides)
    return {'selection': {'floor': 0.0, 'request_cap': 15, **settings}}


class TestQuotaRotation(Base):
    def setUp(self):
        super().setUp()
        self.publish()
        self.snapshot = self.desk.catalog.read()
        self.request = replace(Request.parse(QUERY), limit=5)

    def decide(self, hits, policy=None):
        from gridmark.shift_queue.quota import configure, decide
        snap = replace(self.snapshot, policy=policy or _policy())
        rule = configure(DisplayPolicy.load(snap.policy))
        return decide(snap, self.request, Cohort(), surviving(hits, DisplayPolicy.load(snap.policy)),
                      min(self.request.limit, 15), rule)

    def test_round_order_uses_head_score_not_group_name(self):
        # telecom 与 electric 同为 1 个余量时，electric 队头分更高则先行；
        # 旧实现按 (-余量, 组名) 会让字母序靠前的 electric 先行——这里两组余量相同，
        # 改用分数构造：telecom 队头 0.5，electric 队头 0.9，electric 先出。
        hits = [_hit('t1', 'telecom', .5), _hit('t2', 'telecom', .4), _hit('t3', 'telecom', .3),
                _hit('e1', 'electric', .9), _hit('e2', 'electric', .2)]
        order = [item['key'] for item in self.decide(hits)['items']]
        self.assertEqual(order[0], 'e1')
        self.assertEqual(order[1], 't1')

    def test_high_weight_tail_never_overtakes_other_group_urgent_order(self):
        # telecom 权重 3 配额 3、electric 权重 2 配额 2。telecom 第三个（尾单，0.3）
        # 不得压在 electric 急单（0.9/0.8）之前。
        hits = [_hit('t1', 'telecom', .55), _hit('t2', 'telecom', .45), _hit('t3', 'telecom', .30),
                _hit('e1', 'electric', .90), _hit('e2', 'electric', .80)]
        order = [item['key'] for item in self.decide(hits)['items']]
        self.assertEqual(order.index('e1'), 0)
        self.assertLess(order.index('e1'), order.index('t3'))
        self.assertLess(order.index('e2'), order.index('t3'))
        self.assertEqual(order, ['e1', 't1', 'e2', 't2', 't3'])

    def test_identical_inputs_reproduce_identical_ordering(self):
        hits = [_hit('t%d' % i, 'telecom', .5 - i * .05) for i in range(3)] + \
               [_hit('e%d' % i, 'electric', .9 - i * .1) for i in range(2)]
        first = [item['key'] for item in self.decide(hits)['items']]
        shuffled = list(reversed(hits))
        second = [item['key'] for item in self.decide(shuffled)['items']]
        self.assertEqual(first, second)

    def test_closed_redistribution_leaves_vacant_group_quota_empty(self):
        # electric 空仓且关闭回填：其名义配额保留但不被 telecom 静默占用。
        snap = replace(self.snapshot, policy=_policy(redistribute=False))
        from gridmark.shift_queue.quota import configure, decide
        rule = configure(DisplayPolicy.load(snap.policy))
        hits = [_hit('t%d' % i, 'telecom', .9 - i * .1) for i in range(5)]
        result = decide(snap, self.request, Cohort(), hits, 5, rule)
        self.assertEqual(result['planned_allocation']['electric'], 2)
        self.assertEqual(result['allocation']['electric'], 0)
        self.assertEqual(result['allocation']['telecom'], 3)
        self.assertEqual(result['unused_slots'], 2)
        self.assertEqual(result['totals']['vacant_group_slots'], 2)
        self.assertEqual(result['totals']['backfilled_slots'], 0)
        self.assertTrue(all(item['phase'] == 'rotation' for item in result['items']))

    def test_open_redistribution_marks_every_backfill_entry_explicitly(self):
        # electric 空仓但开启回填：telecom 补满 5 个位置，补位条目带 phase/quota_source 明示。
        hits = [_hit('t%d' % i, 'telecom', .9 - i * .1) for i in range(5)]
        result = self.decide(hits)
        self.assertEqual(len(result['items']), 5)
        self.assertEqual(result['unused_slots'], 0)
        backfilled = [item for item in result['items'] if item['phase'] == 'backfill']
        self.assertEqual(len(backfilled), 2)
        for item in backfilled:
            self.assertTrue(item['redistributed'])
            self.assertEqual(item['quota_source'], 'telecom@backfill')
        self.assertEqual(result['totals']['backfilled_slots'], 2)
        self.assertEqual(result['totals']['vacant_group_slots'], 2)
        rotation = [item for item in result['items'] if item['phase'] == 'rotation']
        self.assertEqual(len(rotation), 3)
        self.assertTrue(all(item['quota_source'] == 'telecom' for item in rotation))

