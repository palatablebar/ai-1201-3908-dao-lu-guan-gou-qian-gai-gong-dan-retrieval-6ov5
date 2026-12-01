from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction

from ..model import integer, mapping
from .contracts import canonical_order, render


@dataclass(frozen=True)
class Quota:
    routes: dict
    fill: bool
    maximum: int


def configure(rule):
    settings = rule.settings
    sizes = {key: integer(value, 'weight', 1, 50) for key,value in mapping(settings.get('weights', {}), 'weights').items()}
    fill = settings.get('redistribute', True)
    if type(fill) is not bool:
        raise ValueError('BAD_REDISTRIBUTION_FLAG')
    return Quota(sizes, fill, integer(settings.get('max_per_group', 10), 'max_per_group', 1, 30))


def apportion(weights, units):
    denominator = sum(weights.values())
    if not denominator:
        return {}
    exact = {key: Fraction(units * weight, denominator) for key, weight in weights.items()}
    whole = {key: int(quota) for key,quota in exact.items()}
    remainder = units - sum(whole.values())
    for key in sorted(exact, key=lambda key: (whole[key]-exact[key], key))[:remainder]:
        whole[key] += 1
    return whole


def budget_details(desired, picked, source):
    summary = []
    for group in sorted(desired):
        used = picked[group]
        capacity = len(source[group])+used
        drift = used-desired[group]
        decision = 'extra' if drift>0 else 'short' if drift<0 else 'met'
        row = {'group':group, 'assigned':desired[group], 'shown':used, 'in_supply':capacity,
               'deviation':drift, 'decision':decision}
        summary.append(row)
    return summary


def trace_fill(groups, budgets, used, backfilled):
    available = sum(len(entries) for entries in groups.values())
    shortage = 0
    above = 0
    vacant = 0
    for route, allocated in budgets.items():
        difference = used[route]-allocated
        if difference>=0:
            above += difference
        else:
            shortage -= difference
        if not groups[route]:
            vacant += allocated
    return {'budgeted':sum(budgets.values()),'used':sum(used.values()),'shortfall':shortage,
            'redistributed_entries':above,'remaining_candidates':available,
            'vacant_group_slots':vacant,'backfilled_slots':backfilled}


def slot_sources(output, planned, total_slots, backfilled_keys):
    records = []
    usage = defaultdict(int)
    for offset, hit in enumerate(output,1):
        domain = hit.row['group']
        usage[domain] += 1
        actual = usage[domain]
        phase = 'backfill' if hit.key in backfilled_keys else 'rotation'
        row = render(hit)
        row.update({'group_position':actual,'redistributed':phase=='backfill' or actual>planned[domain],
                    'phase':phase,
                    'quota_source':domain if phase=='rotation' else f'{domain}@backfill',
                    'decision_position':offset,'slots_at_request':total_slots})
        records.append(row)
    return records


def head_rank(bins, key):
    head = bins[key][0]
    return (-head.score, -head.row['revision'], head.key)


def decide(snapshot, request, cohort, pool, limit, rule):
    bins = defaultdict(deque)
    for hit in canonical_order(pool):
        bins[hit.row['group']].append(hit)
    # 配额按全部已配置工种与在场工种的并集计算，使空仓工种也保留名义配额。
    domains = set(rule.routes) | set(bins)
    weights = {key: rule.routes.get(key, 1) for key in domains}
    budgets = apportion(weights, limit)
    remaining = dict(budgets)
    taken = {key: 0 for key in budgets}
    output = []
    # 轮转阶段：每轮每个仍有余量且有候选的工种只出队头一名；同轮次序由队头
    # 高分决定（分数、修订号、键三级决胜），不跨组比较队尾候选。
    while len(output) < limit:
        active = [key for key in sorted((key for key in bins if bins[key]),
                                        key=lambda current: head_rank(bins, current))
                  if remaining.get(key, 0) > 0 and taken[key] < rule.maximum]
        if not active:
            break
        progressed = False
        for key in active:
            if len(output) >= limit:
                break
            output.append(bins[key].popleft())
            taken[key] += 1
            remaining[key] -= 1
            progressed = True
        if not progressed:
            break
    backfilled_keys = set()
    # 回填阶段：仅在显式开启 redistribute 时补位，并逐条明示补位来源；
    # 关闭时空仓工种的配额原样留空。
    if rule.fill and len(output) < limit:
        leftovers = canonical_order([hit for bucket in bins.values() for hit in bucket])
        for hit in leftovers:
            key = hit.row['group']
            if taken[key] < rule.maximum and len(output) < limit:
                output.append(hit)
                taken[key] += 1
                backfilled_keys.add(hit.key)
    details = slot_sources(output, budgets, limit, backfilled_keys)
    return {'items': details, 'allocation': taken, 'slot_trace':budget_details(budgets,taken,bins),
            'planned_allocation': budgets, 'unused_slots': limit-len(output),
            'totals':trace_fill(bins,budgets,taken,len(backfilled_keys))}
