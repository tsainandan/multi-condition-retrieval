"""Score a saved run for one group of query types."""

GROUPS = {
    "AND": ("AND-2", "AND-3"),  # decides success
    "AND-2": ("AND-2",),
    "AND-3": ("AND-3",),
    "ONE": ("ONE",),
    "OR": ("OR",),
    "NOT": ("NOT",),
    "ALL": ("AND-2", "AND-3", "ONE", "OR", "NOT"),  # published results average over all of them
}


def query_scores(run, queries, gold, group, metric):
    """Map each query id in the group to metric(correct documents, ranked documents)."""
    return {
        q.id: metric(gold[q.id], run[q.id])
        for q in queries
        if q.type in GROUPS[group] and q.id in run and gold[q.id]
    }


def gain_is_real(on_and, on_all, margin):
    """The rule of the last test-set run (PLAN-5.md, section 11). A gain is (average, low end, high end)."""
    return on_and[0] >= margin and on_and[1] > 0 and on_all[1] > 0


def verdict(gain):
    """Rule 1 of PLAN-6.md. A gain is (average, low end, high end)."""
    if gain[1] > 0:
        return "helps"
    return "hurts" if gain[2] < 0 else "no difference shown"


def breaks_down(gain, limit):
    """Rule 2 of PLAN-6.md: whether the loss is larger than the limit for certain."""
    return gain[2] < -limit


def finds_more(gain, margin):
    """Rule 1 of PLAN-8.md: large enough, and not by chance."""
    return gain[0] >= margin and gain[1] > 0


def holds_in_general(on_all, by_type):
    """Rule 2 of PLAN-8.md: a certain gain over all queries, and no query type that loses for certain."""
    return on_all[1] > 0 and all(gain[2] >= 0 for gain in by_type)


def first_page_stays(gains, limit):
    """Rule 3 of PLAN-8.md: no group loses more than the limit for certain."""
    return all(gain[2] >= -limit for gain in gains)


def depth_to_build(gains, share):
    """The smaller depth if it keeps this share of the larger one's average gain. `gains` maps depth to gain."""
    small, large = sorted(gains)
    return small if gains[small] >= share * gains[large] - 1e-12 else large


def facts_win(gains, ahead, margin):
    """Rule 1 of PLAN-11.md: on every deciding score, large enough, not by chance, and ahead in each repeat."""
    return all(finds_more(gain, margin) for gain in gains.values()) and all(map(all, ahead.values()))


def no_harm(gains, limit):
    """Rule 2 of PLAN-11.md: no group loses more than the limit on average."""
    return all(gain[0] >= -limit for gain in gains.values())
