from collections import defaultdict
import heapq
import numpy as np


def match_profiles(y, fold, seed):
    """Disjoint, maximum-cardinality pairs per exact total and fold; tie-breaks use the fixed seed."""
    rng = np.random.default_rng(seed)
    strata = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(y):
        total = int(row.sum())
        if 0 < total < 3 * len(row):
            strata[int(fold[i]), total][tuple(row)].append(i)
    pairs = []
    for key in sorted(strata):
        groups = list(strata[key].values())
        for indices in groups:
            rng.shuffle(indices)
        heap = [(-len(indices), rng.random(), g) for g, indices in enumerate(groups)]
        heapq.heapify(heap)
        before = len(pairs)
        sizes = [len(g) for g in groups]
        while len(heap) > 1:
            first, second = heapq.heappop(heap), heapq.heappop(heap)
            pairs.append((groups[first[2]].pop(), groups[second[2]].pop()))
            for size, _, index in (first, second):
                if size < -1:
                    heapq.heappush(heap, (size + 1, rng.random(), index))
        assert len(pairs) - before == min(sum(sizes) // 2, sum(sizes) - max(sizes))
    pairs = np.array(pairs, dtype=int)
    a, b = pairs.T
    assert len(pairs) * 2 == len(np.unique(pairs))
    assert np.array_equal(fold[a], fold[b]) and np.array_equal(y[a].sum(1), y[b].sum(1))
    assert np.all(np.any(y[a] != y[b], axis=1))
    return pairs
