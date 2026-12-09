import numpy as np
import pytest
from promptguard.dedup_utils import UnionFind, cluster_near_duplicates


def test_union_find_transitivity():
    uf = UnionFind(5)
    uf.union(0, 1)
    uf.union(1, 2)
    uf.union(3, 4)
    assert uf.find(0) == uf.find(2)
    assert uf.find(3) == uf.find(4)
    assert uf.find(0) != uf.find(3)


def _families(n_fam=6, per=15, dim=64, noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_fam, dim))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    X = np.vstack([b + rng.normal(scale=noise, size=(per, dim)) for b in base])
    truth = np.repeat(np.arange(n_fam), per)
    return X, truth


def test_each_template_family_becomes_one_group():
    X, truth = _families()
    g = cluster_near_duplicates(X, threshold=0.92, device="cpu", block_size=32)
    assert len(set(g)) == 6
    for fam in range(6):
        assert len(set(g[truth == fam])) == 1          # family never split
    assert len({tuple(sorted(set(truth[g == k]))) for k in set(g)}) == 6   # families never merged


def test_block_size_does_not_change_the_result():
    X, _ = _families(seed=3)
    a = cluster_near_duplicates(X, 0.92, device="cpu", block_size=7)
    b = cluster_near_duplicates(X, 0.92, device="cpu", block_size=500)
    assert (a == b).all()


def test_raising_threshold_only_refines_groups():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 32)) + np.repeat(rng.normal(size=(30, 32)), 10, axis=0) * 2
    low = cluster_near_duplicates(X, 0.2, device="cpu", block_size=64)
    high = cluster_near_duplicates(X, 0.6, device="cpu", block_size=64)
    for k in set(high):                                 # every strict group sits inside one loose group
        assert len(set(low[high == k])) == 1


def test_chaining_merges_indirectly_similar_rows():
    # A~B and B~C but A!~C -> single-linkage puts all three in one group
    def unit(deg):
        r = np.deg2rad(deg)
        return [np.cos(r), np.sin(r)]
    X = np.array([unit(0), unit(20), unit(40)])         # cos(20deg)=0.94 > 0.92, cos(40deg)=0.77 < 0.92
    g = cluster_near_duplicates(X, 0.92, device="cpu")
    assert len(set(g)) == 1
