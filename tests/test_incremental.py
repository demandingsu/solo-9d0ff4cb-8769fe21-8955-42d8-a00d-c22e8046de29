"""增量分区求解测试：分区规则、缓存复用、合区拆区、无解留缓存、
以及与整张求解（solver.solve）结果一致的随机对照。

直接运行：python -m unittest tests.test_incremental -v
"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "app"))

from incremental import RegionCache, partition_regions
from solver import MAX_MASK, solve


def pad(masks):
    """把遮片列表补齐到 MAX_MASK 块。"""
    return masks + [[] for _ in range(MAX_MASK - len(masks))]


class PartitionTest(unittest.TestCase):
    def test_same_mask_groups_cells_and_chains_merge(self):
        # 遮片0 盖 {0,1}，遮片1 盖 {1,2}：经遮片1 传递，0/1/2 连成一区；
        # 格子 3 无遮片露出，各自成区。
        regions = partition_regions(4, pad([[0, 1], [1, 2]]))
        cells = [r[0] for r in regions]
        self.assertEqual(cells, [(0, 1, 2), (3,)])
        # 第一区包含遮片 0、1；第二区（孤立格）没有遮片。
        self.assertEqual([j for j, _ in regions[0][1]], [0, 1])
        self.assertEqual(regions[1][1], ())

    def test_disjoint_masks_form_separate_regions(self):
        regions = partition_regions(4, pad([[0, 1], [2]]))
        cells = [r[0] for r in regions]
        self.assertEqual(cells, [(0, 1), (2,), (3,)])

    def test_no_masks_means_every_cell_its_own_region(self):
        regions = partition_regions(3, pad([]))
        self.assertEqual([r[0] for r in regions], [(0,), (1,), (2,)])


class RegionCacheTest(unittest.TestCase):
    def test_reuse_after_target_change_in_one_region(self):
        cache = RegionCache()
        masks = pad([[0, 1], [2]])
        first = cache.solve([3, 3, 2, 0], masks, [])
        self.assertEqual(cache.last_round, {"regions": 3, "solved": 3, "reused": 0})

        # 只改格子 2 的目标：{2} 区重解，{0,1} 区与孤立格 {3} 复用。
        second = cache.solve([3, 3, 5, 0], masks, [])
        self.assertEqual(cache.last_round, {"regions": 3, "solved": 1, "reused": 2})
        self.assertEqual(second, solve([3, 3, 5, 0], masks, []))
        self.assertEqual(cache.solved_total, 4)

    def test_register_log_only_resolves_touched_region(self):
        cache = RegionCache()
        masks = pad([[0], [1], [2]])
        cache.solve([5, 5, 5], masks, [])
        self.assertEqual(cache.last_round["solved"], 3)

        # 登记遮片2 实照 2 秒：只有 {1} 区剩余量变化。
        result = cache.solve([5, 5, 5], masks, [(1, 2)])
        self.assertEqual(cache.last_round, {"regions": 3, "solved": 1, "reused": 2})
        self.assertEqual(result, solve([5, 5, 5], masks, [(1, 2)]))

    def test_merge_then_split_regions_reuses_earlier_results(self):
        cache = RegionCache()
        masks = pad([[0, 1], [2]])
        targets = [3, 3, 2, 0]

        first = cache.solve(targets, masks, [])
        self.assertEqual(cache.last_round, {"regions": 3, "solved": 3, "reused": 0})

        # 加一块跨区遮片 [1,2]：{0,1} 与 {2} 合并成 {0,1,2}，按新分区求解。
        merged_masks = pad([[0, 1], [2], [1, 2]])
        merged = cache.solve(targets, merged_masks, [])
        self.assertEqual(cache.last_round, {"regions": 2, "solved": 1, "reused": 1})
        self.assertEqual(merged, solve(targets, merged_masks, []))

        # 撤掉跨区遮片：一区拆回两区，指纹与首轮一致，全部复用、零求解。
        split = cache.solve(targets, masks, [])
        self.assertEqual(cache.last_round, {"regions": 3, "solved": 0, "reused": 3})
        self.assertEqual(split, first)
        self.assertEqual(split, solve(targets, masks, []))
        # 三轮累计只真正求解了 4 个区（首轮 3 + 合并轮 1）。
        self.assertEqual(cache.solved_total, 4)

    def test_infeasible_round_keeps_region_results_for_reuse(self):
        cache = RegionCache()
        masks = pad([[0], [1]])
        targets = [4, 4]
        first = cache.solve(targets, masks, [])
        self.assertTrue(first["feasible"])
        self.assertEqual(cache.last_round["solved"], 2)

        # 登记遮片1 实照 5 秒：格子0 超目标，整单撤下；
        # {1} 区指纹未变直接复用，{0} 区新指纹（剩余 -1）求解一次并留缓存。
        over = cache.solve(targets, masks, [(0, 5)])
        self.assertFalse(over["feasible"])
        self.assertEqual(over["overexposed"], [0])
        self.assertEqual(cache.last_round, {"regions": 2, "solved": 1, "reused": 1})
        self.assertEqual(over, solve(targets, masks, [(0, 5)]))

        # 撤销该条实照：两区指纹都回到首轮，零求解恢复可行补照单。
        restored = cache.solve(targets, masks, [])
        self.assertEqual(cache.last_round, {"regions": 2, "solved": 0, "reused": 2})
        self.assertEqual(restored, first)

    def test_fingerprint_includes_each_masks_coverage(self):
        # 遮片编号集合相同、露格并集相同，但各遮片内部覆盖不同，
        # 缓存不得互相命中（否则会把可行误判成无解或反之）。
        cache = RegionCache()
        masks_a = pad([[0, 1], [1]])  # 可行：遮片1 照3、遮片2 照2
        masks_b = pad([[0], [0, 1]])  # 无解：格子1 只能由遮片2 补 5 秒，会超格子0
        targets = [3, 5]

        got_a = cache.solve(targets, masks_a, [])
        self.assertTrue(got_a["feasible"])
        got_b = cache.solve(targets, masks_b, [])
        self.assertFalse(got_b["feasible"])
        self.assertEqual(got_b, solve(targets, masks_b, []))
        # 两区指纹不同，两轮都真正求解。
        self.assertEqual(cache.solved_total, 2)

    def test_empty_plan_and_overexposed_shortcuts_match(self):
        cache = RegionCache()
        masks = pad([[0, 1]])
        done = cache.solve([3, 3], masks, [(0, 3)])
        self.assertEqual(done, solve([3, 3], masks, [(0, 3)]))
        self.assertEqual(done["steps"], [])


class ConsistencyTest(unittest.TestCase):
    """分区增量求解与整张求解的随机对照。"""

    def _random_instance(self, rng):
        n = rng.randint(1, 16)
        targets = [rng.randint(0, 12) for _ in range(n)]
        masks = []
        for _ in range(MAX_MASK):
            if rng.random() < 0.3:
                masks.append([])
            else:
                masks.append([c for c in range(n) if rng.random() < 0.4])
        applied = [
            (rng.randrange(MAX_MASK), rng.randint(1, 6))
            for _ in range(rng.randint(0, 5))
        ]
        return targets, masks, applied

    def test_random_instances_match_whole_sheet_solve(self):
        rng = random.Random(20261129)
        for trial in range(400):
            targets, masks, applied = self._random_instance(rng)
            expected = solve(targets, masks, applied)
            got = RegionCache().solve(targets, masks, applied)
            self.assertEqual(
                got,
                expected,
                f"第 {trial} 轮不一致：targets={targets} masks={masks} applied={applied}",
            )

    def test_random_walk_with_shared_cache_matches_each_round(self):
        # 同一缓存连续 60 轮随机改动（改目标/改遮片/登记/清空实照），
        # 每轮结果都必须与整张求解一致。
        rng = random.Random(7)
        cache = RegionCache()
        n = 9
        targets = [rng.randint(0, 12) for _ in range(n)]
        masks = [[c for c in range(n) if rng.random() < 0.3] for _ in range(MAX_MASK)]
        applied = []
        for step in range(60):
            action = rng.randrange(4)
            if action == 0:
                targets[rng.randrange(n)] = rng.randint(0, 12)
            elif action == 1:
                cover = masks[rng.randrange(MAX_MASK)]
                cell = rng.randrange(n)
                if cell in cover:
                    cover.remove(cell)
                else:
                    cover.append(cell)
                    cover.sort()
            elif action == 2:
                if len(applied) < 6:
                    applied.append((rng.randrange(MAX_MASK), rng.randint(1, 3)))
            else:
                applied = []
            expected = solve(targets, masks, applied)
            got = cache.solve(targets, masks, applied)
            self.assertEqual(
                got,
                expected,
                f"第 {step} 步不一致：targets={targets} masks={masks} applied={applied}",
            )
        # 走了多轮，缓存应当确实复用过（否则说明测试没覆盖到复用路径）。
        self.assertGreater(cache.reused_total, 0)


if __name__ == "__main__":
    unittest.main()
