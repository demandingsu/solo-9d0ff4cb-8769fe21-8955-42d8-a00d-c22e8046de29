"""按遮片连通性分区 + 逐区结果缓存的增量求解。

分区规则（只看当前遮片，与目标、实照无关）：
- 同一块遮片露出的格子归在一区；
- 经多块遮片传递连起来的格子同属一区；
- 任何遮片都照不到的格子各自成区。

每区指纹 = (区内各遮片编号及其露格, 露格升序, 各格还差的秒数)。
改目标、改遮片、登记或撤销实照后，指纹不变的区直接复用缓存结果，
指纹变化的区重新求解并写入缓存。一块遮片把两区连成一区、或改掉
遮片使一区拆开，都按新分区求解；拆开后的区若与历史某轮指纹一致
（例如改回旧遮片），仍可命中缓存。即使整单因某区无解被撤下，
本轮各区结果也照常留在缓存里供下轮复用。

指纹为何包含每块遮片各自的露格，而不只是"遮片编号集合 + 露格并集"：
编号集合与露格并集相同的两组遮片，内部覆盖关系可能不同
（如遮片1={A,B}、遮片2={B} 与 遮片1={A}、遮片2={A,B}），
解会不同，因此指纹必须带上每块遮片自己的露格才安全。

正确性：区与区之间不共享遮片（同一块遮片露出的格子必在同一区），
各区的最少照光方案互不影响，总步数即各区步数之和；且整张求解与
逐区求解共用 solver.plan_for_remaining 的同一枚举与回溯顺序，
所以有解时合并出的补照单（遮片、秒数、顺序）与原先整张求解完全
一致。tests/test_incremental.py 里有随机对照测试逐轮验证这一点。
"""

from collections import OrderedDict

try:  # 兼容 `python app/app.py` 与包式启动，同 app.py 的处理。
    from solver import plan_for_remaining
except ModuleNotFoundError:  # pragma: no cover - 仅包式启动时走此分支
    from app.solver import plan_for_remaining

# 无解原因文案与 solver.solve 保持一致，页面提示不随求解路径变化。
REASON_OVEREXPOSED = "已有格子实照秒数超过目标，不可能恰好达标。"
REASON_NO_SOLUTION = "现有遮片无法组合出各格恰好达标的曝光量（无解）。"


def partition_regions(n_cells, masks):
    """按遮片连通性把格子划分成区。

    返回 [region, ...]，每个 region 为
        (cells, region_masks)
    其中 cells 是区内格子索引的升序元组，region_masks 是
    ((mask_idx, frozenset(露格)), ...) 按遮片编号升序。
    空遮片不属于任何区；未被任何遮片露出的格子各自成单格区。
    输出按区内最小格子编号排序，保证同样的输入得到同样的分区顺序。
    """
    parent = list(range(n_cells))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for cover in masks:
        cells = list(cover)
        for c in cells[1:]:
            union(cells[0], c)

    groups = {}
    for c in range(n_cells):
        groups.setdefault(find(c), []).append(c)

    regions = []
    for cells in groups.values():
        cells.sort()
        cell_set = set(cells)
        region_masks = tuple(
            (j, frozenset(masks[j]))
            for j in range(len(masks))
            if masks[j] and cell_set.intersection(masks[j])
        )
        regions.append((tuple(cells), region_masks))
    regions.sort(key=lambda region: region[0][0])
    return regions


def _region_fingerprint(cells, region_masks, remaining):
    """区指纹：遮片编号及各自露格、露格升序、各格还差的秒数。"""
    return (
        tuple((j, tuple(sorted(cover))) for j, cover in region_masks),
        cells,
        tuple(remaining[c] for c in cells),
    )


def _solve_region(cells, region_masks, remaining):
    """求解单区，返回 (feasible, steps)。

    steps 为 ((mask_idx, seconds), ...) 按遮片编号升序，只含正秒项。
    """
    # 区内各格已达标：无需照光。
    if all(remaining[c] == 0 for c in cells):
        return (True, ())
    # 区内有格子已超目标：不可能恰好达标。
    if any(remaining[c] < 0 for c in cells):
        return (False, ())
    # 孤立格（无遮片露出）仍差秒数：无解。
    if not region_masks:
        return (False, ())

    # 区外格子置 0，让搜索只关注本区；区内遮片本就碰不到区外格子。
    local = [0] * len(remaining)
    for c in cells:
        local[c] = remaining[c]
    assignment = plan_for_remaining(local, list(region_masks))
    if assignment is None:
        return (False, ())
    steps = tuple(
        (idx, secs) for idx, secs in sorted(assignment.items()) if secs > 0
    )
    return (True, steps)


class RegionCache:
    """逐区求解结果缓存（进程内累积，跨轮复用）。

    每轮 solve() 后 last_round 记录本轮分区数、新求解区数、复用区数；
    solved_total / reused_total 为累计值，用于核对求解次数。
    """

    def __init__(self, max_entries=1024):
        self._cache = OrderedDict()
        self._max_entries = max_entries
        self.solved_total = 0
        self.reused_total = 0
        self.last_round = {"regions": 0, "solved": 0, "reused": 0}

    def clear(self):
        self._cache.clear()
        self.solved_total = 0
        self.reused_total = 0
        self.last_round = {"regions": 0, "solved": 0, "reused": 0}

    def solve(self, targets, masks, applied):
        """与 solver.solve 相同的输入与返回结构，内部按区增量求解。"""
        n = len(targets)
        remaining = list(targets)
        for mask_idx, seconds in applied:
            if not (0 <= mask_idx < len(masks)):
                raise ValueError(f"实照记录引用了不存在的遮片 {mask_idx}")
            for cell in masks[mask_idx]:
                remaining[cell] -= seconds

        overexposed = [i for i, r in enumerate(remaining) if r < 0]
        regions = partition_regions(n, masks)

        solved = 0
        reused = 0
        steps_all = []
        any_infeasible = False
        for cells, region_masks in regions:
            key = _region_fingerprint(cells, region_masks, remaining)
            hit = self._cache.get(key)
            if hit is None:
                hit = _solve_region(cells, region_masks, remaining)
                self._cache[key] = hit
                if len(self._cache) > self._max_entries:
                    self._cache.popitem(last=False)  # 淘汰最久未用的区
                solved += 1
            else:
                self._cache.move_to_end(key)
                reused += 1
            feasible, steps = hit
            if feasible:
                steps_all.extend(steps)
            else:
                any_infeasible = True

        self.solved_total += solved
        self.reused_total += reused
        self.last_round = {
            "regions": len(regions),
            "solved": solved,
            "reused": reused,
        }

        # 任一区无解（含超目标）就撤下整张补照单；本轮各区结果已入缓存。
        if overexposed:
            return {
                "feasible": False,
                "steps": [],
                "remaining": remaining,
                "overexposed": overexposed,
                "reason": REASON_OVEREXPOSED,
            }
        if any_infeasible:
            return {
                "feasible": False,
                "steps": [],
                "remaining": remaining,
                "overexposed": [],
                "reason": REASON_NO_SOLUTION,
            }
        return {
            "feasible": True,
            "steps": [
                {"mask": idx, "seconds": secs}
                for idx, secs in sorted(steps_all)
            ],
            "remaining": remaining,
            "overexposed": [],
            "reason": "",
        }
