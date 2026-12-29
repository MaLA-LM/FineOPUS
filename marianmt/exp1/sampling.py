from __future__ import annotations

import random


def rank_sample_ranges(
    total_rows: int,
    selected_rows: int,
    world_size: int,
    rank: int,
    seed: int,
    strata_per_rank: int = 128,
) -> list[tuple[int, int]]:
    """Build an exact deterministic fixed-sample plan for one DDP rank.

    ``selected_rows`` is the exact experiment data budget. For equal DDP work
    it must be divisible by ``world_size``. The sampled membership is fixed for
    the whole run; only traversal order changes when the pool is cycled.
    """
    if total_rows <= 0:
        raise ValueError("total_rows must be positive")
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if not 0 <= rank < world_size:
        raise ValueError("Invalid rank")
    if selected_rows <= 0 or selected_rows > total_rows:
        raise ValueError("Invalid selected_rows")
    if selected_rows % world_size:
        raise ValueError("selected_rows must be divisible by world_size")
    if strata_per_rank <= 0:
        raise ValueError("strata_per_rank must be positive")

    region_start = total_rows * rank // world_size
    region_stop = total_rows * (rank + 1) // world_size
    region_size = region_stop - region_start
    quota = selected_rows // world_size
    if quota > region_size:
        raise ValueError("Per-rank quota exceeds its disjoint corpus region")
    if quota == 0:
        return []

    strata = min(strata_per_rank, quota, region_size)
    rng = random.Random(seed + 1_000_003 * rank)
    ranges: list[tuple[int, int]] = []
    for index in range(strata):
        left = region_start + region_size * index // strata
        right = region_start + region_size * (index + 1) // strata
        size = right - left
        take_before = quota * (left - region_start) // region_size
        take_after = quota * (right - region_start) // region_size
        take = take_after - take_before
        if take == 0:
            continue
        if take > size:
            raise AssertionError("Stratified allocation exceeded stratum size")
        if take == size:
            ranges.append((left, take))
            continue
        offset = rng.randrange(size)
        first = min(take, size - offset)
        ranges.append((left + offset, first))
        if first < take:
            ranges.append((left, take - first))
    if sum(count for _, count in ranges) != quota:
        raise AssertionError("Range plan does not match exact rank quota")
    return ranges


def shuffled_ranges(
    ranges: list[tuple[int, int]], seed: int, rank: int, cycle: int
) -> list[tuple[int, int]]:
    """Change traversal order without changing fixed sampled membership."""
    result = list(ranges)
    rng = random.Random(seed + 10_000_019 * (cycle + 1) + 1_000_003 * rank)
    rng.shuffle(result)
    return result


def skip_prefix(ranges: list[tuple[int, int]], skip: int) -> list[tuple[int, int]]:
    """Drop exactly ``skip`` examples from a range plan for checkpoint resume."""
    if skip < 0:
        raise ValueError("skip must be non-negative")
    output = []
    remaining = skip
    for start, count in ranges:
        if remaining >= count:
            remaining -= count
            continue
        if remaining:
            start += remaining
            count -= remaining
            remaining = 0
        output.append((start, count))
    if remaining:
        raise ValueError("Cannot skip beyond selected range plan")
    return output
