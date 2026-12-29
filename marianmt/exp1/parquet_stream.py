from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset

from .sampling import rank_sample_ranges, shuffled_ranges, skip_prefix


@dataclass(frozen=True)
class RowGroup:
    file: Path
    row_group: int
    start: int
    stop: int


class ParquetIndex:
    def __init__(self, files: list[Path]):
        self.files = files
        self.groups: list[RowGroup] = []
        cursor = 0
        for file in files:
            parquet = pq.ParquetFile(file)
            for row_group in range(parquet.metadata.num_row_groups):
                count = parquet.metadata.row_group(row_group).num_rows
                self.groups.append(RowGroup(file, row_group, cursor, cursor + count))
                cursor += count
        self.total_rows = cursor
        self.group_stops = [group.stop for group in self.groups]

    def iter_range(
        self, start: int, count: int, source_column: str, target_column: str
    ) -> Iterator[tuple[str, str]]:
        stop = start + count
        if start < 0 or stop > self.total_rows:
            raise IndexError((start, count, self.total_rows))
        position = start
        group_index = bisect.bisect_right(self.group_stops, position)
        while position < stop:
            group = self.groups[group_index]
            local_start = position - group.start
            local_stop = min(group.stop, stop) - group.start
            table = pq.ParquetFile(group.file).read_row_group(
                group.row_group, columns=[source_column, target_column]
            )
            table = table.slice(local_start, local_stop - local_start)
            sources = table[source_column].to_pylist()
            targets = table[target_column].to_pylist()
            for source, target in zip(sources, targets, strict=True):
                if not isinstance(source, str) or not isinstance(target, str):
                    raise ValueError(
                        f"Non-string/null pair at global row {position}; "
                        "the inventory must describe usable rows without runtime skipping"
                    )
                yield source, target
                position += 1
            group_index += 1


class PairIterableDataset(IterableDataset):
    def __init__(
        self,
        files: list[Path],
        source_column: str,
        target_column: str,
        available_pairs: int,
        controlled_pairs: int,
        world_size: int,
        rank: int,
        sampling_seed: int,
        skip_examples: int = 0,
        cycle: int = 0,
    ):
        super().__init__()
        self.index = ParquetIndex(files)
        if self.index.total_rows != available_pairs:
            raise ValueError(
                f"Parquet metadata changed: manifest={available_pairs}, actual={self.index.total_rows}"
            )
        self.source_column = source_column
        self.target_column = target_column
        ranges = rank_sample_ranges(
            available_pairs,
            controlled_pairs,
            world_size,
            rank,
            sampling_seed,
        )
        ranges = shuffled_ranges(ranges, sampling_seed, rank, cycle)
        self.ranges = skip_prefix(ranges, skip_examples)

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        if worker is not None:
            raise RuntimeError("Use num_workers=0; exact resume relies on one iterator per rank")
        for start, count in self.ranges:
            for source, target in self.index.iter_range(
                start, count, self.source_column, self.target_column
            ):
                yield {"source_text": source, "target_text": target}


def files_from_manifest(row: dict[str, str]) -> list[Path]:
    return [Path(item) for item in json.loads(row["data_files_json"])]
