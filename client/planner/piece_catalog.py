from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from client.core.board import Board
from client.core.pieces import ALL_PIECES


@dataclass(frozen=True)
class PieceMeta:
    name: str
    piece: np.ndarray
    key: str
    height: int
    width: int
    cells: int


def piece_footprint(piece: np.ndarray) -> np.ndarray:
    cells, h, w = Board.get_footprint(piece)
    out = np.zeros((h, w), dtype=np.int8)
    for r, c in cells:
        out[int(r), int(c)] = 1
    return out


def key_from_matrix(matrix: np.ndarray) -> str:
    return "/".join("".join("1" if int(c) else "0" for c in row) for row in matrix)


def footprint_from_grid(grid: np.ndarray) -> Optional[np.ndarray]:
    rows, cols = np.where(grid != 0)
    if len(rows) == 0:
        return None
    r0, r1 = int(rows.min()), int(rows.max())
    c0, c1 = int(cols.min()), int(cols.max())
    return grid[r0 : r1 + 1, c0 : c1 + 1].astype(np.int8)


def _alias_rank(name: str) -> tuple[int, str]:
    if re.match(r"^I\d+_(0|90|180|270)$", name):
        return (1, name)
    return (0, name)


def build_piece_catalog() -> tuple[List[PieceMeta], Dict[str, List[PieceMeta]]]:
    metas: List[PieceMeta] = []
    by_key: Dict[str, List[PieceMeta]] = {}

    for name, piece in sorted(ALL_PIECES.items()):
        fp = piece_footprint(piece)
        key = key_from_matrix(fp)
        meta = PieceMeta(
            name=name,
            piece=piece,
            key=key,
            height=int(fp.shape[0]),
            width=int(fp.shape[1]),
            cells=int(fp.sum()),
        )
        metas.append(meta)
        by_key.setdefault(key, []).append(meta)

    for key in by_key:
        by_key[key].sort(key=lambda meta: _alias_rank(meta.name))

    return metas, by_key


def parse_pattern(raw: str) -> str | None:
    cleaned = raw.strip().replace(" ", "")
    if not cleaned:
        return None

    rows = cleaned.split("/")
    if not rows:
        return None

    normalized: list[str] = []
    width = None
    for row in rows:
        row = row.replace("X", "1").replace("#", "1").replace(".", "0")
        if any(ch not in {"0", "1"} for ch in row):
            return None
        if width is None:
            width = len(row)
        if len(row) != width:
            return None
        normalized.append(row)

    return "/".join(normalized)
