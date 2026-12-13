from __future__ import annotations

import json
import math
from pathlib import Path


class SpatialWorldGraph:
    """Directed observed cell transitions, not certified traversable routes.

    Scope must identify a game build and a coordinate space. Callers validate
    position samples and break continuity across non-traversal contexts.
    No reverse edge, shortcut, or navigation instruction is inferred.
    """

    VERSION = 1

    def __init__(
        self, path: str | Path, *, scope: str, cell_size: float,
        max_gap_seconds: float = 1.0, max_step: float = 4.0,
        max_nodes: int = 5000, max_edges: int = 15000,
        save_interval: float = 10.0,
    ) -> None:
        if not scope or any(not math.isfinite(v) or v <= 0 for v in (
            cell_size, max_gap_seconds, max_step, save_interval,
        )) or min(max_nodes, max_edges) < 1:
            raise ValueError("invalid spatial graph configuration")
        self.path = Path(path)
        self.scope = scope
        self.cell_size = cell_size
        self.max_gap_seconds = max_gap_seconds
        self.max_step = max_step
        self.max_nodes = max_nodes
        self.max_edges = max_edges
        self.save_interval = save_interval
        self.nodes: dict[str, int] = {}
        self.edges: dict[tuple[str, str], int] = {}
        self.dirty = False
        self.last_save_at = 0.0
        self.reset_continuity()
        self._load()

    def reset_continuity(self) -> None:
        self.previous: tuple[float, float, float] | None = None
        self.previous_cell: str | None = None
        self.previous_at: float | None = None

    def _key(self, position: tuple[float, float, float]) -> str:
        return ":".join(str(math.floor(v / self.cell_size)) for v in position)

    @staticmethod
    def _valid_key(key: object) -> bool:
        if not isinstance(key, str):
            return False
        try:
            parts = key.split(":")
            return len(parts) == 3 and all(str(int(p)) == p for p in parts)
        except ValueError:
            return False

    def observe(self, position: tuple[float, float, float] | None, now: float) -> None:
        if position is None or len(position) != 3 or not math.isfinite(now) or not all(
            math.isfinite(v) for v in position
        ):
            self.reset_continuity()
            return
        if self.previous_at is not None and (
            now <= self.previous_at or now - self.previous_at > self.max_gap_seconds
            or math.dist(self.previous, position) > self.max_step
        ):
            self.reset_continuity()
        key = self._key(position)
        if key not in self.nodes and len(self.nodes) >= self.max_nodes:
            self.reset_continuity()
            return
        if key != self.previous_cell:
            self.nodes[key] = self.nodes.get(key, 0) + 1
            self.dirty = True
            if self.previous_cell is not None:
                edge = (self.previous_cell, key)
                if edge in self.edges or len(self.edges) < self.max_edges:
                    self.edges[edge] = self.edges.get(edge, 0) + 1
        self.previous = position
        self.previous_cell = key
        self.previous_at = now

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or (
                raw.get("version"), raw.get("scope"), raw.get("cell_size")
            ) != (self.VERSION, self.scope, self.cell_size):
                return
            nodes = raw.get("nodes", {})
            edges = raw.get("edges", [])
            if not isinstance(nodes, dict) or not isinstance(edges, list):
                return
            for key, visits in nodes.items():
                if len(self.nodes) >= self.max_nodes:
                    break
                if self._valid_key(key) and type(visits) is int and visits > 0:
                    self.nodes[key] = visits
            for row in edges:
                if len(self.edges) >= self.max_edges:
                    break
                if not isinstance(row, list) or len(row) != 3:
                    continue
                a, b, count = row
                if (
                    isinstance(a, str) and isinstance(b, str) and a != b
                    and a in self.nodes and b in self.nodes
                    and type(count) is int and count > 0
                ):
                    self.edges[(a, b)] = count
        except (OSError, ValueError, TypeError):
            return

    def maybe_save(self, now: float, *, force: bool = False) -> bool:
        if not self.dirty or not math.isfinite(now):
            return False
        if not force and now - self.last_save_at < self.save_interval:
            return False
        payload = {
            "version": self.VERSION,
            "scope": self.scope,
            "cell_size": self.cell_size,
            "nodes": self.nodes,
            "edges": [[a, b, count] for (a, b), count in self.edges.items()],
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
            temporary.replace(self.path)
        except OSError:
            return False
        self.last_save_at = now
        self.dirty = False
        return True
