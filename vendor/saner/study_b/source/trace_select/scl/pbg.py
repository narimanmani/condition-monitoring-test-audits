from __future__ import annotations

from typing import Dict, Iterable, List, Set, Tuple

from trace_select.models import BehaviorEdge, BehaviorNode


class PromptBehaviorGraph:
    """Behavior-space graph built from clustered execution steps."""

    def __init__(self) -> None:
        self.nodes: Dict[str, BehaviorNode] = {}
        self.edges: Dict[str, BehaviorEdge] = {}
        self.covered_nodes: Set[str] = set()
        self.covered_edges: Set[Tuple[str, str]] = set()
        self.node_weights: Dict[str, float] = {}
        self.edge_weights: Dict[str, float] = {}

    def add_node(self, node: BehaviorNode) -> None:
        existing = self.nodes.get(node.node_id)
        if existing is not None:
            if node.centroid is not None:
                existing.centroid = node.centroid
            existing.member_step_ids = sorted(set(existing.member_step_ids + node.member_step_ids))
            existing.exposures = sorted(set(existing.exposures + node.exposures))
            existing.severity = max(existing.severity, node.severity)
            existing.metadata.update(node.metadata)
            node = existing
        self.nodes[node.node_id] = node
        self.node_weights[node.node_id] = float(node.severity)

    def add_edge(self, src: str, dst: str, severity: float | None = None) -> None:
        edge_id = f"{src}->{dst}"
        current = self.edges.get(edge_id)
        base_weight = ((self.node_weights.get(src, 1.0) + self.node_weights.get(dst, 1.0)) / 2.0)
        edge = current or BehaviorEdge(
            source_node_id=src,
            target_node_id=dst,
            weight=base_weight,
            severity=severity if severity is not None else base_weight,
            transition_count=0,
        )
        edge.transition_count += 1
        if severity is not None:
            edge.severity = max(edge.severity, severity)
        edge.weight = max(edge.weight, base_weight)
        self.edges[edge_id] = edge
        self.edge_weights[edge_id] = edge.weight

    def mark_node_covered(self, node_id: str) -> None:
        if node_id in self.nodes:
            self.covered_nodes.add(node_id)

    def mark_edge_covered(self, src: str, dst: str) -> None:
        edge_id = f"{src}->{dst}"
        if edge_id in self.edges:
            self.covered_edges.add((src, dst))

    def nodes_for_dependency(self, dependency_name: str) -> List[str]:
        return sorted(
            node_id
            for node_id, node in self.nodes.items()
            if dependency_name in node.exposures or dependency_name in node.metadata.get("dependencies", [])
        )

    def uncovered_high_risk_nodes(self, threshold: int = 4) -> List[str]:
        return sorted(
            node_id
            for node_id, node in self.nodes.items()
            if node.severity >= threshold and node_id not in self.covered_nodes
        )

    def uncovered_high_risk_edges(self, threshold: float = 4.0) -> List[str]:
        return sorted(
            edge_id
            for edge_id, edge in self.edges.items()
            if edge.severity >= threshold and (edge.source_node_id, edge.target_node_id) not in self.covered_edges
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "nodes": {key: node.to_dict() for key, node in self.nodes.items()},
            "edges": {key: edge.to_dict() for key, edge in self.edges.items()},
            "covered_nodes": sorted(self.covered_nodes),
            "covered_edges": [list(edge) for edge in sorted(self.covered_edges)],
            "node_weights": self.node_weights,
            "edge_weights": self.edge_weights,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object] | None) -> "PromptBehaviorGraph":
        graph = cls()
        if not payload:
            return graph
        for key, value in payload.get("nodes", {}).items():
            graph.nodes[key] = BehaviorNode(**value)
        raw_edges = payload.get("edges", {})
        if isinstance(raw_edges, dict):
            for key, value in raw_edges.items():
                graph.edges[key] = BehaviorEdge(**value)
        else:
            for src, dst in raw_edges:
                edge = BehaviorEdge(source_node_id=src, target_node_id=dst)
                graph.edges[edge.edge_id] = edge
        graph.covered_nodes = set(payload.get("covered_nodes", []))
        graph.covered_edges = {tuple(item) for item in payload.get("covered_edges", [])}
        graph.node_weights = {k: float(v) for k, v in payload.get("node_weights", {}).items()}
        graph.edge_weights = {k: float(v) for k, v in payload.get("edge_weights", {}).items()}
        return graph


