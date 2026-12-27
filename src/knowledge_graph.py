from collections import defaultdict, deque
from typing import Dict, List, Tuple


class KnowledgeGraph:
    def __init__(self, triplets=None):
        self.triplets = []
        self.adjacency = defaultdict(list)
        for triplet in triplets or []:
            self.add_triplet(triplet)

    def add_triplet(self, triplet: Dict):
        required = ("subject", "relation", "object")
        if not all(str(triplet.get(key, "")).strip() for key in required):
            return
        item = dict(triplet)
        key = (item["subject"].casefold(), item["relation"].casefold(),
               item["object"].casefold(), item.get("source", ""), item.get("page", 0))
        if any((t["subject"].casefold(), t["relation"].casefold(),
                t["object"].casefold(), t.get("source", ""), t.get("page", 0)) == key
               for t in self.triplets):
            return
        self.triplets.append(item)
        self.adjacency[item["subject"].casefold()].append(item)
        # Add reverse adjacency so a query can traverse from either endpoint.
        self.adjacency[item["object"].casefold()].append({
            **item, "_reverse": True
        })

    def find_entities(self, query: str) -> List[str]:
        terms = set(query.casefold().split())
        found = []
        for triplet in self.triplets:
            for entity in (triplet["subject"], triplet["object"]):
                entity_terms = set(entity.casefold().split())
                if entity.casefold() in query.casefold() or (entity_terms & terms):
                    if entity not in found:
                        found.append(entity)
        return found

    def bfs(self, start_entities: List[str], max_hops: int = 2) -> List[Dict]:
        queue = deque((entity.casefold(), 0) for entity in start_entities)
        visited = {(entity.casefold(), 0) for entity in start_entities}
        collected, seen_triplets = [], set()
        while queue:
            node, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for edge in self.adjacency.get(node, []):
                identity = (edge["subject"], edge["relation"], edge["object"],
                            edge.get("source", ""), edge.get("page", 0))
                if identity not in seen_triplets:
                    collected.append(edge)
                    seen_triplets.add(identity)
                next_node = (edge["subject"] if edge.get("_reverse") else edge["object"]).casefold()
                state = (next_node, depth + 1)
                if state not in visited:
                    visited.add(state)
                    queue.append(state)
        return collected

    def to_dot(self) -> str:
        lines = ["digraph KnowledgeGraph {", 'rankdir="LR";',
                 'node [shape=box, style="rounded,filled", fillcolor="#EAF2F8"];']
        nodes = set()
        for t in self.triplets:
            s, o = t["subject"], t["object"]
            if s not in nodes:
                lines.append(f'"{s.replace(chr(34), chr(39))}";')
                nodes.add(s)
            if o not in nodes:
                lines.append(f'"{o.replace(chr(34), chr(39))}";')
                nodes.add(o)
            label = t["relation"].replace('"', "'")
            lines.append(f'"{s}" -> "{o}" [label="{label}"];')
        lines.append("}")
        return "\n".join(lines)
