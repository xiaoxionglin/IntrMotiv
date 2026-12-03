"""Task-free marginal reachability value of a directed connection."""
from collections import deque

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


class BridgeValue:
    """Count newly reachable ordered state pairs after one hypothetical edge."""

    def __init__(self, nodes, edges):
        self.index = {node: i for i, node in enumerate(nodes)}
        edges = [(self.index[u], self.index[v]) for u, v in edges]
        source, target = np.asarray(edges, dtype=int).reshape(-1, 2).T
        matrix = csr_matrix((np.ones(len(edges)), (source, target)), shape=(len(nodes), len(nodes)))
        count, self.component = connected_components(matrix, directed=True, connection="strong")
        self.sizes = np.bincount(self.component, minlength=count)
        dag = [set() for _ in range(count)]
        incoming = [set() for _ in range(count)]
        for a, b in zip(self.component[source], self.component[target]):
            if a != b:
                dag[a].add(b)
                incoming[b].add(a)
        self.incoming = incoming
        self.descendants = [0] * count
        for node, group in enumerate(self.component):
            self.descendants[group] |= 1 << node
        degree = [len(children) for children in dag]
        leaves = deque(i for i, n in enumerate(degree) if not n)
        while leaves:
            b = leaves.popleft()
            for a in incoming[b]:
                self.descendants[a] |= self.descendants[b]
                degree[a] -= 1
                if degree[a] == 0:
                    leaves.append(a)
        self.cached = {}
        self.ancestry = {}

    def ancestry_size(self, origin):
        """Number of known states that could use a new edge from this origin."""
        component = int(self.component[self.index[origin]])
        if component in self.ancestry:
            return self.ancestry[component]
        queue = [component]
        visited = {component}
        total = 0
        while queue:
            node = queue.pop()
            total += int(self.sizes[node])
            for parent in self.incoming[node] - visited:
                visited.add(parent)
                queue.append(parent)
        self.ancestry[component] = total
        return total

    def gain(self, origin, successor):
        a, b = [int(self.component[self.index[node]]) for node in (origin, successor)]
        key = (a, b)
        if key in self.cached:
            return self.cached[key]
        if (self.descendants[a] >> self.index[successor]) & 1:
            return 0
        value = 0
        frontier = [a]
        visited = {a}
        reachable = self.descendants[b]
        while frontier:
            node = frontier.pop()
            value += int(self.sizes[node]) * (reachable & ~self.descendants[node]).bit_count()
            for parent in self.incoming[node] - visited:
                visited.add(parent)
                frontier.append(parent)
        self.cached[key] = value
        return value
