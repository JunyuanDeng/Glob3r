import networkx as nx
from collections import deque, defaultdict

def build_graph(pairs, min_score, undirected=True):
    """
    pairs: list of (idx_i, idx_j, score)
    return: graph G
    """
    G = nx.Graph() if undirected else nx.DiGraph()
    for i, j, s in pairs:
        if s >= min_score:
            G.add_edge(i, j, weight=s)
    return G

def get_largest_component(G):
    """
    return: largest connected component node set (as set)
    """
    if G.number_of_nodes() == 0:
        return set()
    comps = list(nx.connected_components(G))
    comps.sort(key=len, reverse=True)
    return set(comps[0])

def closed_neighbors(G, v):
    """Closed neighborhood N[v] for undirected graph."""
    return set([v]) | set(G.neighbors(v))

def bfs_shortest_path_nodes(G, start, targets):
    """
    Find a shortest path from start to any node in targets.
    returns path node list, or None
    """
    if start in targets:
        return [start]
    visited = {start}
    parent = {start: None}
    q = deque([start])

    while q:
        u = q.popleft()
        for w in G.neighbors(u):
            if w in visited:
                continue
            visited.add(w)
            parent[w] = u
            if w in targets:
                # reconstruct
                path = [w]
                cur = w
                while parent[cur] is not None:
                    cur = parent[cur]
                    path.append(cur)
                path.reverse()
                return path
            q.append(w)
    return None

def construct_covering_path(G, component_nodes):
    """
    Construct a path ordering such that the closed neighborhood of path nodes
    covers the whole component_nodes (maximal connected component).

    Returns:
        path: list of node indices (order of traversal)
    """
    if not component_nodes:
        return []

    # Restrict to induced subgraph for the component
    H = G.subgraph(component_nodes).copy()

    # Precompute closed neighborhoods within H
    neigh_map = {v: closed_neighbors(H, v) for v in H.nodes()}

    covered = set()
    # Choose a good starting node: maximize immediate coverage
    start = max(component_nodes, key=lambda v: len(neigh_map[v]))
    path = [start]
    covered |= neigh_map[start]

    # We'll grow path by extending from the current end when possible.
    # If stuck, we will connect to another node on the path via BFS to continue.
    in_path = set(path)

    # Helper: choose next neighbor of current end that maximizes new coverage
    def best_neighbor_from(end_node, candidate_neighbors):
        best = None
        best_gain = -1
        for nb in candidate_neighbors:
            gain = len(neigh_map[nb] - covered)
            if gain > best_gain:
                best_gain = gain
                best = nb
        return best, best_gain

    # Main loop
    # We stop when covered includes all nodes in the component.
    while covered != component_nodes:
        end = path[-1]
        # Try extend from end first
        candidates = [nb for nb in H.neighbors(end)]
        nb, gain = best_neighbor_from(end, candidates)

        if nb is not None and gain > 0:
            # extend along an edge
            path.append(nb)
            covered |= neigh_map[nb]
            in_path.add(nb)
            continue

        # If no neighbor from end gives new coverage, we connect from any node already in path
        # to a node that would increase coverage, using shortest paths.
        targets = {v for v in component_nodes if len(neigh_map[v] - covered) > 0}
        if not targets:
            break  # should not happen

        best_path_extension = None
        best_total_gain = -1

        for anchor in list(in_path):
            ext = bfs_shortest_path_nodes(H, anchor, targets)
            if not ext:
                continue
            # ext starts at anchor; we'll append ext[1:] later
            # compute gain from new nodes in ext[1:]
            new_nodes = set(ext[1:])
            total_gain = len((set().union(*[neigh_map[x] for x in new_nodes])) - covered)
            if total_gain > best_total_gain:
                best_total_gain = total_gain
                best_path_extension = ext

        if not best_path_extension:
            # As a fallback, just pick any uncovered node and connect (might fail if graph disconnected,
            # but component_nodes implies connected so should work).
            uncovered = list(component_nodes - covered)
            target = uncovered[0]
            ext = bfs_shortest_path_nodes(H, path[-1], {target})
            if ext:
                # append ext[1:]
                path.extend(ext[1:])
                for v in ext[1:]:
                    covered |= neigh_map[v]
                in_path |= set(ext)
            else:
                break
        else:
            # append extension path
            anchor = best_path_extension[0]
            assert anchor in in_path
            to_add = best_path_extension[1:]
            path.extend(to_add)
            for v in to_add:
                covered |= neigh_map[v]
                in_path.add(v)

    return path

def reconstruct_order_from_salad(pairs, min_score):
    """
    pairs: list[(i, j, score)]
    returns: path list representing an order for the largest connected component
    """
    G = build_graph(pairs, min_score, undirected=True)

    comp = get_largest_component(G)
    if not comp:
        return []

    path = construct_covering_path(G, comp)
    return comp, path


# ------------------ Example usage ------------------
if __name__ == "__main__":
    # Example: (idx_i, idx_j, score)
    salad_pairs = [
        (0, 1, 0.9),
        (1, 2, 0.8),
        (2, 3, 0.7),
        (4, 5, 0.95),  # another component
    ]
    min_score = 0.75

    order = reconstruct_order_from_salad(salad_pairs, min_score)
    print("Order:", order)
