from queue import Queue
import numpy as np
import networkx as nx


def BFS(edges_list, root=0):
    visited = [False] * len(edges_list)
    parents = [-1] * len(edges_list)
    parents[root] = root

    q = Queue()
    visited[root] = True
    q.put(root)

    while not q.empty():
        current = q.get()
        for neighbor in edges_list[current]:
            if not visited[neighbor]:
                visited[neighbor] = True
                parents[neighbor] = current
                q.put(neighbor)
    return parents

def MaximumSpanningTree(G, N, root): 
    '''
        G: networkx graph
        N: number of images
        root: image index for reference view or world coordinate system
    '''   
    mst = nx.maximum_spanning_tree(G, weight='weight')
    edges_list = [[] for _ in range(N)]
    for u, v in mst.edges():
        edges_list[u].append(v)
        edges_list[v].append(u)
    
    parents_idx = BFS(edges_list, root)
    parents = [parents_idx[i] for i in range(len(parents_idx))]
    return parents, 0


def InitializeFromMaximumSpanningTree(G, N, root):
    '''
        G: networkx graph
        N: number of images
    '''   
    parents, root = MaximumSpanningTree(G, N, root)
    children = [[] for _ in range(N)]
    for idx, parent in enumerate(parents):
        if idx != root:
            children[parent].append(idx)
    q = Queue()
    q.put(root)

    while not q.empty():
        current = q.get()
        for child in children[current]:
            q.put(child)
        if current == root or parents[current] == -1:
            continue
        current_parent = parents[current]