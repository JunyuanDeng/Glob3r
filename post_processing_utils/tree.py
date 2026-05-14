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




import heapq
def build_hierarchical_tree(G, selected_idx):
    N = G.number_of_nodes()
    parents = [-1] * N
    visited = [False] * N
    selected_set = set(selected_idx)
    
    # 1. 先构建 selected_idx 内部的 MST
    subgraph = G.subgraph(selected_idx)
    mst_selected = nx.maximum_spanning_tree(subgraph, weight='weight')
    
    # 将内部 MST 的关系写入 parents
    # 使用 BFS 从 root 开始填充
    root = selected_idx[0]
    parents[root] = root
    
    # 构建一个内部邻接表
    internal_adj = {node: [] for node in selected_idx}
    for u, v, d in mst_selected.edges(data=True):
        internal_adj[u].append(v)
        internal_adj[v].append(u)
    
    # 用队列进行遍历以确定 parents
    q = [root]
    visited[root] = True
    while q:
        u = q.pop(0)
        for v in internal_adj[u]:
            if not visited[v]:
                visited[v] = True
                parents[v] = u
                q.append(v)
    
    # 2. 现在所有 selected_idx 的节点 visited 都是 True
    # 且它们的 parent 关系已在内部 MST 中确定
    # 接下来让外部节点“依附”到这些已经 visited 的节点上
    
    pq = []
    # 遍历所有 selected_idx 节点，把它们连接到外部的边放入堆
    for u in selected_idx:
        for v, data in G[u].items():
            if not visited[v]: # v 是外部节点
                heapq.heappush(pq, (-data['weight'], v, u))
                
    # 3. 贪心扩展外部节点
    while pq:
        w_neg, v, u = heapq.heappop(pq)
        
        if visited[v]:
            continue
            
        visited[v] = True
        parents[v] = u # 外部节点 v 的父节点指向核心节点 u
        
        # 将 v 的邻居加入堆
        for neighbor, data in G[v].items():
            if not visited[neighbor]:
                heapq.heappush(pq, (-data['weight'], neighbor, v))
                
    return parents
