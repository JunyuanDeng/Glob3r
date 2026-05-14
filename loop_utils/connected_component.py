from collections import defaultdict

def build_index_multi(loop_results):
    idx2info = defaultdict(list)
    for pos, lst in enumerate(loop_results):
        for i in lst:
            idx2info[i].append((pos, lst))
    return idx2info

def merge_indices(loop_closures):
    parent = {}

    # 并查集查找根节点
    def find(i):
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    # 并查集合并两个节点
    def union(i, j):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    # 1. 初始化并查集并执行合并
    for closure in loop_closures:
        idx1, idx2 = closure[0], closure[1]
        if idx1 not in parent: parent[idx1] = idx1
        if idx2 not in parent: parent[idx2] = idx2
        union(idx1, idx2)

    # 2. 将属于同一个根节点的索引聚集在一起
    groups = defaultdict(list)
    for node in parent:
        root = find(node)
        groups[root].append(node)

    # 3. 转换为列表输出
    return [sorted(g) for g in groups.values()]

def get_sorted_adjacency(loop_closures):
    # 1. 使用 set 存储，自动去重
    adj = defaultdict(set)

    for idx1, idx2, _ in loop_closures:
        # 确保无向性：a连接b，同时也意味着b连接a
        adj[idx1].add(idx1)
        adj[idx1].add(idx2)
        
        adj[idx2].add(idx2)
        adj[idx2].add(idx1)

    # 2. 对每一个 key 对应的 list 进行从小到大排序
    # 3. 对字典本身按照 key 从小到大排序
    sorted_keys = sorted(adj.keys())
    
    result = {}
    for k in sorted_keys:
        result[k] = sorted(list(adj[k]))
        
    return result



def get_special_sorted_adjacency(loop_closures):
    # 1. 建立邻接表
    adj = defaultdict(set)
    for idx1, idx2, _ in loop_closures:
        if idx1 != idx2:  # 如果不是自环
            adj[idx1].add(idx2)
            adj[idx2].add(idx1)
        else:
            # 确保即使是自环，该 idx 也会出现在字典中
            adj[idx1].add(idx1)

    # 2. 格式化结果
    result = {}
    # 对字典的 key 进行排序，方便有序查看
    for k in sorted(adj.keys()):
        # 获取所有邻居并剔除掉 key 本身（如果存在的话）
        neighbors = adj[k]
        if k in neighbors:
            neighbors.remove(k)
        
        # 对剩下的邻居从小到大排序
        sorted_neighbors = sorted(list(neighbors))
        
        # 结果：[当前idx] + [排好序的邻居]
        result[k] = [k] + sorted_neighbors
        
    return result
