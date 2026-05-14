import numpy as np
from collections import defaultdict, deque
import random

class ImageReorderer:
    def __init__(self, pairs_list, threshold=0.5):
        """
        初始化重排序器
        :param pairs_list: List of tuples (idx_i, idx_j, score)
        :param threshold: 过滤掉分数过低的匹配对，减少噪声干扰
        """
        self.pairs = []
        # 使用邻接表存储图，节省内存：node -> [(neighbor, score), ...]
        self.adjacency = defaultdict(list) 
        self.nodes_set = set()
        
        for i, j, score in pairs_list:
            if score >= threshold:
                self.pairs.append((i, j, score))
                self.adjacency[i].append((j, score))
                self.adjacency[j].append((i, score))
                self.nodes_set.add(i)
                self.nodes_set.add(j)
        
        # 对每个节点的邻居按分数降序排序，加速后续贪心查找
        for node in self.adjacency:
            self.adjacency[node].sort(key=lambda x: x[1], reverse=True)

    def find_connected_components(self):
        """
        使用 BFS 找出所有连通分量
        返回：List of sets (每个集合包含属于该分量的节点索引)
        """
        visited = set()
        components = []
        
        for start_node in self.nodes_set:
            if start_node in visited:
                continue
            
            component = set()
            queue = deque([start_node])
            
            while queue:
                node = queue.popleft()
                if node in visited:
                    continue
                visited.add(node)
                component.add(node)
                
                for neighbor, _ in self.adjacency[node]:
                    if neighbor not in visited:
                        queue.append(neighbor)
            
            components.append(component)
        
        return components

    def get_largest_component_nodes(self):
        """
        获取最大连通区域的节点列表
        """
        components = self.find_connected_components()
        if not components:
            return []
        
        # 按大小排序，取第一个（最大的那个）
        largest_comp = max(components, key=len)
        return list(largest_comp)

    def generate_pseudo_stream_sequence(self, nodes_subset=None):
        """
        在指定节点子集中生成伪流式序列
        策略：改进的贪心算法 (Greedy Search with Local Restart)
        """
        if nodes_subset is None:
            nodes_subset = self.get_largest_component_nodes()
        
        target_nodes = set(nodes_subset)
        sequence = []
        visited = set()
        
        # 1. 选择起始点：优先选择度数（连接数）最多的点，或者随机
        # 这里选择度数最大的点作为起点，通常能获得更长的初始链
        start_node = None
        max_degree = -1
        
        for node in target_nodes:
            # 计算在当前子图中的有效度数
            degree = len([n for n, _ in self.adjacency[node] if n in target_nodes])
            if degree > max_degree:
                max_degree = degree
                start_node = node
        
        if start_node is None and target_nodes:
            start_node = list(target_nodes)[0]
        
        current_node = start_node
        sequence.append(current_node)
        visited.add(current_node)
        
        remaining = target_nodes - visited
        
        # 2. 贪心扩展
        while remaining:
            best_next = None
            best_score = -np.inf
            
            # 检查当前节点的未访问邻居
            candidates = []
            for neighbor, score in self.adjacency[current_node]:
                if neighbor in remaining:
                    candidates.append((neighbor, score))
            
            if candidates:
                # 直接选当前邻居中分数最高的
                candidates.sort(key=lambda x: x[1], reverse=True)
                best_next, best_score = candidates[0]
            else:
                # 死胡同：当前节点没有未访问的邻居
                # 策略：在剩余节点中寻找一个“连接最紧密”的节点作为跳跃点
                # 这里的逻辑是：找到剩余节点中，与已访问集合（特别是刚访问的点）有最强连接的点
                
                best_jump_score = -np.inf
                best_jump_node = None
                
                # 简单启发式：遍历剩余节点，找它和任何已访问节点的最好连接
                # 为了效率，只检查与当前序列末尾几个点的连接，或者随机采样
                # 这里采用全量扫描但只做一次，因为 remaining 通常在减小
                for node in remaining:
                    local_best = -np.inf
                    # 检查该节点与已访问节点的连接强度
                    for v, s in self.adjacency[node]:
                        if v in visited and s > local_best:
                            local_best = s
                    
                    if local_best > best_jump_score:
                        best_jump_score = local_best
                        best_jump_node = node
                
                if best_jump_node is None:
                    # 极端情况：完全断开（理论上不应发生，因为我们在连通分量内）
                    break
                
                best_next = best_jump_node
            
            # 更新状态
            sequence.append(best_next)
            visited.add(best_next)
            remaining.remove(best_next)
            current_node = best_next

        return sequence