from collections import deque
from heapq import heappush, heappop, heapify
from sys import setrecursionlimit

setrecursionlimit(10**6)

# 目录：
# 基础. dfs(n, graph, s)              从 s 出发的访问标记列表
#       bfs(n, graph, s)              (访问标记列表, 无权最短距离列表)
# 1. cut_vertices(n, graph)             割点列表
# 2. is_bipartite(n, graph)             是否为二分图
# 3. euler_trail(n, edges)              欧拉迹的顶点序列 / None
#    fleury(n, edges)                   弗勒里算法求欧拉迹 / None
# 4. biconnected_components(n, graph)   各块的顶点集合
# 5. hungarian(n, m, graph)            二分图最大匹配数（DFS 增广）
# 6. prepare_hk_input(n, graph)       从无向邻接表生成 HK 输入 / None
#    hopcroft_karp(n, m, graph)        二分图最大匹配数（HK）
# 7. blossom(n, graph)                 一般图最大匹配 (匹配数, match)
#    minimum_weight_perfect_matching(matrix)  最小权完美匹配 (权重, 匹配边) / None
# 8. prim_naive(n, matrix)             朴素 Prim（邻接矩阵）
#    prim(n, graph)                    堆优化 Prim（带权邻接表）
#                                      Prim 两者均返回 (最小生成树权重, parent) / None
#    kruskal(n, edges)                 (最小生成树权重, 树边列表) / None
# 8a. edmonds_johnson(n, edges)        中国邮递员问题 (最小权重, 闭合路线) / None
# 8b. nearest_neighbor_tsp(n, matrix, s=0)  TSP 最近邻点算法 (总权重, 回路)
#     christofides_serdyukov(n, matrix)     TSP Christofides-Serdyukov (总权重, 回路)
# 9. dijkstra(n, graph, s)             单源最短距离列表（非负权）
# 10. bellman_ford(n, edges, s)        单源最短距离列表 / None
# 11. johnson(n, edges)                全源最短距离矩阵 / None
# 12. strong_orientation(n, edges)    无向图的强连通定向（有向边列表）/ None
#     tarjan_scc(n, graph)            (各强连通分支, belong)
# 13. EK_maxflow(n, m, s, t, edges)    最大流值（Edmonds-Karp，顶点从 1 编号）
#     dinic_maxflow(n, m, s, t, edges) 最大流值（Dinic，顶点从 1 编号）
# 14. minimum_edge_cover(n, graph)    最小边覆盖集 / None
#     maximal_edge_independent_set(n, edges)  极大边独立集（最小边支配集 2-近似）
#     approx_independent_set(n, graph)        最大点独立集近似算法（最小度贪心）
#     approx_vertex_cover(n, edges)           最小点覆盖集 2-近似算法
#     approx_dominating_set(n, graph)         最小点支配集近似算法（最大度贪心）
# 15. dece(n, edges)                  二分图的 Δ 边染色（DCEC）/ None
#     md_matching(n, edges)           覆盖最大度顶点的匹配（边下标）/ None
#     euler_partition(n, edges)       欧拉划分（各极长迹/闭迹的边下标列表）
# 16. misra_gries(n, edges)            无向简单图的 Δ+1 边染色
# 17. greedy_vertex_coloring(n, graph) 正常点染色近似算法（按度降序贪心，至多 Δ+1 色）
# 18. is_planar(n, graph)              平面图判定（DMP 算法）
# 统一约定：顶点从 0 编号；普通邻接表 graph[u] 存 v，带权邻接表存 (v, w)。
# 二分图左右两侧各自从 0 编号；无权边为 (u, v)，带权边为 (u, v, w)。


# 基础遍历：深度优先搜索（DFS，教材算法 2.1）。O(n + m)
# 从指定顶点 s 出发，返回 visited；未访问顶点为 False。
def dfs(n, graph, s):
    visited = [False] * n

    def visit(u):
        visited[u] = True
        for v in graph[u]:
            if not visited[v]:
                visit(v)

    visit(s)
    return visited


# 基础遍历：广度优先搜索（BFS，教材算法 2.3）。O(n + m)
# 返回 (visited, d)；d[u] 为 s 到 u 的无权最短距离，不可达时为 inf。
def bfs(n, graph, s):
    visited = [False] * n
    d = [float('inf')] * n
    visited[s] = True
    d[s] = 0
    Q = deque([s])

    while Q:
        v = Q.popleft()
        for w in graph[v]:
            if not visited[w]:
                visited[w] = True
                d[w] = d[v] + 1
                Q.append(w)

    return visited, d


# 1. 割点（DFSCV）：无向图；支持非连通图。O(n + m)
def cut_vertices(n, graph):
    d = [0] * n
    low = [0] * n
    isCutVertex = [False] * n
    time = 0

    def dfs(u, parent):
        nonlocal time
        time += 1
        d[u] = low[u] = time
        children = 0
        for v in graph[u]:
            if d[v] == 0:
                children += 1
                dfs(v, u)
                low[u] = min(low[u], low[v])
                if parent != -1 and low[v] >= d[u]:
                    isCutVertex[u] = True
            elif v != parent:
                low[u] = min(low[u], d[v])
        if parent == -1 and children >= 2:
            isCutVertex[u] = True

    for u in range(n):
        if d[u] == 0:
            dfs(u, -1)
    return [u for u in range(n) if isCutVertex[u]]


# 二染色成功时返回每个顶点的侧别，失败时返回 None。
def _bipartition(n, graph, *, first_vertex=0):
    end = first_vertex + n
    samePart = [-1] * end  # -1：未访问；0、1：两侧

    for start in range(first_vertex, end):
        if samePart[start] != -1:
            continue
        samePart[start] = 0
        stack = [start]
        while stack:
            u = stack.pop()
            for v in graph[u]:
                if samePart[v] == -1:
                    samePart[v] = 1 - samePart[u]
                    stack.append(v)
                elif samePart[v] == samePart[u]:
                    return None
    return samePart


# 2. 二分图判定（DFSBpt）：无向图；支持非连通图。O(n + m)
def is_bipartite(n, graph):
    return _bipartition(n, graph) is not None


# 3. 欧拉迹（Hierholzer）：无向图，可含重边、自环。O(n + m)
# edges = [(u, v), ...]，每条边只传一次；无欧拉迹返回 None。
# 无边时返回 [0]（n=0 时返回 []）；原 edges 不变。
def euler_trail(n, edges):
    graph = [[] for _ in range(n)]
    for i, (u, v) in enumerate(edges):
        graph[u].append((v, i))
        graph[v].append((u, i))
    odd = [u for u in range(n) if len(graph[u]) % 2]
    if len(odd) not in (0, 2):
        return None
    if not edges:
        return [0] if n else []
    s = odd[0] if odd else next(u for u in range(n) if graph[u])
    used = [False] * len(edges)
    S = [s]
    ans = []
    while S:
        u = S[-1]
        while graph[u] and used[graph[u][-1][1]]:
            graph[u].pop()
        if not graph[u]:
            ans.append(S.pop())
        else:
            v, i = graph[u].pop()
            used[i] = True
            S.append(v)
    if len(ans) != len(edges) + 1:  # 有边的部分不连通
        return None
    return ans[::-1]


# 3. 欧拉迹（Fleury，教材算法 3.2）：无向图，可含重边、自环。
# 每次优先选择剩余图中的非割边；无非割边可选时才经过割边。
# 每一步至多运行一次 DFS 求割边，时间 O(m(n + m))，空间 O(n + m)。
# 与 euler_trail 相同，返回顶点序列；无欧拉迹返回 None，原 edges 不变。
def fleury(n, edges):
    graph = [dict() for _ in range(n)]  # 边编号 -> 另一端点
    degree = [0] * n
    for i, (u, v) in enumerate(edges):
        graph[u][i] = v
        graph[v][i] = u
        degree[u] += 1
        degree[v] += 1                 # 自环对度数贡献 2

    odd = [u for u in range(n) if degree[u] % 2]
    if len(odd) not in (0, 2):
        return None
    if not edges:
        return [0] if n else []
    u = odd[0] if odd else next(v for v in range(n) if graph[v])

    # 在当前剩余图中求从 start 可达的所有割边（用边编号区分重边）。
    def find_bridges(start):
        d = [0] * n
        low = [0] * n
        bridges = set()
        time = 0

        def visit(v, parent_edge):
            nonlocal time
            time += 1
            d[v] = low[v] = time
            for i, w in graph[v].items():
                if i == parent_edge:
                    continue
                if d[w] == 0:
                    visit(w, i)
                    low[v] = min(low[v], low[w])
                    if low[w] > d[v]:
                        bridges.add(i)
                else:
                    low[v] = min(low[v], d[w])

        visit(start, -1)
        return bridges

    ans = [u]
    while graph[u]:
        e = next(iter(graph[u]))
        if len(graph[u]) > 1:
            bridges = find_bridges(u)
            for i in graph[u]:
                if i not in bridges:
                    e = i
                    break

        v = graph[u].pop(e)            # 从剩余图删除选中的边
        if u != v:
            graph[v].pop(e)
        u = v
        ans.append(u)

    if len(ans) != len(edges) + 1:      # 有边的部分不连通
        return None
    return ans


# 4. 块分解（DFSBlk）：无向简单图；支持非连通图。O(n + m)
# 返回各块的顶点集合；桥的两个端点构成一个块，孤立点单独成块。
def biconnected_components(n, graph):
    d = [0] * n
    low = [0] * n
    S = []
    blocks = []
    time = 0

    def dfs(u, parent):
        nonlocal time
        time += 1
        d[u] = low[u] = time
        for v in graph[u]:
            if d[v] == 0:
                S.append((u, v))
                dfs(v, u)
                low[u] = min(low[u], low[v])
                if low[v] >= d[u]:
                    block = set()
                    while True:
                        x, y = S.pop()
                        block.update((x, y))##将x和y作为两个独立元素分别加入block,block是点集
                        if (x, y) == (u, v):
                            break
                    blocks.append(block)
            elif v != parent and d[v] < d[u]:
                S.append((u, v))
                low[u] = min(low[u], d[v])

    for u in range(n):
        if d[u] == 0:
            dfs(u, -1)
            if not graph[u]:
                blocks.append({u})
    return blocks


# 5. 匈牙利算法（DFS 增广）：二分图最大匹配。O(n * (m + e))
# n、m 为左右顶点数，e 为边数；两侧分别从 0 编号。
# graph[u] 仅存左侧顶点 u 对应的右侧邻点；返回最大匹配数。

def hungarian(n, m, graph):
    matchR = [-1] * m                 # matchR[v]：与右侧 v 匹配的左侧点

    def dfs(u):
        for v in graph[u]:
            if visited[v]:
                continue
            visited[v] = True
            # v 空闲，或者原来与 v 匹配的点能找到另一个匹配位置。
            if matchR[v] == -1 or dfs(matchR[v]):
                matchR[v] = u
                return True
        return False

    ans = 0
    for u in range(n):
        visited = [False] * m         # 每次寻找增广路前重新清空
        if dfs(u):
            ans += 1
    return ans  # 若需要匹配方案，可改为 return ans, matchR


# 6.1 只有原图邻接表时，先构造 HK 的输入。O(n + e)
# graph[u] 存 u 的邻点，每条无向边在两个端点的邻接表中各存一次。
# 默认原图顶点为 0..n-1；若编号为 1..n 且 graph[0] 留空，传 first_vertex=1。
# 返回 (L, R, L_graph)，染色冲突时返回 None。孤立点也会分到一侧。
def prepare_hk_input(n, graph, *, first_vertex=0):
    # 给所有连通分量二染色，按颜色分出左右两侧。
    color = _bipartition(n, graph, first_vertex=first_vertex)
    if color is None:
        return None

    vertices = range(first_vertex, first_vertex + n)
    L = [u for u in vertices if color[u] == 0]
    R = [v for v in vertices if color[v] == 1]

    # R_id[v] 把右侧的原图编号 v 转为 HK 下标 j。
    R_id = [-1] * len(color)
    for j, v in enumerate(R):
        R_id[v] = j

    # enumerate(L) 直接给出左侧的 HK 下标 i，只保留左到右的邻接关系。
    L_graph = [[] for _ in L]
    for i, u in enumerate(L):
        for v in graph[u]:
            L_graph[i].append(R_id[v])
    return L, R, L_graph


# 用法（原图编号为 1..n，保证为二分图时；0 起编号则省略 first_vertex）：
# L, R, L_graph = prepare_hk_input(n, graph, first_vertex=1)
# ans, matchL, matchR = hopcroft_karp(len(L), len(R), L_graph, return_matching=True)
# matching_edges = [(L[i], R[j]) for i, j in enumerate(matchL) if j != -1]

# 6.2 Hopcroft-Karp：二分图最大匹配。O((n + m + e) sqrt(n + m))
# n、m 为左右顶点数；两侧分别从 0 编号；graph[u] 仅存左侧到右侧的邻点。
# 默认返回匹配数；return_matching=True 时返回 (匹配数, matchL, matchR)。
# matchL 和 matchR 中的 -1 表示该顶点未匹配。
def hopcroft_karp(n, m, graph, *, return_matching=False):
    matchL = [-1] * n
    matchR = [-1] * m
    dist = [-1] * n
    INF = float('inf')

    def bfs():
        Q = deque()
        for u in range(n):
            if matchL[u] == -1:
                dist[u] = 0
                Q.append(u)
            else:
                dist[u] = -1
        shortest = INF
        while Q:
            u = Q.popleft()
            if dist[u] >= shortest:
                continue
            for v in graph[u]:
                w = matchR[v]
                if w == -1:
                    shortest = dist[u] + 1
                elif dist[w] == -1:
                    dist[w] = dist[u] + 1
                    Q.append(w)
        return shortest

    def dfs(u, shortest):
        for v in graph[u]:
            w = matchR[v]
            if w == -1:
                if dist[u] + 1 != shortest:
                    continue
            elif dist[w] != dist[u] + 1 or not dfs(w, shortest):
                continue
            matchL[u] = v
            matchR[v] = u
            return True
        dist[u] = -1
        return False

    ans = 0
    while True:
        shortest = bfs()
        if shortest == INF:
            break
        for u in range(n):
            if matchL[u] == -1 and dfs(u, shortest):
                ans += 1
    if return_matching:
        return ans, matchL, matchR
    return ans


# 7. Edmonds 花算法：无向简单图的最大匹配，支持非连通图。O(n^3)
# graph[u] 存 u 的邻点，单条无向边在两个端点的邻接表中各存一次。
# 返回 (匹配数, match)；match[u] 为 u 的匹配点，-1 表示未匹配。
def blossom(n, graph):
    match = [-1] * n

    def find_augmenting_path(root):
        parent = [-1] * n          # 搜索树中沿非匹配边进入该点的前驱
        base = list(range(n))      # 收缩后每个顶点所属花的基点
        outer = [False] * n        # 可沿非匹配边向外扩展的顶点
        outer[root] = True
        Q = deque([root])

        def common_base(u, v):
            # 交替沿匹配边和前驱边回溯，求两条树枝的最近公共基点。
            on_path = [False] * n
            while True:
                u = base[u]
                on_path[u] = True
                if match[u] == -1:
                    break
                u = parent[match[u]]
            while True:
                v = base[v]
                if on_path[v]:
                    return v
                v = parent[match[v]]

        def mark_path(u, v, flower_base, in_flower):
            # 标记从 u 回到基点的半边，并改写前驱以便沿原图展开增广路。
            while base[u] != flower_base:
                w = match[u]
                in_flower[base[u]] = True
                in_flower[base[w]] = True
                parent[u] = v
                v = w
                u = parent[w]

        while Q:
            u = Q.popleft()
            for v in graph[u]:
                if base[u] == base[v] or match[u] == v:
                    continue
                # 非匹配边连接两条偶层树枝，形成需要收缩的奇圈。
                if v == root or (match[v] != -1 and parent[match[v]] != -1):
                    flower_base = common_base(u, v)
                    in_flower = [False] * n
                    mark_path(u, v, flower_base, in_flower)
                    mark_path(v, u, flower_base, in_flower)
                    for w in range(n):
                        if in_flower[base[w]]:
                            base[w] = flower_base
                            if not outer[w]:
                                outer[w] = True
                                Q.append(w)
                elif parent[v] == -1:
                    parent[v] = u
                    if match[v] == -1:
                        return v, parent
                    w = match[v]
                    outer[w] = True
                    Q.append(w)
        return -1, parent

    ans = 0
    for root in range(n):
        if match[root] != -1:
            continue
        v, parent = find_augmenting_path(root)
        if v == -1:
            continue
        # 从未匹配的终点回到根，依次翻转增广路上的边。
        while v != -1:
            u = parent[v]
            next_v = match[u]
            match[u] = v
            match[v] = u
            v = next_v
        ans += 1
    return ans, match


# 7.2 最小权完美匹配（状态压缩动态规划）：无向赋权图。
# matrix[i][j] 是边权，不存在的边用 inf 表示；矩阵应对称。
# 返回 (匹配总权重, [(i, j), ...])，不存在完美匹配则返回 None。
# k 为顶点数：时间 O(k * 2^k)，额外空间 O(2^k)；适用于顶点较少的图。
def minimum_weight_perfect_matching(matrix):
    k = len(matrix)
    if k % 2:
        return None
    INF = float('inf')
    memo = {0: 0}
    choice = {}

    def dp(mask):
        if mask in memo:
            return memo[mask]
        bit = mask & -mask             # 固定尚未匹配的最小编号顶点 i
        i = bit.bit_length() - 1
        rest = mask ^ bit
        candidates = rest
        best = INF
        while candidates:
            jbit = candidates & -candidates
            j = jbit.bit_length() - 1
            if matrix[i][j] != INF:
                cost = matrix[i][j] + dp(rest ^ jbit)
                if cost < best:
                    best = cost
                    choice[mask] = j
            candidates ^= jbit
        memo[mask] = best
        return best

    mask = (1 << k) - 1
    total = dp(mask)
    if total == INF:
        return None
    pairs = []
    while mask:
        bit = mask & -mask
        i = bit.bit_length() - 1
        j = choice[mask]
        pairs.append((i, j))
        mask ^= bit | (1 << j)
    return total, pairs


# 8. Prim：求无向带权图的最小生成树，顶点编号为 0 到 n-1。
# 两版都用 mw[v] 记录当前树到未入树顶点 v 的最小边权。
# 朴素版每轮扫描 mw 选最小者，再扫描矩阵的一行更新 mw。
#   时间 O(n^2)，额外空间 O(n)。题目直接给矩阵或图较稠密时优先考虑。
# 堆优化版用最小堆选 mw 最小的顶点，再遍历该点的邻接表更新 mw。
#   设 m 为边数，时间 O(n + m log(m + 1))，额外空间 O(n + m)。
#   图较稀疏、题目给边表或邻接表时优先考虑。
# 两版均返回 (总权重, parent)；不连通返回 None，空图返回 (0, [])。
# parent[0] = -1，树边可用 [(parent[v], v) for v in range(1, n)] 提取。
#
# 同一个三点图的两种调用：
# INF = float('inf')
# matrix = [[0, 2, INF], [2, 0, 1], [INF, 1, 0]]
# graph = [[(1, 2)], [(0, 2), (2, 1)], [(1, 1)]]
# result = prim_naive(3, matrix)       # (3, [-1, 0, 1])
# result = prim(3, graph)              # (3, [-1, 0, 1])
# if result is not None:
#     total, parent = result
#     print(total)


# 8.1 朴素 Prim（邻接矩阵）
# matrix[u][v] 为边权；无向图的矩阵应对称，重边保留最小权值。
# 无边用 float('inf')，对角线可填 0。零权和负权都可以是实际边权。
# 若题目用 0 表示无边，按题意先转换非对角线上的无边标记。
def prim_naive(n, matrix):
    if n == 0:
        return 0, []
    INF = float('inf')
    mw = [INF] * n
    parent = [-1] * n
    visited = [False] * n
    mw[0] = 0
    ans = 0
    for _ in range(n):
        u = -1
        best = INF
        for v in range(n):
            if not visited[v] and mw[v] < best:
                u = v
                best = mw[v]
        if u == -1:
            return None
        visited[u] = True
        ans += best
        for v, weight in enumerate(matrix[u]):
            if not visited[v] and weight < mw[v]:
                mw[v] = weight
                parent[v] = u
    return ans, parent


# 8.2 堆优化 Prim（带权邻接表）
# graph[u] 存放 (v, w)。无向边 (u, v, w) 要在两个端点各加入一次：
# graph[u].append((v, w))
# graph[v].append((u, w))
def prim(n, graph):
    if n == 0:
        return 0, []
    mw = [float('inf')] * n
    parent = [-1] * n
    visited = [False] * n
    mw[0] = 0
    Q = [(0, 0)]
    ans = count = 0
    while Q:
        w, u = heappop(Q)
        if visited[u]:
            continue
        visited[u] = True
        ans += w
        count += 1
        for v, weight in graph[u]:
            if not visited[v] and weight < mw[v]:
                mw[v] = weight
                parent[v] = u
                heappush(Q, (weight, v))
    if count != n:
        return None
    return ans, parent


# 8.3 Kruskal（克鲁斯卡尔，教材算法 6.3）：无向赋权图。
# edges = [(u, v, w), ...]，每条无向边只传一次，支持负权、重边、自环。
# 返回 (最小生成树总权重, 树边列表)；非连通图返回 None，原 edges 不变。
# 时间 O(n + m log m)，额外空间 O(n + m)；并查集采用路径压缩、按大小合并。
def kruskal(n, edges):
    parent = list(range(n))            # 建树：每个顶点初始单独成树
    size = [1] * n

    def find(u):                       # 查树：路径压缩
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def union(u, v):                   # 并树：合并两个不同的集合
        ru, rv = find(u), find(v)
        if ru == rv:
            return False
        if size[ru] < size[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        size[ru] += size[rv]
        return True

    def edge_weight(edge):
        return edge[2]

    total = 0
    tree_edges = []
    if n <= 1:
        return total, tree_edges

    for u, v, w in sorted(edges, key=edge_weight):
        if union(u, v):                # 两端点在不同树中，选入此边
            tree_edges.append((u, v, w))
            total += w
            if len(tree_edges) == n - 1:
                return total, tree_edges
    return None


# 8a. Edmonds-Johnson（埃德蒙兹-约翰逊，教材算法 6.4）：中国邮递员问题。
# edges = [(u, v, w), ...]，要求连通无向图、边权非负有限；允许重边和自环。
# 返回 (最短闭合路线总权重, 顶点序列)，非连通图返回 None。
# return_edge_ids=True 时额外返回每一步所走的原始边下标，可区分不同权值的重边。
# k 为奇度顶点数；最小权完美匹配使用精确的状压 DP（并非多项式加权花算法），
# 因此总时间 O(n + m + k*(n+m)*log(n+m+1) + k*2^k)，适合 k 较小的情况。
def edmonds_johnson(n, edges, *, return_edge_ids=False):
    m = len(edges)
    if n == 0:
        return (0, [], []) if return_edge_ids else (0, [])
    graph = [[] for _ in range(n)]
    INF = float('inf')
    for i, (u, v, w) in enumerate(edges):
        if not 0 <= w < INF:
            raise ValueError('Edmonds-Johnson requires finite nonnegative weights')
        graph[u].append((v, w, i))
        graph[v].append((u, w, i))

    # 教材要求连通图：从顶点 0 出发检查全部顶点。
    seen = [False] * n
    seen[0] = True
    S = [0]
    while S:
        u = S.pop()
        for v, _, _ in graph[u]:
            if not seen[v]:
                seen[v] = True
                S.append(v)
    if not all(seen):
        return None

    # 1. 构造奇度顶点集合。
    odd = [u for u in range(n) if len(graph[u]) % 2]
    k = len(odd)

    # 2. 用 Dijkstra 构造奇度顶点的距离完全图，并记录最短路的边下标。
    def shortest_paths(s):
        dist = [INF] * n
        prev_edge = [-1] * n
        dist[s] = 0
        Q = [(0, s)]
        while Q:
            du, u = heappop(Q)
            if du != dist[u]:
                continue
            for v, w, i in graph[u]:
                nd = du + w
                if nd < dist[v]:
                    dist[v] = nd
                    prev_edge[v] = i
                    heappush(Q, (nd, v))
        return dist, prev_edge

    matrix = [[0] * k for _ in range(k)]
    predecessors = []
    for i, s in enumerate(odd):
        dist, prev_edge = shortest_paths(s)
        predecessors.append(prev_edge)
        for j, v in enumerate(odd):
            matrix[i][j] = dist[v]

    # 3. 求奇度顶点完全图的最小权完美匹配。
    result = minimum_weight_perfect_matching(matrix)
    if result is None:
        return None
    _, matching = result

    # 4. 将每对匹配顶点之间的最短路径作为重边加入原图。
    augmented = list(range(m))
    for i, j in matching:
        s, v = odd[i], odd[j]
        while v != s:
            edge_id = predecessors[i][v]
            augmented.append(edge_id)
            a, b, _ = edges[edge_id]
            v = a if v == b else b

    # 5. 增广图已为欧拉图，使用已有 Hierholzer 算法求欧拉回路。
    route = euler_trail(n, [(edges[i][0], edges[i][1]) for i in augmented])
    if route is None:
        return None
    total = sum(edges[i][2] for i in augmented)
    if not return_edge_ids:
        return total, route

    # 将增广图的顶点序列还原为原图边下标序列，区分平行边。
    edge_map = {}
    for i in augmented:
        u, v, _ = edges[i]
        key = (min(u, v), max(u, v))
        edge_map.setdefault(key, []).append(i)
    route_edges = []
    for u, v in zip(route, route[1:]):
        key = (min(u, v), max(u, v))
        route_edges.append(edge_map[key].pop())
    return total, route, route_edges


# 8b. 最近邻点算法（Nearest Neighbor，教材算法 6.5）：旅行商问题 TSP。
# matrix[u][v] 为完整、对称、非负有限的边权矩阵；s 为起点。
# 每次选择距当前顶点最近的未访问顶点，最后返回起点。
# 返回 (回路总权重, 顶点序列)；并不保证最优。时间 O(n^2)，额外空间 O(n)。
def nearest_neighbor_tsp(n, matrix, s=0):
    if n == 0:
        return 0, []
    if not 0 <= s < n:
        raise ValueError('invalid starting vertex')
    if n == 1:
        return 0, [s, s]               # 单顶点回路的权重约定为 0
    visited = [False] * n
    visited[s] = True
    u = s
    route = [s]
    total = 0
    for _ in range(n - 1):
        best = float('inf')
        next_vertex = -1
        for v in range(n):
            if not visited[v] and matrix[u][v] < best:
                best = matrix[u][v]
                next_vertex = v
        if next_vertex == -1:
            return None                 # 输入不满足完全图条件
        u = next_vertex
        visited[u] = True
        route.append(u)
        total += best
    if matrix[u][s] == float('inf'):
        return None
    route.append(s)
    total += matrix[u][s]
    return total, route


# 8b. Christofides-Serdyukov（克里斯托菲德斯-谢尔久科夫，教材算法 6.6）。
# 求完全非负赋权无向图的 TSP 近似解；边权满足三角不等式时有 3/2 近似保证。
# matrix[u][v] 为对称的边权矩阵；返回 (回路总权重, 顶点序列)。
# k 为最小生成树中的奇度顶点数；本库使用状压 DP 求最小权完美匹配，
# 故时间 O(n^2 + k*2^k)，额外空间 O(n + k^2 + 2^k)；并非多项式加权花算法版本。
def christofides_serdyukov(n, matrix):
    if n == 0:
        return 0, []
    if n == 1:
        return 0, [0, 0]

    # 1. 求原完全图的最小生成树 T（复用朴素 Prim）。
    result = prim_naive(n, matrix)
    if result is None:
        return None
    _, parent = result
    tree_edges = [(parent[v], v) for v in range(n) if parent[v] != -1]

    # 2. 求最小生成树中所有奇度顶点的集合。
    degree = [0] * n
    for u, v in tree_edges:
        degree[u] += 1
        degree[v] += 1
    odd = [u for u in range(n) if degree[u] % 2]

    # 3. 在原图中奇度顶点诱导的完全子图上求最小权完美匹配 M。
    weights = [[matrix[u][v] for v in odd] for u in odd]
    result = minimum_weight_perfect_matching(weights)
    if result is None:
        return None
    _, matching = result
    matching_edges = [(odd[i], odd[j]) for i, j in matching]

    # 4. 合并 T 和 M（允许重边），求增广欧拉图的欧拉回路 C。
    circuit = euler_trail(n, tree_edges + matching_edges)
    if circuit is None:
        return None

    # 5. 仅保留每个顶点第一次出现的位置，利用三角不等式进行捷径操作。
    visited = [False] * n
    route = []
    for u in circuit:
        if not visited[u]:
            visited[u] = True
            route.append(u)
    route.append(route[0])             # 6. 回到起点，得到哈密尔顿回路
    total = sum(matrix[u][v] for u, v in zip(route, route[1:]))
    return None if total == float('inf') else (total, route)


# 9. Dijkstra（最小堆）：非负权图，求源点 s 到所有点的最短距离。
# graph[u] = [(v, w), ...]；不可达为 float('inf')。
# 时间 O(n + (n + e) log(n + e + 1))；允许重边，e 为边数。
def dijkstra(n, graph, s):
    dist = [float('inf')] * n
    dist[s] = 0
    Q = [(0, s)]
    while Q:
        du, u = heappop(Q)
        if du != dist[u]:             # 跳过已经过期的堆中记录
            continue
        for v, w in graph[u]:
            nd = du + w
            if nd < dist[v]:
                dist[v] = nd
                heappush(Q, (nd, v))
    return dist


# 10. Bellman-Ford：有向带权图，允许负权边。每轮备份距离，最坏 O(n * (n + e))。
# edges = [(u, v, w), ...]；求源点 s 到所有点的最短距离。
# 不可达为 float('inf')；存在从 s 可达的负环时返回 None。
# 不可达部分的负环不影响本次单源结果；无向图需把每条边存成两个方向。
def bellman_ford(n, edges, s):
    INF = float('inf')
    dist = [INF] * n
    dist[s] = 0
    for _ in range(n - 1):
        previous = dist[:]           # 备份：本轮只从上一轮的距离进行松弛
        changed = False
        for u, v, w in edges:
            if previous[u] != INF and previous[u] + w < dist[v]:
                dist[v] = previous[u] + w
                changed = True
        if not changed:
            break

    for u, v, w in edges:             # 再能松弛，说明存在从 s 可达的负环
        if dist[u] != INF and dist[u] + w < dist[v]:
            return None
    return dist


# 11. Johnson：有向带权图，允许负权边；有负环返回 None。
# edges = [(u, v, w), ...]；返回 dist[s][v]，不可达为 float('inf')。
# 时间 O(n*m + n*(n+m)*log(n+m))，返回矩阵占 O(n^2) 空间。
def johnson(n, edges):
    h = [0] * n  # 等价于增加一个到所有顶点的边权均为 0 的超级源点
    for i in range(n):
        changed = False
        for u, v, w in edges:
            if h[v] > h[u] + w:
                h[v] = h[u] + w
                changed = True
        if not changed:
            break
        if i == n - 1:
            return None

    graph = [[] for _ in range(n)]
    for u, v, w in edges:
        graph[u].append((v, w + h[u] - h[v]))
    INF = float('inf')
    answers = []
    for s in range(n):
        dist = [INF] * n
        dist[s] = 0
        Q = [(0, s)]
        while Q:
            du, u = heappop(Q)
            if du != dist[u]:
                continue
            for v, w in graph[u]:
                nd = du + w
                if nd < dist[v]:
                    dist[v] = nd
                    heappush(Q, (nd, v))
        for v in range(n):
            if dist[v] != INF:
                dist[v] += h[v] - h[s]
        answers.append(dist)
    return answers


# 12. 强连通定向（教材算法 7.1）：无向图，可含重边、自环。O(n + m)
# edges = [(u, v), ...]，每条无向边只传一次；返回相同顺序的有向边列表。
# 根据 Robbins 定理，连通无割边的无向图才存在强连通定向；否则返回 None。
# DFS 树边定向为父 -> 子，后向边定向为后代 -> 祖先，并用 low 检测割边。
def strong_orientation(n, edges):
    if n == 0:
        return []
    graph = [[] for _ in range(n)]
    for i, (u, v) in enumerate(edges):
        graph[u].append((v, i))
        graph[v].append((u, i))

    d = [0] * n
    low = [0] * n
    arcs = [None] * len(edges)          # 每条边仅定向一次（用边下标区分重边）
    time = 0
    has_bridge = False

    def dfs(u):
        nonlocal time, has_bridge
        time += 1
        d[u] = low[u] = time
        for v, i in graph[u]:
            if arcs[i] is not None:
                continue
            arcs[i] = (u, v)
            if d[v] == 0:               # 树边：父顶点 u -> 子顶点 v
                dfs(v)
                low[u] = min(low[u], low[v])
                if low[v] > d[u]:       # 存在割边，不可能强连通定向
                    has_bridge = True
            else:                       # 后向边：后代 u -> 祖先 v（含自环）
                low[u] = min(low[u], d[v])

    dfs(0)
    if has_bridge or time != n:
        return None
    return arcs


# 12. Tarjan 强连通分支：有向图。O(n + m)
# 返回 (components, belong)；belong[u] 是 u 所在分支在 components 中的下标。
def tarjan_scc(n, graph):
    d = [0] * n
    low = [0] * n
    inStack = [False] * n
    S = []
    components = []
    belong = [-1] * n
    time = 0

    def dfs(u):
        nonlocal time
        time += 1
        d[u] = low[u] = time
        S.append(u)
        inStack[u] = True
        for v in graph[u]:
            if d[v] == 0:
                dfs(v)
                low[u] = min(low[u], low[v])
            elif inStack[v]:
                low[u] = min(low[u], d[v])
        if low[u] == d[u]:
            component = []
            while True:
                v = S.pop()
                inStack[v] = False
                belong[v] = len(components)
                component.append(v)
                if v == u:
                    break
            components.append(component)

    for u in range(n):
        if d[u] == 0:
            dfs(u)
    return components, belong


# 13.1 Edmonds-Karp（以 BFS 找增广路的 Ford–Fulkerson 算法）
# 返回最大流的值
# 顶点编号为1~n
# 多源多汇时可设 s = n + 1、t = n + 2。
# 在边表中加 (s, 源点, cap_bound) 和 (汇点, t, cap_bound)。
# cap_bound 可取原图所有边容量之和。用新边表调用 EK_maxflow(n + 2, len(edges), s, t, edges)。
def EK_maxflow(n,m,s,t,edges):
    if s == t:
        return 0
    graph=[[] for _ in range(n+1)]
    cap=[[0]*(n+1) for _ in range(n+1)]
    #开始进行剩余网络
    for u,v,c in edges:
        graph[u].append(v)
        graph[v].append(u)
        cap[u][v]+=c

    ans=0
    while True:
        parent=[-1]*(n+1)
        parent[s]=s
        Q=deque([s])

        while Q and parent[t]==-1:
            u=Q.popleft()
            for v in graph[u]:
                if parent[v]==-1 and cap[u][v]>0:
                    parent[v]=u
                    Q.append(v)

        if parent[t]==-1:
            break

        f=float('inf')
        v=t
        while v!=s:
            u=parent[v]
            f=min(f,cap[u][v])
            v=u
        v=t
        while v!=s:
            u=parent[v]
            cap[u][v]-=f
            cap[v][u]+=f
            v=u

        ans+=f

    return ans


# 13.2 Dinic：BFS 建分层图，再用 DFS 反复推流，直到分层图中没有增广路。
# 当前弧 cur[u] 记录本轮从 u 检查到了哪条边，跳过已经排除的边。
# 最坏时间 O(n^2 * m)，空间 O(n + m)。顶点编号 1~n。
# edges 中的 (u, v, c) 表示容量为 c 的有向边，c >= 0。返回最大流值。
# 参数与 EK_maxflow 相同；m 可填 len(edges)，建图时直接遍历 edges。
# 示例：dinic_maxflow(4, 4, 1, 4, [(1, 2, 1), (2, 4, 1), (1, 3, 1), (3, 4, 1)]) == 2
def dinic_maxflow(n, m, s, t, edges):
    if s == t:
        return 0
    graph = [[] for _ in range(n + 1)]
    arcs = []  # arcs[i] = [终点, 剩余容量]；graph[u] 存从 u 出发的弧下标。
    for u, v, capacity in edges:
        i = len(arcs)
        graph[u].append(i)
        graph[v].append(i + 1)
        arcs.append([v, capacity])
        arcs.append([u, 0])  # 正反弧连续存放，i ^ 1 取配对弧的下标。

    def bfs():
        level = [-1] * (n + 1)
        level[s] = 0
        Q = deque([s])
        while Q:
            u = Q.popleft()
            for i in graph[u]:
                v, capacity = arcs[i]
                if capacity > 0 and level[v] == -1:
                    level[v] = level[u] + 1
                    Q.append(v)
        return level

    def dfs(u, limit):
        if u == t:
            return limit
        while cur[u] < len(graph[u]):
            i = graph[u][cur[u]]
            v, capacity = arcs[i]
            if capacity > 0 and level[v] == level[u] + 1:
                pushed = dfs(v, min(limit, capacity))
                if pushed > 0:
                    arcs[i][1] -= pushed
                    arcs[i ^ 1][1] += pushed
                    return pushed  # 这条边可能还能推流，下次从这里继续检查。
            cur[u] += 1
        return 0

    ans = 0
    INF = float('inf')
    while True:
        level = bfs()
        if level[t] == -1:
            return ans
        cur = [0] * (n + 1)
        while True:
            pushed = dfs(s, INF)
            if pushed == 0:
                break
            ans += pushed


# 14. 最小边覆盖集（课本算法 8.1）：无向简单图，graph[u] 存 u 的邻点。
# 二分图用 HK，一般图用花算法求最大匹配；有孤立点时返回 None。
# 返回 {(u, v), ...}，每条边按 u < v 保存；空图返回空集。
def minimum_edge_cover(n, graph):
    for u in range(n):
        if not graph[u]:
            return None

    # 第 1～2 步先求最大匹配，再把匹配边按原图编号加入 edges。
    hk_input = prepare_hk_input(n, graph)
    edges = []
    if hk_input is None:
        _, match = blossom(n, graph)
        for u, v in enumerate(match):
            if u < v:
                edges.append((u, v))
    else:
        left, right, bg = hk_input
        _, matchL, _ = hopcroft_karp(
            len(left), len(right), bg, return_matching=True
        )
        for i, j in enumerate(matchL):
            if j != -1:
                u = left[i]
                v = right[j]
                edges.append((u, v))

    covered = [False] * n
    for u, v in edges:
        covered[u] = True
        covered[v] = True

    # 第 3～6 步为尚未覆盖的顶点补一条关联边。
    for u in range(n):
        if not covered[u]:
            v = next(iter(graph[u]))
            edges.append((u, v))
            covered[u] = True
            covered[v] = True

    return {(min(u, v), max(u, v)) for u, v in edges}


# 14. 极大边独立集 / 最小边支配集 2-近似算法（教材算法 8.2）：无向图。O(n + m)
# edges = [(u, v), ...]，每条无向边只传一次；按给定边顺序贪心选取。
# 返回极大边独立集的边列表 [(u, v), ...]（同时为最小边支配集的 2-近似解）；原 edges 不变。
def maximal_edge_independent_set(n, edges):
    saturated = [False] * n
    matching = []
    for u, v in edges:
        if not saturated[u] and not saturated[v]:
            matching.append((u, v))
            saturated[u] = True
            saturated[v] = True
    return matching


# 14. 最大点独立集近似算法（最小度贪心，教材算法 8.3）：无向简单图。
# graph[u] 存 u 的邻点；每轮选剩余图中度最小的顶点加入点独立集，并删去该点及其邻点。
# 使用最小堆惰性维护当前度数，时间 O((n + m) log(n + m + 1))，额外空间 O(n + m)。
# 返回点独立集顶点列表；原 graph 不变。
def approx_independent_set(n, graph):
    deg = [len(graph[u]) for u in range(n)]
    removed = [False] * n
    Q = [(deg[u], u) for u in range(n)]
    heapify(Q)

    independent_set = []
    while Q:
        du, v = heappop(Q)
        if removed[v] or du != deg[v]:
            continue
        independent_set.append(v)
        removed[v] = True
        to_remove = []
        for w in graph[v]:
            if not removed[w]:
                removed[w] = True
                to_remove.append(w)
        for w in to_remove:
            for y in graph[w]:
                if not removed[y]:
                    deg[y] -= 1
                    heappush(Q, (deg[y], y))
    return independent_set


# 14. 最小点覆盖集 2-近似算法（教材算法 8.4）：无向图。O(n + m)
# edges = [(u, v), ...]，每条无向边只传一次；复用算法 8.2 求极大边独立集并取其全部端点。
# 返回点覆盖集顶点列表；原 edges 不变。
def approx_vertex_cover(n, edges):
    matching = maximal_edge_independent_set(n, edges)
    cover = []
    for u, v in matching:
        cover.append(u)
        if v != u:
            cover.append(v)
    return cover


# 14. 最小点支配集近似算法（最大度贪心，教材算法 8.5）：无向简单图。
# graph[u] 存 u 的邻点；每轮选剩余图中度最大的顶点加入点支配集，并删去该点及其邻点。
# 使用最大堆（以 -deg 入堆）惰性维护当前度数，时间 O((n + m) log(n + m + 1))，额外空间 O(n + m)。
# 返回点支配集顶点列表；原 graph 不变。
def approx_dominating_set(n, graph):
    deg = [len(graph[u]) for u in range(n)]
    removed = [False] * n
    Q = [(-deg[u], u) for u in range(n)]
    heapify(Q)

    dominating_set = []
    while Q:
        neg_d, v = heappop(Q)
        if removed[v] or -neg_d != deg[v]:
            continue
        dominating_set.append(v)
        removed[v] = True
        to_remove = []
        for w in graph[v]:
            if not removed[w]:
                removed[w] = True
                to_remove.append(w)
        for w in to_remove:
            for y in graph[w]:
                if not removed[y]:
                    deg[y] -= 1
                    heappush(Q, (-deg[y], y))
    return dominating_set


# 15. 二分图边染色（DCEC、MDMatching 与 EulerPartition，教材算法 9.1～9.3）
# edges[e] = (u, v)，每条无向边只传一次，顶点从 0 编号。
# dece 返回与输入边顺序一致的颜色列表，颜色从 1 编号。
# md_matching 返回匹配边在 edges 中的下标，覆盖所有最大度顶点（Δ > 0）。
# 两个函数在无边时返回 []，在图含奇圈时返回 None。
# euler_partition 适用于任意无向图，返回边不相交的极长迹或闭迹（边下标列表）。
def _coloring_bipartition(n, edges):
    graph = [[] for _ in range(n)]
    for u, v in edges:
        graph[u].append(v)
        graph[v].append(u)

    max_degree = 0
    for neighbors in graph:
        max_degree = max(max_degree, len(neighbors))
    return _bipartition(n, graph), max_degree


def _coloring_incidence(edges, edge_ids):
    # 递归子图只存有边的顶点，按原图边号记录邻接关系。
    incident = {}
    for edge_id in edge_ids:
        u, v = edges[edge_id]
        if u not in incident:
            incident[u] = []
        if v not in incident:
            incident[v] = []
        incident[u].append((v, edge_id))
        incident[v].append((u, edge_id))
    return incident


def _match_max_degree(edges, incident, side, degree_limit):
    def match_one_side(vertices):
        # 仅把这一侧的最大度顶点作为 HK 的左部。
        other_id = {}
        other_vertices = []
        graph = [[] for _ in vertices]
        for i, u in enumerate(vertices):
            for v, _ in incident[u]:
                if v not in other_id:
                    other_id[v] = len(other_vertices)
                    other_vertices.append(v)
                graph[i].append(other_id[v])

        _, matchL, _ = hopcroft_karp(
            len(vertices), len(other_vertices), graph, return_matching=True
        )
        matching = {}
        for i, j in enumerate(matchL):
            if j == -1:
                continue
            u = vertices[i]
            v = other_vertices[j]
            for neighbor, edge_id in incident[u]:
                if neighbor == v:
                    matching[u] = edge_id
                    matching[v] = edge_id
                    break
        return matching

    left = []
    right = []
    for u, neighbors in incident.items():
        if len(neighbors) == degree_limit:
            if side[u] == 0:
                left.append(u)
            else:
                right.append(u)

    matching = match_one_side(left)
    right_matching = match_one_side(right)

    # 从左侧匹配尚未覆盖的右侧最大度顶点出发，沿两匹配的交替路径换边。
    # 每次让左端点换配偶，直到遇到未匹配的左端点或非最大度的右端点。
    for start in right:
        if start in matching:
            continue
        v = start
        while v in right_matching:
            edge_id = right_matching[v]
            u, other = edges[edge_id]
            if u == v:
                u = other

            old_edge = matching.get(u, -1)
            matching[u] = edge_id
            matching[v] = edge_id
            if old_edge == -1:
                break

            a, b = edges[old_edge]
            v = a
            if a == u:
                v = b
            del matching[v]

    result = []
    for u, edge_id in matching.items():
        if side[u] == 0:
            result.append(edge_id)
    return result


def md_matching(n, edges):
    if not edges:
        return []
    side, max_degree = _coloring_bipartition(n, edges)
    if side is None:
        return None
    incident = _coloring_incidence(edges, range(len(edges)))
    return _match_max_degree(edges, incident, side, max_degree)


def _split_euler_edges(incident):
    # 从奇度顶点出发的迹会在另一个奇度顶点结束。
    # 先走完这些开迹，剩下的边可拆成偶长闭迹。
    starts = []
    for u, neighbors in incident.items():
        if len(neighbors) % 2 == 1:
            starts.append(u)
    starts.extend(incident)

    used = set()
    groups = [[], []]
    for start in starts:
        u = start
        group = 0
        while incident[u]:
            v, edge_id = incident[u].pop()
            if edge_id in used:
                continue
            used.add(edge_id)
            groups[group].append(edge_id)
            group = 1 - group
            u = v
    return groups


def dece(n, edges):
    if not edges:
        return []
    side, max_degree = _coloring_bipartition(n, edges)
    if side is None:
        return None
    colors = [0] * len(edges)

    def color_edges(edge_ids, degree_limit, first_color):
        if not edge_ids:
            return
        if degree_limit == 1:
            for edge_id in edge_ids:
                colors[edge_id] = first_color
            return

        incident = _coloring_incidence(edges, edge_ids)
        if degree_limit % 2 == 1:
            # 用一个颜色染掉覆盖最大度顶点的匹配，剩余度数上界变为偶数。
            matching = _match_max_degree(edges, incident, side, degree_limit)
            for edge_id in matching:
                colors[edge_id] = first_color + degree_limit - 1
                u, v = edges[edge_id]
                incident[u].remove((v, edge_id))
                incident[v].remove((u, edge_id))
            degree_limit -= 1

        groups = _split_euler_edges(incident)
        del incident, edge_ids
        half = degree_limit // 2
        # 两个子图各用一半颜色，颜色区间互不重叠。
        color_edges(groups.pop(), half, first_color + half)
        color_edges(groups.pop(), half, first_color)

    color_edges(range(len(edges)), max_degree, 1)
    return colors


# 15. 欧拉划分（EulerPartition，教材算法 9.3）：无向图，可含重边、自环。O(n + m)
# edges[e] = (u, v)，每条无向边只传一次；优先从奇度顶点出发构造极长开迹，
# 剩余全偶度部分构造闭迹。返回各迹的边下标列表，无边时返回 []；原 edges 不变。
def euler_partition(n, edges):
    if not edges:
        return []
    graph = [[] for _ in range(n)]
    for i, (u, v) in enumerate(edges):
        graph[u].append((v, i))
        graph[v].append((u, i))

    used = [False] * len(edges)
    starts = [u for u in range(n) if len(graph[u]) % 2 == 1]
    starts.extend(range(n))

    trails = []
    for start in starts:
        u = start
        trail = []
        while graph[u]:
            v, i = graph[u].pop()
            if used[i]:
                continue
            used[i] = True
            trail.append(i)
            u = v
        if trail:
            trails.append(trail)
    return trails


# 16. Misra–Gries 边染色：无向简单图，至多使用 Δ+1 种颜色。
# edges[e] = (u, v)；返回与输入边顺序一致的颜色列表，颜色从 1 编号。
# 时间 O(m*n + n*Δ)，空间 O(m + n*(Δ+1))；无边时返回 []。
def misra_gries(n, edges):
    if not edges:
        return []

    degree = [0] * n
    for u, v in edges:
        degree[u] += 1
        degree[v] += 1
    limit = max(degree) + 1
    colors = [0] * len(edges)
    edge_of_color = [[-1] * (limit + 1) for _ in range(n)]
    free_colors = [list(range(1, limit + 1)) for _ in range(n)]
    free_index = [[-1] + list(range(limit)) for _ in range(n)]

    def other_end(u, edge_id):
        a, b = edges[edge_id]
        if u == a:
            return b
        return a

    def paint(edge_id, color):
        colors[edge_id] = color
        for u in edges[edge_id]:
            edge_of_color[u][color] = edge_id
            # 用最后一个空闲颜色填补空位，使删除为 O(1)。
            index = free_index[u][color]
            last = free_colors[u].pop()
            if last != color:
                free_colors[u][index] = last
                free_index[u][last] = index
            free_index[u][color] = -1

    def unpaint(edge_id):
        color = colors[edge_id]
        for u in edges[edge_id]:
            edge_of_color[u][color] = -1
            free_index[u][color] = len(free_colors[u])
            free_colors[u].append(color)
        colors[edge_id] = 0

    for first_edge, (center, last_vertex) in enumerate(edges):
        # 1. 用扇尾的一个空闲色 d 延长扇，直到中心没有 d 边或 d 边已在扇中。
        fan = [first_edge]
        in_fan = {first_edge}
        while True:
            d = free_colors[last_vertex][-1]
            edge_id = edge_of_color[center][d]
            if edge_id == -1 or edge_id in in_fan:
                break
            fan.append(edge_id)
            in_fan.add(edge_id)
            last_vertex = other_end(center, edge_id)

        # 2. 交换从中心出发的 c/d 交替链上的颜色，让 d 在中心空闲。
        c = free_colors[center][-1]
        path = []
        u = center
        old_color, new_color = d, c
        while edge_of_color[u][old_color] != -1:
            edge_id = edge_of_color[u][old_color]
            path.append((edge_id, new_color))
            u = other_end(u, edge_id)
            old_color, new_color = new_color, old_color
        for edge_id, _ in path:
            unpaint(edge_id)
        for edge_id, color in path:
            paint(edge_id, color)

        # 3. 找到第一个 d 空闲的扇顶点，旋转这段前缀，再用 d 颜色收尾。
        for end, edge_id in enumerate(fan):
            v = other_end(center, edge_id)
            if edge_of_color[v][d] == -1:
                break
        for i in range(end):
            edge_id = fan[i + 1]
            color = colors[edge_id]
            unpaint(edge_id)
            paint(fan[i], color)
        paint(fan[end], d)

    return colors


# 17. 正常点染色近似算法（按度降序贪心 / Welsh-Powell，教材算法 9.5）：无向简单图。
# graph[u] 存 u 的邻点；将顶点按度从大到小排序，依次分配邻点未使用的最小颜色（从 1 编号）。
# 至多使用 Δ+1 种颜色，返回颜色列表 colors（空图返回 []）；时间 O(n log n + m)，额外空间 O(n)。
def greedy_vertex_coloring(n, graph):
    def degree(u):
        return len(graph[u])

    colors = [0] * n
    for v in sorted(range(n), key=degree, reverse=True):
        used = {colors[u] for u in graph[v] if colors[u] != 0}
        c = 1
        while c in used:
            c += 1
        colors[v] = c
    return colors


# 18. 平面图判定（DMP 算法，教材算法 10.1）：无向图，支持非连通图、含割点/重边/自环。
# graph[u] 存 u 的邻点；先去自环与重边并用块分解拆分为 2 连通块，对每个块运行 DMP：
# 从任意简单圈开始逐步将片段中的路嵌入唯一可行面（或任意可行面），直至全部嵌入或无可行面。
# 返回 True（可平面图）或 False（不可平面图）；原 graph 不变。
def _dmp_biconnected(k, adj):
    m = sum(len(neighbors) for neighbors in adj) // 2
    if k <= 4:
        return True
    if m > 3 * k - 6:
        return False

    # 1. BFS 寻找任意一个简单圈作为初始嵌入子图 H。
    parent = [-1] * k
    depth = [-1] * k
    depth[0] = 0
    Q = deque([0])
    cycle = None
    while Q and cycle is None:
        u = Q.popleft()
        for v in adj[u]:
            if depth[v] == -1:
                parent[v] = u
                depth[v] = depth[u] + 1
                Q.append(v)
            elif v != parent[u]:
                path_u = []
                path_v = []
                a, b = u, v
                while a != b:
                    if depth[a] >= depth[b]:
                        path_u.append(a)
                        a = parent[a]
                    else:
                        path_v.append(b)
                        b = parent[b]
                cycle = path_u + [a] + path_v[::-1]
                break

    in_H = [False] * k
    edge_in_H = set()
    for i, u in enumerate(cycle):
        in_H[u] = True
        v = cycle[(i + 1) % len(cycle)]
        edge_in_H.add((u, v) if u < v else (v, u))

    # 2. 初始圈将平面分为内外两个面；2 连通子图每个面的边界均为简单圈。
    faces = [list(cycle), list(cycle)]
    face_sets = [set(cycle), set(cycle)]

    while len(edge_in_H) < m:
        # 3. 枚举当前所有 H 片段：(comp_set 或 None, 固定点集合)。
        fragments = []
        for u in range(k):
            if not in_H[u]:
                continue
            for v in adj[u]:
                if in_H[v] and u < v and (u, v) not in edge_in_H:
                    fragments.append((None, {u, v}))

        visited = [False] * k
        for start in range(k):
            if in_H[start] or visited[start]:
                continue
            comp = {start}
            attachments = set()
            visited[start] = True
            S = [start]
            while S:
                u = S.pop()
                for v in adj[u]:
                    if in_H[v]:
                        attachments.add(v)
                    elif not visited[v]:
                        visited[v] = True
                        comp.add(v)
                        S.append(v)
            fragments.append((comp, attachments))

        # 4. 为每个片段寻找可嵌入的面；若某片段无可行面则不可平面，优先选唯一可行面的片段。
        vertex_faces = [[] for _ in range(k)]
        for j, face in enumerate(faces):
            for u in face:
                vertex_faces[u].append(j)

        chosen_fragment = None
        chosen_face = -1
        for fragment in fragments:
            _, attachments = fragment
            u0 = next(iter(attachments))
            feasible = []
            for j in vertex_faces[u0]:
                if attachments <= face_sets[j]:
                    feasible.append(j)
                    if len(feasible) == 2:
                        break
            if not feasible:
                return False
            if len(feasible) == 1:
                chosen_fragment = fragment
                chosen_face = feasible[0]
            elif chosen_fragment is None:
                chosen_fragment = fragment
                chosen_face = feasible[0]

        # 5. 在选中片段中找连接两个不同固定点的简单路 P。
        comp, attachments = chosen_fragment
        if comp is None:
            x, y = attachments
            path = [x, y]
        else:
            x = next(iter(attachments))
            prev = {}
            Q = deque()
            for w in adj[x]:
                if w in comp:
                    prev[w] = x
                    Q.append(w)
            path = None
            while Q and path is None:
                w = Q.popleft()
                for nxt in adj[w]:
                    if in_H[nxt]:
                        if nxt != x:
                            path = [nxt]
                            cur = w
                            while cur != x:
                                path.append(cur)
                                cur = prev[cur]
                            path.append(x)
                            path.reverse()
                            break
                    elif nxt not in prev:
                        prev[nxt] = w
                        Q.append(nxt)

        # 6. 将路 P 嵌入选中的面 f，将 f 拆分为两个新面，并更新子图 H。
        face = faces[chosen_face]
        ix = face.index(path[0])
        iy = face.index(path[-1])
        if ix > iy:
            ix, iy = iy, ix
            path.reverse()
        internal = path[1:-1]
        face1 = face[ix:iy + 1] + internal[::-1]
        face2 = face[iy:] + face[:ix + 1] + internal
        faces[chosen_face] = face1
        face_sets[chosen_face] = set(face1)
        faces.append(face2)
        face_sets.append(set(face2))

        for u in internal:
            in_H[u] = True
        for u, v in zip(path, path[1:]):
            edge_in_H.add((u, v) if u < v else (v, u))

    return True


def is_planar(n, graph):
    if n <= 4:
        return True
    simple = [list({v for v in graph[u] if v != u}) for u in range(n)]
    for block in biconnected_components(n, simple):
        if len(block) <= 4:
            continue
        vid = {u: i for i, u in enumerate(block)}
        adj = [[] for _ in range(len(block))]
        for u in block:
            iu = vid[u]
            for v in simple[u]:
                if v in vid:
                    adj[iu].append(vid[v])
        if not _dmp_biconnected(len(block), adj):
            return False
    return True
