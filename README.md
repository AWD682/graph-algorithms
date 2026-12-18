# 图论与算法库（`graph_algorithms.py`）

整理自《图论与算法》（问题求解三）课程教材的 Python 图算法库，纯标准库实现（仅依赖 `collections.deque`、`heapq`、`sys`），可直接用于课程实验与 OJ 题目调用。

## 文件结构

```text
lab/
├── graph_algorithms.py       # 图算法库主体（36 个公开函数，覆盖基础遍历至平面性判定）
├── test_graph_algorithms.py  # 基于 unittest 的自动化测试与多算法对拍脚本
└── README.md                 # 使用说明与算法目录
```

## 统一输入输出约定

- **顶点编号**：除第 13 节最大流（`EK_maxflow`、`dinic_maxflow`）使用 `1..n` 编号外，其余算法均默认从 `0` 开始编号（`0..n-1`）。`prepare_hk_input` 额外提供 `first_vertex=1` 选项以兼容 1 起编号的邻接表。
- **邻接表**：
  - 无权图：`graph[u]` 存放 `u` 的邻点 `v`；无向图的每条边需在两个端点各存一次。
  - 带权图：`graph[u]` 存放 `(v, w)`。
  - 二分图匹配（`hungarian`、`hopcroft_karp`）：左右两部各自从 `0` 编号，`graph[u]` 仅存左侧顶点 `u` 连向右侧的邻点。
- **边表**：无权边为 `(u, v)`，带权边为 `(u, v, w)`。无向图算法每条边只传一次；有向图算法按有向弧传入。所有函数均不修改调用者传入的 `graph` 或 `edges`。
- **邻接矩阵**：`matrix[u][v]` 为边权，无边用 `float('inf')` 表示；无向图矩阵应对称。
- **染色编号**：所有边染色与点染色结果均从 `1` 开始编号。
- **无解返回**：不满足前提条件或不存在解时，判定类函数返回 `False`，求解类函数返回 `None`。

---

## 算法目录

### 基础遍历与连通性

| 编号 | 函数签名 | 功能与说明 | 时间复杂度 |
| --- | --- | --- | --- |
| 基础 | `dfs(n, graph, s)` | 深度优先搜索（教材算法 2.1），返回访问标记列表 `visited` | $O(n + m)$ |
| 基础 | `bfs(n, graph, s)` | 广度优先搜索（教材算法 2.3），返回 `(visited, dist)`，不可达为 `inf` | $O(n + m)$ |
| 1 | `cut_vertices(n, graph)` | 割点（Tarjan / DFSCV），支持非连通无向图，返回割点列表 | $O(n + m)$ |
| 2 | `is_bipartite(n, graph)` | 二分图判定（DFSBpt），支持非连通无向图，返回 `bool` | $O(n + m)$ |
| 3 | `euler_trail(n, edges)` | 欧拉迹（Hierholzer），支持重边与自环，返回顶点序列或 `None` | $O(n + m)$ |
| 3 | `fleury(n, edges)` | 欧拉迹（Fleury，教材算法 3.2），支持重边与自环，返回顶点序列或 `None` | $O(m(n + m))$ |
| 4 | `biconnected_components(n, graph)` | 块分解（DFSBlk），返回各 2 连通块的顶点集合列表（桥与孤立点各自成块） | $O(n + m)$ |

### 图匹配

| 编号 | 函数签名 | 功能与说明 | 时间复杂度 |
| --- | --- | --- | --- |
| 5 | `hungarian(n, m, graph)` | 匈牙利算法（DFS 增广），返回二分图最大匹配数 | $O(n(m + e))$ |
| 6 | `prepare_hk_input(n, graph, *, first_vertex=0)` | 将一般无向邻接表二染色并转换为 HK 输入 `(L, R, L_graph)`，非二分图返回 `None` | $O(n + e)$ |
| 6 | `hopcroft_karp(n, m, graph, *, return_matching=False)` | Hopcroft-Karp 二分图最大匹配；`return_matching=True` 时返回 `(匹配数, matchL, matchR)` | $O((n+m+e)\sqrt{n+m})$ |
| 7 | `blossom(n, graph)` | Edmonds 带花树算法，一般无向简单图最大匹配，返回 `(匹配数, match)` | $O(n^3)$ |
| 7 | `minimum_weight_perfect_matching(matrix)` | 状压 DP 求最小权完美匹配，返回 `(总权, [(i, j), ...])` 或 `None`（适合小规模图） | $O(k \cdot 2^k)$ |

### 最小生成树、中国邮递员与旅行商问题

| 编号 | 函数签名 | 功能与说明 | 时间复杂度 |
| --- | --- | --- | --- |
| 8 | `prim_naive(n, matrix)` | 朴素 Prim（邻接矩阵），返回 `(总权重, parent)` 或 `None` | $O(n^2)$ |
| 8 | `prim(n, graph)` | 堆优化 Prim（带权邻接表），返回 `(总权重, parent)` 或 `None` | $O(n + m\log(m+1))$ |
| 8 | `kruskal(n, edges)` | Kruskal（教材算法 6.3），返回 `(总权重, tree_edges)` 或 `None` | $O(n + m\log m)$ |
| 8a | `edmonds_johnson(n, edges, *, return_edge_ids=False)` | 中国邮递员问题（教材算法 6.4），非负权连通无向图，返回 `(最小权, 闭合路线)`（可选返回边下标序列）或 `None` | $O(k(n+m)\log(n+m+1) + k\cdot 2^k)$ |
| 8b | `nearest_neighbor_tsp(n, matrix, s=0)` | TSP 最近邻点启发式（教材算法 6.5），返回 `(总权重, 回路)` 或 `None` | $O(n^2)$ |
| 8b | `christofides_serdyukov(n, matrix)` | TSP Christofides-Serdyukov（教材算法 6.6），满足三角不等式时保证 $3/2$ 近似比 | $O(n^2 + k\cdot 2^k)$ |

### 最短路、有向图连通性与网络流

| 编号 | 函数签名 | 功能与说明 | 时间复杂度 |
| --- | --- | --- | --- |
| 9 | `dijkstra(n, graph, s)` | 堆优化 Dijkstra（非负权图），返回单源最短距离列表 | $O(n + (n+e)\log(n+e+1))$ |
| 10 | `bellman_ford(n, edges, s)` | Bellman-Ford（有向图，允许负权），有从 `s` 可达负环时返回 `None` | $O(n(n + e))$ |
| 11 | `johnson(n, edges)` | Johnson 全源最短路（有向图，允许负权），有负环返回 `None` | $O(nm + n(n+m)\log(n+m))$ |
| 12 | `strong_orientation(n, edges)` | 无向图强连通定向（教材算法 7.1），连通无桥时返回有向边列表，否则返回 `None` | $O(n + m)$ |
| 12 | `tarjan_scc(n, graph)` | Tarjan 有向图强连通分支，返回 `(components, belong)` | $O(n + m)$ |
| 13 | `EK_maxflow(n, m, s, t, edges)` | Edmonds-Karp 最大流（BFS 增广的 Ford-Fulkerson，教材算法 7.4，顶点 `1..n`） | $O(nm^2)$ |
| 13 | `dinic_maxflow(n, m, s, t, edges)` | Dinic 最大流（分层图 + 当前弧优化，顶点 `1..n`） | $O(n^2 m)$ |

### 独立集、覆盖集与支配集（第 8 章）

| 编号 | 函数签名 | 功能与说明 | 时间复杂度 |
| --- | --- | --- | --- |
| 14 | `minimum_edge_cover(n, graph)` | 最小边覆盖集（教材算法 8.1），有孤立点返回 `None`，否则返回边集合 `{(u, v), ...}` | 取决于最大匹配 |
| 14 | `maximal_edge_independent_set(n, edges)` | 极大边独立集 / 最小边支配集 2-近似（教材算法 8.2），返回所选边列表 | $O(n + m)$ |
| 14 | `approx_independent_set(n, graph)` | 最大点独立集近似算法（最小度贪心，教材算法 8.3），返回顶点列表 | $O((n+m)\log(n+m+1))$ |
| 14 | `approx_vertex_cover(n, edges)` | 最小点覆盖集 2-近似算法（教材算法 8.4），复用算法 8.2，返回顶点列表 | $O(n + m)$ |
| 14 | `approx_dominating_set(n, graph)` | 最小点支配集近似算法（最大度贪心，教材算法 8.5），返回顶点列表 | $O((n+m)\log(n+m+1))$ |

### 染色与平面性判定（第 9、10 章）

| 编号 | 函数签名 | 功能与说明 | 时间复杂度 |
| --- | --- | --- | --- |
| 15 | `dece(n, edges)` | 二分图正常 $\Delta$ 边染色（DCEC 分治算法，教材算法 9.1），非二分图返回 `None` | 依赖子图匹配与划分 |
| 15 | `md_matching(n, edges)` | 覆盖二分图所有最大度顶点的匹配（MDMatching，教材算法 9.2），返回边下标列表或 `None` | $O((n+m)\sqrt{n})$ |
| 15 | `euler_partition(n, edges)` | 欧拉划分（EulerPartition，教材算法 9.3），返回边不相交的极长迹/闭迹（边下标列表） | $O(n + m)$ |
| 16 | `misra_gries(n, edges)` | Misra-Gries 一般简单图正常 $\Delta + 1$ 边染色（教材算法 9.4），返回边颜色列表 | $O(mn + n\Delta)$ |
| 17 | `greedy_vertex_coloring(n, graph)` | 按度降序贪心正常点染色（教材算法 9.5），至多用 $\Delta + 1$ 色，返回顶点颜色列表 | $O(n\log n + m)$ |
| 18 | `is_planar(n, graph)` | 平面图判定（DMP 算法，教材算法 10.1），先块分解再逐块判定，支持非连通图/割点/重边/自环 | 每 2 连通块 $O(k^2)$ |

---

## 快速使用示例

```python
import graph_algorithms as ga

# 1. 最短路（Dijkstra）
# 顶点 0..3，graph[u] = [(v, w), ...]
graph = [[(1, 2), (2, 5)], [(2, 1), (3, 4)], [(3, 1)], []]
print(ga.dijkstra(4, graph, 0))  # [0, 2, 3, 4]

# 2. 二分图最大匹配（从普通无向邻接表出发）
adj = [[1, 3], [0, 2], [1, 3], [0, 2]]
L, R, bg = ga.prepare_hk_input(4, adj)
ans, matchL, _ = ga.hopcroft_karp(len(L), len(R), bg, return_matching=True)
matching_edges = [(L[i], R[j]) for i, j in enumerate(matchL) if j != -1]
print(ans, matching_edges)

# 3. 最大流（Dinic，顶点从 1 编号）
flow_edges = [(1, 2, 10), (1, 3, 5), (2, 3, 15), (2, 4, 5), (3, 4, 10)]
print(ga.dinic_maxflow(4, len(flow_edges), 1, 4, flow_edges))  # 15

# 4. 边染色（Misra-Gries）与平面性判定（DMP）
k5_edges = [(i, j) for i in range(5) for j in range(i + 1, 5)]
print(ga.misra_gries(5, k5_edges))  # 至多 5 种颜色（1..5）
k5_adj = [[j for j in range(5) if j != i] for i in range(5)]
print(ga.is_planar(5, k5_adj))      # False
```

---

## 运行测试

在 `lab/` 目录下执行：

```bash
python test_graph_algorithms.py
```

或使用 `unittest` 模块运行：

```bash
python -m unittest test_graph_algorithms.py -v
```

测试脚本覆盖全部 36 个公开函数，包含：
- **经典用例与边界测试**：空图、单点、孤立点、非连通图、自环、重边、负权与负环、$K_5$ / $K_{3,3}$ / Petersen 图 / 正多面体图等；
- **数学性质检验**：Gallai 恒等式（$|M^*| + |C'| = n$）、独立集/覆盖集/支配集定义检验、正常边/点染色合法性与色数上界、强连通定向后通过 `tarjan_scc` 验证强连通性、Christofides $3/2$ 近似比验证；
- **多算法随机对拍**：`euler_trail` vs `fleury`、`hungarian` vs `hopcroft_karp` vs `blossom`、`prim_naive` vs `prim` vs `kruskal`、`dijkstra` vs `bellman_ford` vs `johnson`、`EK_maxflow` vs `dinic_maxflow`。
