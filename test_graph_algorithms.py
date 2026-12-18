import os
import random
import sys
import unittest
from collections import Counter
from itertools import permutations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graph_algorithms as ga


INF = float('inf')


def build_undirected_adj(n, edges):
    graph = [[] for _ in range(n)]
    for u, v in edges:
        graph[u].append(v)
        graph[v].append(u)
    return graph


def build_weighted_undirected_adj(n, edges):
    graph = [[] for _ in range(n)]
    for u, v, w in edges:
        graph[u].append((v, w))
        graph[v].append((u, w))
    return graph


def build_weighted_directed_adj(n, edges):
    graph = [[] for _ in range(n)]
    for u, v, w in edges:
        graph[u].append((v, w))
    return graph


def build_weight_matrix(n, edges):
    matrix = [[INF] * n for _ in range(n)]
    for i in range(n):
        matrix[i][i] = 0
    for u, v, w in edges:
        if w < matrix[u][v]:
            matrix[u][v] = w
        if w < matrix[v][u]:
            matrix[v][u] = w
    return matrix


def canonical_edge(u, v):
    return (u, v) if u <= v else (v, u)


def verify_euler_trail(n, edges, trail):
    if not edges:
        return trail == ([0] if n else [])
    if trail is None or len(trail) != len(edges) + 1:
        return False
    expected = Counter(canonical_edge(u, v) for u, v in edges)
    actual = Counter(canonical_edge(u, v) for u, v in zip(trail, trail[1:]))
    return expected == actual


class TestTraversalAndConnectivity(unittest.TestCase):
    def test_dfs_and_bfs(self):
        # 两个连通分量：{0,1,2,3} 与 {4,5}
        edges = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5)]
        g = build_undirected_adj(6, edges)

        self.assertEqual(ga.dfs(6, g, 0), [True, True, True, True, False, False])
        self.assertEqual(ga.dfs(6, g, 4), [False, False, False, False, True, True])

        visited, dist = ga.bfs(6, g, 0)
        self.assertEqual(visited, [True, True, True, True, False, False])
        self.assertEqual(dist, [0, 1, 1, 2, INF, INF])

    def test_cut_vertices(self):
        # 哑铃图：两个三角形通过顶点 2-3 的桥相连，另加孤立点 6
        edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)]
        g = build_undirected_adj(7, edges)
        self.assertEqual(ga.cut_vertices(7, g), [2, 3])

        # 树：所有非叶节点均为割点
        star = build_undirected_adj(5, [(0, 1), (0, 2), (0, 3), (0, 4)])
        self.assertEqual(ga.cut_vertices(5, star), [0])

        # 环：无割点
        cycle = build_undirected_adj(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
        self.assertEqual(ga.cut_vertices(4, cycle), [])

    def test_is_bipartite(self):
        # 偶环 + 孤立边
        g1 = build_undirected_adj(6, [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5)])
        self.assertTrue(ga.is_bipartite(6, g1))

        # 含奇环（非连通分量里）
        g2 = build_undirected_adj(5, [(0, 1), (2, 3), (3, 4), (4, 2)])
        self.assertFalse(ga.is_bipartite(5, g2))

        # 空图
        self.assertTrue(ga.is_bipartite(0, []))

    def test_biconnected_components(self):
        # 三角形 {0,1,2} + 桥 (2,3) + 四元环 {3,4,5,6} + 孤立点 7
        edges = [
            (0, 1), (1, 2), (2, 0),
            (2, 3),
            (3, 4), (4, 5), (5, 6), (6, 3),
        ]
        g = build_undirected_adj(8, edges)
        blocks = ga.biconnected_components(8, g)
        self.assertEqual(
            {frozenset(b) for b in blocks},
            {frozenset({0, 1, 2}), frozenset({2, 3}), frozenset({3, 4, 5, 6}), frozenset({7})},
        )


class TestEulerAndOrientation(unittest.TestCase):
    def test_euler_trail_and_fleury(self):
        # 含欧拉回路、含欧拉开迹、重边、自环、无欧拉迹、空边
        cases = [
            (0, [], True),
            (3, [], True),
            (4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 0), (1, 2), (1, 2)], True),
            (4, [(0, 1), (1, 2), (2, 3), (0, 2)], True),  # 恰有 2 个奇度点
            (4, [(0, 1), (0, 2), (0, 3)], False),         # 4 个奇度点
            (4, [(0, 1), (2, 3)], False),                 # 有边部分不连通
        ]
        for n, edges, exists in cases:
            backup = list(edges)
            t1 = ga.euler_trail(n, edges)
            t2 = ga.fleury(n, edges)
            self.assertEqual(edges, backup)
            if exists:
                self.assertTrue(verify_euler_trail(n, edges, t1))
                self.assertTrue(verify_euler_trail(n, edges, t2))
            else:
                self.assertIsNone(t1)
                self.assertIsNone(t2)

    def test_strong_orientation_and_tarjan_scc(self):
        # 2-边连通图（含重边与自环）：存在强连通定向
        edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2), (0, 1), (3, 3)]
        arcs = ga.strong_orientation(5, edges)
        self.assertIsNotNone(arcs)
        self.assertEqual(len(arcs), len(edges))
        # 每条定向弧对应原无向边
        for (u, v), (a, b) in zip(edges, arcs):
            self.assertEqual(canonical_edge(u, v), canonical_edge(a, b))
        # 用 Tarjan 验证定向结果确实强连通（仅 1 个 SCC）
        digraph = [[] for _ in range(5)]
        for a, b in arcs:
            digraph[a].append(b)
        sccs, belong = ga.tarjan_scc(5, digraph)
        self.assertEqual(len(sccs), 1)
        self.assertEqual(set(sccs[0]), {0, 1, 2, 3, 4})
        self.assertEqual(len(set(belong)), 1)

        # 含割边：无强连通定向
        bridge_edges = [(0, 1), (1, 2), (2, 0), (2, 3)]
        self.assertIsNone(ga.strong_orientation(4, bridge_edges))

        # 非连通图：无强连通定向
        self.assertIsNone(ga.strong_orientation(4, [(0, 1), (1, 0), (2, 3), (3, 2)]))

        # Tarjan SCC 独立测试（多个分量）
        dg = [[1], [2], [0, 3], [4], [5], [3], []]
        sccs, belong = ga.tarjan_scc(7, dg)
        self.assertEqual(
            {frozenset(c) for c in sccs},
            {frozenset({0, 1, 2}), frozenset({3, 4, 5}), frozenset({6})},
        )
        for idx, comp in enumerate(sccs):
            for u in comp:
                self.assertEqual(belong[u], idx)


class TestMatching(unittest.TestCase):
    def test_bipartite_matchings_cross_check(self):
        rng = random.Random(2026)
        for _ in range(25):
            nl = rng.randint(1, 10)
            nr = rng.randint(1, 10)
            bg = [[] for _ in range(nl)]
            full_edges = []
            for u in range(nl):
                for v in range(nr):
                    if rng.random() < 0.35:
                        bg[u].append(v)
                        full_edges.append((u, nl + v))

            ans_hungarian = ga.hungarian(nl, nr, bg)
            ans_hk, matchL, matchR = ga.hopcroft_karp(nl, nr, bg, return_matching=True)
            full_g = build_undirected_adj(nl + nr, full_edges)
            ans_blossom, match_b = ga.blossom(nl + nr, full_g)

            self.assertEqual(ans_hungarian, ans_hk)
            self.assertEqual(ans_hk, ans_blossom)

            # 验证 HK 匹配合法性
            cnt = 0
            for u, v in enumerate(matchL):
                if v != -1:
                    self.assertIn(v, bg[u])
                    self.assertEqual(matchR[v], u)
                    cnt += 1
            self.assertEqual(cnt, ans_hk)

            # 验证 Blossom 匹配合法性
            matched_edges = 0
            for u, v in enumerate(match_b):
                if v != -1:
                    self.assertIn(v, full_g[u])
                    self.assertEqual(match_b[v], u)
                    if u < v:
                        matched_edges += 1
            self.assertEqual(matched_edges, ans_blossom)

    def test_prepare_hk_input(self):
        # 1 起编号的二分图
        g1 = [
            [],
            [2, 4],
            [1, 3],
            [2, 4],
            [1, 3],
        ]
        res = ga.prepare_hk_input(4, g1, first_vertex=1)
        self.assertIsNotNone(res)
        L, R, bg = res
        ans, matchL, _ = ga.hopcroft_karp(len(L), len(R), bg, return_matching=True)
        self.assertEqual(ans, 2)
        for i, j in enumerate(matchL):
            if j != -1:
                self.assertIn(R[j], g1[L[i]])

        # 非二分图返回 None
        tri = build_undirected_adj(3, [(0, 1), (1, 2), (2, 0)])
        self.assertIsNone(ga.prepare_hk_input(3, tri))

    def test_blossom_odd_cycles(self):
        # 五元环 + 悬挂边（必须收缩奇圈才能找到大小为 3 的完美匹配）
        edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 5)]
        g = build_undirected_adj(6, edges)
        ans, match = ga.blossom(6, g)
        self.assertEqual(ans, 3)
        for u, v in enumerate(match):
            self.assertNotEqual(v, -1)
            self.assertEqual(match[v], u)
            self.assertIn(v, g[u])

        # Petersen 图（10 顶点，存在完美匹配，大小为 5）
        petersen = (
            [(i, (i + 1) % 5) for i in range(5)]
            + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
            + [(i, 5 + i) for i in range(5)]
        )
        ans_p, _ = ga.blossom(10, build_undirected_adj(10, petersen))
        self.assertEqual(ans_p, 5)

    def test_minimum_weight_perfect_matching(self):
        matrix = [
            [0, 10, 1, 8],
            [10, 0, 9, 2],
            [1, 9, 0, 7],
            [8, 2, 7, 0],
        ]
        total, pairs = ga.minimum_weight_perfect_matching(matrix)
        self.assertEqual(total, 3)  # (0,2)=1 + (1,3)=2
        self.assertEqual({canonical_edge(u, v) for u, v in pairs}, {(0, 2), (1, 3)})

        # 奇数个顶点无完美匹配
        self.assertIsNone(ga.minimum_weight_perfect_matching([[0, 1, 1], [1, 0, 1], [1, 1, 0]]))

        # 无法完美匹配
        disconnected = [
            [0, 1, INF, INF],
            [1, 0, INF, INF],
            [INF, INF, 0, INF],
            [INF, INF, INF, 0],
        ]
        self.assertIsNone(ga.minimum_weight_perfect_matching(disconnected))


class TestMSTAndRouting(unittest.TestCase):
    def test_mst_algorithms_cross_check(self):
        # 边界：空图、单点、不连通
        self.assertEqual(ga.prim_naive(0, []), (0, []))
        self.assertEqual(ga.prim(0, []), (0, []))
        self.assertEqual(ga.kruskal(0, []), (0, []))
        self.assertEqual(ga.kruskal(1, []), (0, []))
        self.assertIsNone(ga.kruskal(3, [(0, 1, 2)]))
        self.assertIsNone(ga.prim(3, build_weighted_undirected_adj(3, [(0, 1, 2)])))
        self.assertIsNone(ga.prim_naive(3, build_weight_matrix(3, [(0, 1, 2)])))

        # 随机连通带权图（含负权与重边）三算法对拍
        rng = random.Random(100)
        for _ in range(25):
            n = rng.randint(2, 14)
            edges = []
            # 先构造一棵随机生成树确保连通
            for v in range(1, n):
                u = rng.randrange(v)
                edges.append((u, v, rng.randint(-5, 20)))
            for _ in range(n * 2):
                u, v = rng.randrange(n), rng.randrange(n)
                edges.append((u, v, rng.randint(-5, 20)))

            w1, p1 = ga.prim_naive(n, build_weight_matrix(n, edges))
            w2, p2 = ga.prim(n, build_weighted_undirected_adj(n, edges))
            w3, tree_edges = ga.kruskal(n, edges)

            self.assertEqual(w1, w2)
            self.assertEqual(w2, w3)
            self.assertEqual(len(tree_edges), n - 1)
            self.assertEqual(p1[0], -1)
            self.assertEqual(p2[0], -1)

    def test_edmonds_johnson_cpp(self):
        # 简单带权菱形 + 对角线，含重边
        edges = [
            (0, 1, 3),
            (1, 2, 4),
            (2, 3, 2),
            (3, 0, 5),
            (0, 2, 1),
            (0, 2, 6),  # 较重平行边，仍须走一次；重复路径应选权 1 的边
        ]
        # 顶点度：d(0)=4, d(1)=2, d(2)=4, d(3)=2，已是欧拉图，总权 = 21
        total, route, eids = ga.edmonds_johnson(4, edges, return_edge_ids=True)
        self.assertEqual(total, 21)
        self.assertEqual(route[0], route[-1])
        self.assertEqual(sorted(eids), list(range(len(edges))))

        # 含奇度顶点（四顶点路径 0-1-2-3）：最短闭合路线需往返一次，总权 = 2 * (2+3+4) = 18
        path_edges = [(0, 1, 2), (1, 2, 3), (2, 3, 4)]
        total2, route2 = ga.edmonds_johnson(4, path_edges)
        self.assertEqual(total2, 18)
        self.assertEqual(route2[0], route2[-1])

        # 不连通返回 None
        self.assertIsNone(ga.edmonds_johnson(3, [(0, 1, 1)]))
        # 负权抛异常
        with self.assertRaises(ValueError):
            ga.edmonds_johnson(2, [(0, 1, -1)])

    def test_tsp_algorithms(self):
        # 欧氏平面点集满足三角不等式，验证最近邻合法性与 Christofides 3/2 近似比
        rng = random.Random(7)
        for _ in range(10):
            n = 7
            pts = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n)]
            matrix = [
                [((pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2) ** 0.5 for j in range(n)]
                for i in range(n)
            ]

            # 暴力求精确最优 TSP
            opt = min(
                sum(matrix[u][v] for u, v in zip((0,) + p, p + (0,)))
                for p in permutations(range(1, n))
            )

            nn_w, nn_route = ga.nearest_neighbor_tsp(n, matrix, s=0)
            cs_w, cs_route = ga.christofides_serdyukov(n, matrix)

            for w, route in ((nn_w, nn_route), (cs_w, cs_route)):
                self.assertEqual(len(route), n + 1)
                self.assertEqual(route[0], route[-1])
                self.assertEqual(set(route[:-1]), set(range(n)))
                recomputed = sum(matrix[u][v] for u, v in zip(route, route[1:]))
                self.assertAlmostEqual(w, recomputed, places=6)
                self.assertGreaterEqual(w + 1e-6, opt)

            self.assertLessEqual(cs_w, 1.5 * opt + 1e-6)


class TestShortestPaths(unittest.TestCase):
    def test_nonnegative_cross_check(self):
        rng = random.Random(31)
        for _ in range(15):
            n = rng.randint(2, 12)
            edges = []
            for _ in range(n * 3):
                u, v = rng.randrange(n), rng.randrange(n)
                w = rng.randint(0, 15)
                edges.append((u, v, w))
            g = build_weighted_directed_adj(n, edges)
            all_pairs = ga.johnson(n, edges)
            self.assertIsNotNone(all_pairs)
            for s in range(n):
                d_dij = ga.dijkstra(n, g, s)
                d_bf = ga.bellman_ford(n, edges, s)
                self.assertEqual(d_dij, d_bf)
                self.assertEqual(d_dij, all_pairs[s])

    def test_negative_weights_and_cycles(self):
        # 含负权边但无负环
        edges = [(0, 1, 4), (0, 2, 5), (2, 1, -3), (1, 3, 2), (3, 2, 2)]
        all_pairs = ga.johnson(4, edges)
        self.assertIsNotNone(all_pairs)
        for s in range(4):
            self.assertEqual(ga.bellman_ford(4, edges, s), all_pairs[s])
        self.assertEqual(all_pairs[0], [0, 2, 5, 4])

        # 含负环：从 0 不可达负环，从 1 可达负环
        neg_cycle_edges = [(0, 3, 5), (1, 2, 1), (2, 1, -3)]
        self.assertEqual(ga.bellman_ford(4, neg_cycle_edges, 0), [0, INF, INF, 5])
        self.assertIsNone(ga.bellman_ford(4, neg_cycle_edges, 1))
        self.assertIsNone(ga.johnson(4, neg_cycle_edges))


class TestMaxFlow(unittest.TestCase):
    def test_classic_and_random_networks(self):
        # 经典流网络（顶点 1..6），最大流为 23
        edges = [
            (1, 2, 16), (1, 3, 13), (2, 3, 10), (3, 2, 4),
            (2, 4, 12), (4, 3, 9), (3, 5, 14), (5, 4, 7),
            (4, 6, 20), (5, 6, 4),
        ]
        self.assertEqual(ga.EK_maxflow(6, len(edges), 1, 6, edges), 23)
        self.assertEqual(ga.dinic_maxflow(6, len(edges), 1, 6, edges), 23)

        # s == t 返回 0
        self.assertEqual(ga.EK_maxflow(3, 1, 1, 1, [(1, 2, 5)]), 0)
        self.assertEqual(ga.dinic_maxflow(3, 1, 1, 1, [(1, 2, 5)]), 0)

        # 随机网络（含重边与反向弧）EK 与 Dinic 对拍
        rng = random.Random(55)
        for _ in range(20):
            n = rng.randint(2, 15)
            m = rng.randint(0, n * 3)
            rand_edges = [
                (rng.randint(1, n), rng.randint(1, n), rng.randint(0, 20))
                for _ in range(m)
            ]
            s, t = 1, n
            f_ek = ga.EK_maxflow(n, m, s, t, rand_edges)
            f_dinic = ga.dinic_maxflow(n, m, s, t, rand_edges)
            self.assertEqual(f_ek, f_dinic)


class TestIndependentCoverDominating(unittest.TestCase):
    def test_minimum_edge_cover(self):
        # 空图返回空集；有孤立点返回 None
        self.assertEqual(ga.minimum_edge_cover(0, []), set())
        self.assertIsNone(ga.minimum_edge_cover(3, [[1], [0], []]))

        # 一般图（含奇环）和二分图：验证覆盖性及 Gallai 恒等式 |M*| + |C'| = n
        rng = random.Random(88)
        for _ in range(25):
            n = rng.randint(2, 14)
            edges = [(i, (i + 1) % n) for i in range(n)]  # 确保无孤立点
            for u in range(n):
                for v in range(u + 1, n):
                    if rng.random() < 0.2:
                        edges.append((u, v))
            edges = list({canonical_edge(u, v) for u, v in edges})
            g = build_undirected_adj(n, edges)

            cover = ga.minimum_edge_cover(n, g)
            self.assertIsNotNone(cover)
            covered_v = set()
            edge_set = set(edges)
            for u, v in cover:
                self.assertIn(canonical_edge(u, v), edge_set)
                covered_v.add(u)
                covered_v.add(v)
            self.assertEqual(covered_v, set(range(n)))

            max_match, _ = ga.blossom(n, g)
            self.assertEqual(len(cover) + max_match, n)

    def test_chapter8_approx_algorithms(self):
        rng = random.Random(123)
        for _ in range(30):
            n = rng.randint(0, 18)
            edges = [
                (u, v)
                for u in range(n)
                for v in range(u + 1, n)
                if rng.random() < 0.35
            ]
            g = build_undirected_adj(n, edges)

            # 8.2 极大边独立集（同时为极小边支配集 / 最小边支配集 2-近似）
            meis = ga.maximal_edge_independent_set(n, edges)
            sat = set()
            for u, v in meis:
                self.assertNotIn(u, sat)
                self.assertNotIn(v, sat)
                sat.add(u)
                sat.add(v)
            for u, v in edges:
                self.assertTrue(u in sat or v in sat)

            # 8.3 最大点独立集近似（验证独立性与极大性）
            ind = ga.approx_independent_set(n, g)
            ind_set = set(ind)
            self.assertEqual(len(ind), len(ind_set))
            for u, v in edges:
                self.assertFalse(u in ind_set and v in ind_set)
            for u in range(n):
                if u not in ind_set:
                    self.assertTrue(any(v in ind_set for v in g[u]))

            # 8.4 最小点覆盖集 2-近似
            vc = ga.approx_vertex_cover(n, edges)
            vc_set = set(vc)
            self.assertEqual(len(vc), len(vc_set))
            for u, v in edges:
                self.assertTrue(u in vc_set or v in vc_set)

            # 8.5 最小点支配集近似
            ds = ga.approx_dominating_set(n, g)
            ds_set = set(ds)
            self.assertEqual(len(ds), len(ds_set))
            for u in range(n):
                self.assertTrue(u in ds_set or any(v in ds_set for v in g[u]))


class TestColoring(unittest.TestCase):
    def _assert_proper_edge_coloring(self, n, edges, colors, max_colors):
        self.assertEqual(len(colors), len(edges))
        used_at = [set() for _ in range(n)]
        for (u, v), c in zip(edges, colors):
            self.assertGreaterEqual(c, 1)
            self.assertLessEqual(c, max_colors)
            self.assertNotIn(c, used_at[u])
            self.assertNotIn(c, used_at[v])
            used_at[u].add(c)
            used_at[v].add(c)

    def test_dece_and_md_matching(self):
        # 非二分图返回 None
        self.assertIsNone(ga.dece(3, [(0, 1), (1, 2), (2, 0)]))
        self.assertIsNone(ga.md_matching(3, [(0, 1), (1, 2), (2, 0)]))
        self.assertEqual(ga.dece(3, []), [])
        self.assertEqual(ga.md_matching(3, []), [])

        rng = random.Random(91)
        for _ in range(20):
            nl = rng.randint(1, 10)
            nr = rng.randint(1, 10)
            edges = [
                (u, nl + v)
                for u in range(nl)
                for v in range(nr)
                if rng.random() < 0.45
            ]
            if not edges:
                continue
            n = nl + nr
            deg = [0] * n
            for u, v in edges:
                deg[u] += 1
                deg[v] += 1
            delta = max(deg)

            # 验证 MDMatching：是合法匹配且饱和所有最大度顶点
            m_ids = ga.md_matching(n, edges)
            matched_v = set()
            for eid in m_ids:
                u, v = edges[eid]
                self.assertNotIn(u, matched_v)
                self.assertNotIn(v, matched_v)
                matched_v.add(u)
                matched_v.add(v)
            for u in range(n):
                if deg[u] == delta:
                    self.assertIn(u, matched_v)

            # 验证 DCEC：恰用至多 Δ 种颜色的正常边染色
            colors = ga.dece(n, edges)
            self._assert_proper_edge_coloring(n, edges, colors, delta)

    def test_euler_partition(self):
        self.assertEqual(ga.euler_partition(3, []), [])

        # 含重边、自环与奇偶混合度数
        edges = [(0, 1), (1, 2), (2, 0), (0, 3), (0, 3), (3, 3), (1, 4)]
        backup = list(edges)
        trails = ga.euler_partition(5, edges)
        self.assertEqual(edges, backup)

        seen = []
        for trail in trails:
            self.assertGreater(len(trail), 0)
            seen.extend(trail)
            # 检查相邻两条边首尾相接
            if len(trail) >= 2:
                ends = set(edges[trail[0]])
                for idx in range(1, len(trail)):
                    u, v = edges[trail[idx]]
                    common = ends & {u, v}
                    self.assertTrue(common)
                    ends = {v if x == u else u for x in common}
        self.assertEqual(sorted(seen), list(range(len(edges))))

    def test_misra_gries_and_greedy_vertex_coloring(self):
        self.assertEqual(ga.misra_gries(4, []), [])
        self.assertEqual(ga.greedy_vertex_coloring(0, []), [])

        rng = random.Random(94)
        for _ in range(25):
            n = rng.randint(1, 18)
            edges = [
                (u, v)
                for u in range(n)
                for v in range(u + 1, n)
                if rng.random() < 0.4
            ]
            g = build_undirected_adj(n, edges)
            delta = max((len(adj) for adj in g), default=0)

            # Misra-Gries：至多 Δ+1 种颜色的正常边染色
            ec = ga.misra_gries(n, edges)
            self._assert_proper_edge_coloring(n, edges, ec, delta + 1)

            # 算法 9.5 点染色：至多 Δ+1 种颜色的正常点染色
            vc = ga.greedy_vertex_coloring(n, g)
            self.assertEqual(len(vc), n)
            for c in vc:
                self.assertGreaterEqual(c, 1)
                self.assertLessEqual(c, delta + 1)
            for u, v in edges:
                self.assertNotEqual(vc[u], vc[v])


class TestPlanarity(unittest.TestCase):
    def test_non_planar_graphs(self):
        # K5 与细分 K5
        k5 = [(i, j) for i in range(5) for j in range(i + 1, 5)]
        self.assertFalse(ga.is_planar(5, build_undirected_adj(5, k5)))
        sub_k5 = k5[:-1] + [(3, 5), (5, 4)]
        self.assertFalse(ga.is_planar(6, build_undirected_adj(6, sub_k5)))

        # K3,3 与细分 K3,3
        k33 = [(i, 3 + j) for i in range(3) for j in range(3)]
        self.assertFalse(ga.is_planar(6, build_undirected_adj(6, k33)))
        sub_k33 = k33[:-1] + [(2, 6), (6, 7), (7, 5)]
        self.assertFalse(ga.is_planar(8, build_undirected_adj(8, sub_k33)))

        # Petersen 图
        petersen = (
            [(i, (i + 1) % 5) for i in range(5)]
            + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
            + [(i, 5 + i) for i in range(5)]
        )
        self.assertFalse(ga.is_planar(10, build_undirected_adj(10, petersen)))

        # 含割点连接一个非平面块
        mixed_bad = [(0, 1), (1, 2)] + [(2 + u, 2 + v) for u, v in k33]
        self.assertFalse(ga.is_planar(8, build_undirected_adj(8, mixed_bad)))

    def test_planar_graphs(self):
        # K5 删一边、K3,3 删一边
        k5 = [(i, j) for i in range(5) for j in range(i + 1, 5)]
        self.assertTrue(ga.is_planar(5, build_undirected_adj(5, k5[:-1])))
        k33 = [(i, 3 + j) for i in range(3) for j in range(3)]
        self.assertTrue(ga.is_planar(6, build_undirected_adj(6, k33[:-1])))

        # 立方体、十二面体、二十面体
        cube = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        self.assertTrue(ga.is_planar(8, build_undirected_adj(8, cube)))
        # 含重边与自环不影响平面性
        self.assertTrue(ga.is_planar(8, build_undirected_adj(8, cube + [(0, 0), (0, 1)])))

        icosa = [
            (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
            (1, 2), (2, 3), (3, 4), (4, 5), (5, 1),
            (1, 6), (2, 6), (2, 7), (3, 7), (3, 8),
            (4, 8), (4, 9), (5, 9), (5, 10), (1, 10),
            (6, 7), (7, 8), (8, 9), (9, 10), (10, 6),
            (11, 6), (11, 7), (11, 8), (11, 9), (11, 10),
        ]
        self.assertTrue(ga.is_planar(12, build_undirected_adj(12, icosa)))
        self.assertFalse(ga.is_planar(12, build_undirected_adj(12, icosa + [(0, 11)])))

        # 随机极大平面三角剖分（30 顶点）
        rng = random.Random(101)
        for _ in range(10):
            tris = [(0, 1, 2)]
            edges_set = {(0, 1), (1, 2), (0, 2)}
            for v in range(3, 30):
                a, b, c = tris.pop(rng.randrange(len(tris)))
                tris.extend([(a, b, v), (b, c, v), (c, a, v)])
                for x in (a, b, c):
                    edges_set.add(canonical_edge(x, v))
            self.assertTrue(ga.is_planar(30, build_undirected_adj(30, list(edges_set))))


if __name__ == '__main__':
    unittest.main(verbosity=2)
