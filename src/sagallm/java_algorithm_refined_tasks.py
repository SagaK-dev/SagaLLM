"""New author-side options for the five PR #116 wording observations.

Preference order is fixed before the admission run. Do not use the prior
wording as a fallback. A mixed-language graph option remains review-required.
"""
REFINEMENTS = {
    "edit_distance-rolling-ja": (
        "2語 [a-z]{1,20} の編集距離を出力。挿入/削除/置換=1。1次元DP行交替。",
        "2語 [a-z]{1,20} の編集距離を出力。挿入/削除/置換=1。1次元配列を交互更新するDP。",
    ),
    "unweighted_graph_distance-bfs-ja": (
        "n=1..20 m=0..190 無向辺(u v)*m a b;V=[0,n);キューBFS:最短辺数(a,b),到達不能=-1",
        "n=1..20 m=0..190 (u v)*m a b;無向,V=[0,n);キューBFS:最短辺数(a,b),不通=-1",
    ),
    "unweighted_graph_distance-floyd-ja": (
        "n=1..20 m=0..190 (u v)*m a b;無向,V=[0,n);Floyd-Warshall:最短辺数(a,b),到達不能=-1",
        "n=1..20 m=0..190 無向(u v)*m a b;V=[0,n);Floyd-Warshall:print min hops(a,b),不通=-1",
        "n=1..20 m=0..190 (u v)*m a b;無向,V=[0,n);Floyd-Warshall:print min hops(a,b),unreachable=-1",
    ),
    "unweighted_graph_distance-bfs-en": (
        "n m (u v)*m a b; undirected, V=0..n-1,n=1..20,m=0..190. Print min hops a to b, -1 if unreachable. Queue BFS.",
        "n=1..20 m=0..190 (u v)*m a b;undirected,V=[0,n);Queue BFS: print min hops(a,b),unreachable=-1",
    ),
    "unweighted_graph_distance-floyd-en": (
        "n=1..20 m=0..190 (u v)*m a b;undirected,V=[0,n);Floyd-Warshall: print min hops(a,b),unreachable=-1",
        "n=1..20 m=0..190 (u v)*m a b;undirected,V=[0,n);Floyd-Warshall: print min hops(a,b),no path=-1",
    ),
}
