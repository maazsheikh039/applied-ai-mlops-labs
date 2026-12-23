import heapq
import itertools
import json
from collections import deque
from common import REPORTS

ROWS, COLS = 12, 20
START, GOAL = (0, 0), (11, 19)


def build_grid():
    grid = [["." for _ in range(COLS)] for _ in range(ROWS)]
    for r in (2, 3, 6, 7):
        for c in range(2, 18):
            grid[r][c] = "#"
    return grid


def neighbours(grid, node):
    r, c = node
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and grid[nr][nc] != "#":
            yield (nr, nc)


def reconstruct(parent, node):
    path = []
    while node is not None:
        path.append(node)
        node = parent[node]
    return path[::-1]


def bfs(grid, start, goal):
    frontier = deque([start])
    parent = {start: None}
    expanded = 0
    while frontier:
        node = frontier.popleft()
        expanded += 1
        if node == goal:
            path = reconstruct(parent, node)
            return path, len(path) - 1, expanded
        for nb in neighbours(grid, node):
            if nb not in parent:
                parent[nb] = node
                frontier.append(nb)
    return None, None, expanded


def zero_heuristic(a, b):
    return 0


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(grid, start, goal, h):
    counter = itertools.count()
    frontier = [(h(start, goal), 0, next(counter), start)]
    parent = {start: None}
    g_score = {start: 0}
    expanded = 0

    while frontier:
        _, g, _, node = heapq.heappop(frontier)
        if g > g_score.get(node, float("inf")):
            continue
        expanded += 1
        if node == goal:
            path = reconstruct(parent, node)
            return path, g, expanded

        for nb in neighbours(grid, node):
            ng = g + 1
            if ng < g_score.get(nb, float("inf")):
                g_score[nb] = ng
                parent[nb] = node
                heapq.heappush(frontier, (ng + h(nb, goal), ng, next(counter), nb))

    return None, None, expanded


def render(grid, path, start, goal):
    path_set = set(path or [])
    lines = []
    for r in range(ROWS):
        row_chars = []
        for c in range(COLS):
            if (r, c) == start:
                row_chars.append("S")
            elif (r, c) == goal:
                row_chars.append("G")
            elif (r, c) in path_set:
                row_chars.append("*")
            else:
                row_chars.append(grid[r][c])
        lines.append("".join(row_chars))
    return "\n".join(lines)


def main():
    grid = build_grid()
    runs = {
        "bfs": ("BFS", lambda: bfs(grid, START, GOAL)),
        "ucs": ("UCS (h=0)", lambda: astar(grid, START, GOAL, zero_heuristic)),
        "astar": ("A* (Manhattan)", lambda: astar(grid, START, GOAL, manhattan)),
    }

    results = {}
    for key, (label, fn) in runs.items():
        path, cost, expanded = fn()
        print(f"{label:<15} path cost: {cost:>3}   nodes expanded: {expanded:>4}\n")
        print(render(grid, path, START, GOAL))
        print()
        results[key] = {
            "label": label,
            "cost": cost,
            "expanded": expanded,
            "path_len": len(path) if path else 0,
        }

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "search_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
