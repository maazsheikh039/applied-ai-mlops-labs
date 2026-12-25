"""Task 5 - greedy nearest-neighbour centroid tracker with line counting."""
import math


class CentroidTracker:
    def __init__(self, max_distance=30, max_missed=5, line_x=160):
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.line_x = line_x
        self.tracks = {}
        self.next_id = 0
        self.count = 0

    def update(self, centroids):
        unmatched = list(range(len(centroids)))
        for tid in list(self.tracks):
            tr = self.tracks[tid]
            best_j, best_d = None, self.max_distance
            for j in unmatched:
                d = math.dist(tr["c"], centroids[j])
                if d <= best_d:
                    best_j, best_d = j, d
            if best_j is not None:
                prev_x = tr["c"][0]
                new_c = centroids[best_j]
                if not tr["counted"] and prev_x < self.line_x <= new_c[0]:
                    self.count += 1
                    tr["counted"] = True
                tr["c"], tr["missed"] = new_c, 0
                unmatched.remove(best_j)
            else:
                tr["missed"] += 1
                if tr["missed"] > self.max_missed:
                    del self.tracks[tid]

        for j in unmatched:
            self.tracks[self.next_id] = {"c": centroids[j], "missed": 0, "counted": False}
            self.next_id += 1

        return {tid: tr["c"] for tid, tr in self.tracks.items()}
