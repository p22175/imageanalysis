import numpy as np

def get_pair_score(compat, i, s, j, t):
    if i not in compat:
        return 0.0
    if s not in compat[i]:
        return 0.0

    for (jj, tt, score) in compat[i][s]:
        if jj == j and tt == t:
            return score
    return 0.0


def greedy_reconstruction(tiles, compat, p, q):

    N = len(tiles)

    unused = set(range(N))
    grid = [[None for _ in range(q)] for _ in range(p)]

    first_piece = unused.pop()
    grid[0][0] = first_piece

    for r in range(p):
        for c in range(q):

            if r == 0 and c == 0:
                continue

            best_score = -1
            best_piece = None

            for candidate in unused:

                score = 0.0

                if c > 0:
                    left_piece = grid[r][c - 1]
                    score += get_pair_score(
                        compat,
                        left_piece, "right",
                        candidate, "left"
                    )

                if r > 0:
                    top_piece = grid[r - 1][c]
                    score += get_pair_score(
                        compat,
                        top_piece, "bottom",
                        candidate, "top"
                    )

                if score > best_score:
                    best_score = score
                    best_piece = candidate

            grid[r][c] = best_piece
            unused.remove(best_piece)

    return grid