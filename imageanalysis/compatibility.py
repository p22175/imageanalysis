import numpy as np


def euclidean(a, b):
    return np.linalg.norm(a - b)


def cosine_similarity(a, b):
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    sim = np.dot(a, b)

    return (sim + 1) / 2.0

def gaussian_similarity(distance, lam=1.0):
    return np.exp(-lam * (distance ** 2))


def compute_descriptor_similarities(
        d,
        feature_borders,
        feature_tiles,
        i, s, j, t,
        lam=1.0):

    if d == "deep":

        C_side = cosine_similarity(
            feature_borders[i][s][d],
            feature_borders[j][t][d]
        )

        C_tile = cosine_similarity(
            feature_tiles[i][d],
            feature_tiles[j][d]
        )


    else:

        d_side = euclidean(
            feature_borders[i][s][d],
            feature_borders[j][t][d]
        )

        d_tile = euclidean(
            feature_tiles[i][d],
            feature_tiles[j][d]
        )

        C_side = gaussian_similarity(d_side, lam)
        C_tile = gaussian_similarity(d_tile, lam)

    return C_side, C_tile

def descriptor_compatibility(
        d,
        feature_borders,
        feature_tiles,
        i, s, j, t,
        w_side=1.0,
        w_tile=0.5,
        lam=1.0):

    C_side, C_tile = compute_descriptor_similarities(
        d,
        feature_borders,
        feature_tiles,
        i, s, j, t,
        lam
    )

    return w_side * C_side + w_tile * C_tile


def total_compatibility(
        feature_borders,
        feature_tiles,
        i, s, j, t):

    families = ["color", "texture", "deep", "local"]

    alpha = {
        "color": 1.0,
        "texture": 0.7,
        "deep": 1.5,
        "local": 0.8
    }

    w_side = {
        "color": 1.0,
        "texture": 1.0,
        "deep": 1.0,
        "local": 1.0
    }

    w_tile = {
        "color": 0.5,
        "texture": 0.5,
        "deep": 0.5,
        "local": 0.3
    }

    total_score = 0.0

    for d in families:

        C_d = descriptor_compatibility(
            d,
            feature_borders,
            feature_tiles,
            i, s, j, t,
            w_side=w_side[d],
            w_tile=w_tile[d]
        )

        total_score += alpha[d] * C_d

    return total_score

def sides_are_compatible(s, t):

    valid_pairs = {
        ("right", "left"),
        ("left", "right"),
        ("top", "bottom"),
        ("bottom", "top")
    }

    return (s, t) in valid_pairs

def compute_compatibility_matrix(feature_borders, feature_tiles):

    N = len(feature_tiles)
    compatibility = {}

    for i in range(N):

        compatibility[i] = {}

        for s in ["top", "bottom", "left", "right"]:
            compatibility[i][s] = []

            for j in range(N):
                if i == j:
                    continue

                for t in ["top", "bottom", "left", "right"]:
                    if not sides_are_compatible(s, t):
                        continue

                    score = total_compatibility(
                        feature_borders,
                        feature_tiles,
                        i, s, j, t
                    )

                    compatibility[i][s].append((j, t, score))

            compatibility[i][s].sort(key=lambda x: x[2], reverse=True)

    return compatibility


def print_best_matches(compatibility, top_k=3):

    for i in compatibility:
        print(f"\nTile {i}")

        for s in compatibility[i]:
            print(f"  Side {s}:")

            for j, t, score in compatibility[i][s][:top_k]:
                print(f"Tile {j}, side {t}, score={score:.4f}")
