import numpy as np
import cv2
import os
import sys
import random
import matplotlib.pyplot as plt

def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError("Image not found")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def show_image(img, title="Image"):
    plt.figure()
    plt.imshow(img)
    plt.title(title)
    plt.axis("off")
    plt.show()

def split_into_tiles(img):
    H, W, C = img.shape

    while True:
        try:
            p = int(input("give number of rows (p): "))
            q = int(input("give number of cols (q): "))

            if H % p == 0 and W % q == 0:
                break
            else:
                print("image dimensions are not divisible by p and q, please try again")
        except ValueError:
            print("please give valid int")

    h = H // p
    w = W // q

    tiles = []

    for r in range(p):
        for c in range(q):
            tile = img[r*h:(r+1)*h, c*w:(c+1)*w]
            tiles.append(tile)

    return tiles, p, q

def shuffle_tiles(tiles):
    random.shuffle(tiles)
    return tiles

def rotate_tiles(tiles):
    rotated_tiles = []

    for tile in tiles:
       h, w, _ = tile.shape
       if h == w:
           r = random.randint(0,3)
           tile = np.rot90(tile, r)
       rotated_tiles.append(tile)
       
    return rotated_tiles

def reconstruct_grid(tiles, P, Q):
    rows = []
    index = 0

    for r in range(P):
        row_tiles = []
        for c in range(Q):
            row_tiles.append(tiles[index])
            index += 1
        rows.append(np.hstack(row_tiles))

    return np.vstack(rows)

def create_puzzle(img_path):
    img = load_image(img_path)

    tiles, p, q = split_into_tiles(img)
    tiles = rotate_tiles(tiles)
    tiles = shuffle_tiles(tiles)

    return tiles, p, q


