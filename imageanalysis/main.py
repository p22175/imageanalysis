import sys
import puzzle 
import borderpreprocess
from borderpreprocess import compute_local_descr
import cv2
import numpy as np
from cnn import cnnFeatureExtractor
import torch
import compatibility
import reconstruction
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt

def l2_normalize(v): #https://numpy.org/devdocs/reference/generated/numpy.linalg.norm.html
    return v / (np.linalg.norm(v) + 1e-8)

def cos_similarity(a, b):
    a_norm = l2_normalize(a)
    b_norm = l2_normalize(b)
    return np.dot(a, b)

def compute_full_descriptor(region, cnn_extractor, debug=False):

    color_descr = borderpreprocess.compute_color_histogram(region)

    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
    grad_descr = borderpreprocess.compute_gradient_descr(gray)

    cnn_vector = cnn_extractor.feature_extraction(region)

    acol = 0.5
    atex = 1.0
    adeep = 2.0

    final_descr = np.concatenate([
        acol*color_descr,
        atex*grad_descr,
        adeep*cnn_vector
    ])

    if debug:
        print("Region shape:", region.shape)
        print("Color dim:", len(color_descr))
        print("Gradient dim:", len(grad_descr))
        print("CNN dim:", len(cnn_vector))
        print("Final dim:", len(final_descr))
        print("Any NaN:", np.isnan(final_descr).any())
        print("-" * 40)

    final_descr = l2_normalize(final_descr)
    

    return final_descr

def save_image(img, filename):
    plt.figure()
    plt.imshow(img)
    plt.axis('off')
    plt.savefig(filename, bbox_inches='tight', dpi=150)
    plt.close()

def main():

    if len(sys.argv) != 2:
        print("python main.py image.jpg")
        return

    img_path = sys.argv[1]

    img = puzzle.load_image(img_path)
    puzzle.show_image(img, "original image")
    save_image(img, "original_image.png")

    tiles, p, q = puzzle.split_into_tiles(img)
    tiles = puzzle.rotate_tiles(tiles)
    tiles = puzzle.shuffle_tiles(tiles)

    shuffled_img = puzzle.reconstruct_grid(tiles, p, q)
    puzzle.show_image(shuffled_img, "shuffled and rotated puzzle")
    save_image(shuffled_img, "shuffled_puzzle.png")

    print(len(tiles), "pieces")

    feature_tiles = {}
    feature_borders = {}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cnn_extractor = cnnFeatureExtractor(device=device)


    for i, tile in enumerate(tiles):

        print(f"\nProcessing tile {i}")
        print("Tile shape:", tile.shape)
        
        gray_tile = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
        feature_tiles[i] = {
            "color": borderpreprocess.compute_color_histogram(tile),
            "texture": borderpreprocess.compute_gradient_descr(gray_tile),
            "deep": cnn_extractor.feature_extraction(tile),
            "local": np.zeros(128)  
        }

        feature_borders[i] = {}

        for side in ["top", "bottom", "left", "right"]:

            strip = borderpreprocess.extract_border_strip(tile, side)
            gray_strip = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)

            feature_borders[i][side] = {
                "color": borderpreprocess.compute_color_histogram(strip),
                "texture": borderpreprocess.compute_gradient_descr(gray_strip),
                "deep": cnn_extractor.feature_extraction(strip),
                "local": compute_local_descr(tile, side, strip)
            }


        print("Computing compatibility matrix...")
        compat = compatibility.compute_compatibility_matrix(feature_borders, feature_tiles)

        print("Best matches per tile:")
        compatibility.print_best_matches(compat)

        grid = reconstruction.greedy_reconstruction(tiles, compat, p, q)

    reconstructed_img = puzzle.reconstruct_grid([tiles[i] for row in grid for i in row], p, q)
    save_image(reconstructed_img, "reconstructed_puzzle.png")
    print("Saved reconstructed puzzle as 'reconstructed_puzzle.png'")

if __name__ == "__main__":
    main()
