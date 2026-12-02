import numpy as np
import cv2
import os
import sys
import random
import matplotlib.pyplot as plt
from puzzle import create_puzzle

def extract_border_strip(tile, side, wb=None):
    h, w, _ = tile.shape

    if wb is None:
        wb = max(1, int(0.05 * min(h, w)))
    
    if side == "top":
        return tile[:wb, :, :]
    elif side == "bottom":
        return tile[h-wb:h, :, :]
    elif side == "left":
        return tile[:, :wb, :]
    elif side == "right":
        return tile[:, w-wb:w, :]
    else: 
        raise ValueError("invalid side ")

def compute_color_histogram(region, bins=8):
    hsv = cv2.cvtColor(region, cv2.COLOR_RGB2HSV)

    features = []

    for c in range(3):
        hist = np.histogram(hsv[:,:,c], bins=bins, range=(0,256))[0]

        hist = hist / (np.sum(hist) + 1e-8)
        features.extend(hist)
    
    return np.array(features)


def compute_gradients(gray): 
    gray = np.float32(gray)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    magnitude = np.sqrt(gx**2 + gy**2)
    orientation = np.arctan2(gy, gx)

    orientation[orientation<0] += 2*np.pi

    return gx, gy, magnitude, orientation

def harris_detector(gray, k=0.04):
    gx, gy, _, _ = compute_gradients(gray)

    ixx = gx * gx
    iyy = gy * gy
    ixy = gx * gy

    ixx = cv2.GaussianBlur(ixx, (3,3), 1)
    iyy = cv2.GaussianBlur(iyy, (3,3), 1)
    ixy = cv2.GaussianBlur(ixy, (3,3), 1)

    det = ixx*iyy - ixy*ixy
    trace = ixx + iyy

    r = det - k*(trace**2)

    return r

def harris_keypoints(r, threshold_ratio=0.01):
    threshold = threshold_ratio * r.max()
    keypoints = []

    for y in range(1, r.shape[0]-1):
        for x in range(1, r.shape[1]-1):

            if r[y,x] > threshold:
                patch = r[y-1:y+2, x-1:x+2]

                if r[y,x] == np.max(patch):
                    keypoints.append((x,y))

    return keypoints

def patch_descriptor(magnitude, orientation, x, y, k=16, bins=8):
    half = k // 2
    h, w = magnitude.shape

    if x-half < 0 or y-half < 0 or x+half >= w or y+half >= h:
        return None
    
    patchmag = magnitude[y-half:y+half, x-half:x+half]
    patchor = orientation[y-half:y+half, x-half:x+half]

    hist = np.zeros(bins)

    binw = 2*np.pi/bins

    for i in range(k):
        for j in range(k):
            angle = patchor[i,j]
            angle = angle % (2*np.pi)
            mag = patchmag[i,j]

            binidx = int(angle//binw) % bins
            hist[binidx] += mag

    norm = np.linalg.norm(hist)
    if norm > 0:
        hist = hist/norm
    
    return hist 

def compute_gradient_descr(gray):
    gx, gy, magnitude, orientation = compute_gradients(gray)
    r = harris_detector(gray)
    keypoints = harris_keypoints(r)
    descriptors = []

    for(x,y) in keypoints:
        descr = patch_descriptor(magnitude, orientation, x, y)

        if descr is not None:
            descriptors.append(descr)

    if len(descriptors) == 0:
        return np.zeros(8)
        
    descriptors = np.array(descriptors)

    return np.mean(descriptors, axis=0)

import cv2
import numpy as np


def compute_local_descr(tile, side, strip):

    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)

    sift = cv2.SIFT_create()

    keypoints, descriptors = sift.detectAndCompute(gray, None)

    if descriptors is None:
        return np.zeros(128)

    h, w = tile.shape[:2]

    tau_list = []

    for kp in keypoints:
        xj, yj = kp.pt

        if side in ["top", "bottom"]:
            tau = yj / (h - 1)
        else:
            tau = xj / (w - 1)

        tau_list.append(tau)

    descriptors = np.array(descriptors)

    floc = np.mean(descriptors, axis=0)

    return floc
