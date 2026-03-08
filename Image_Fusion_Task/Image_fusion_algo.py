import cv2
import numpy as np 
import os

#Loading the images and looping through directory 
#base = r"D:\Important documents\Mahnoor_Evaluation_Tasks\Image_Fusion_Task\TestData"

#for d in os.listdir(base):
 #   folder = os.path.join(base, d)
  #  imgs = sorted([f for f in os.listdir(folder) if f.endswith(".bmp")])
#
 #   img1 = cv2.imread(os.path.join(folder, imgs[0]), cv2.IMREAD_GRAYSCALE)
  #  img2 = cv2.imread(os.path.join(folder, imgs[1]), cv2.IMREAD_GRAYSCALE)
#
 #   print(d, img1.shape, img2.shape)

# Step 1: Paper-style focus map
# Modified Laplacian + local weighting
# --------------------------------------------------
def gradient_map(img):
    img = img.astype(np.float64)

    # Pad by 1 so we can safely access up/down/left/right neighbors
    g = np.pad(img, ((1, 1), (1, 1)), mode='symmetric')

    # Center pixel
    c = g[1:-1, 1:-1]

    # Neighbor pixels
    up = g[:-2, 1:-1]
    dn = g[2:, 1:-1]
    lf = g[1:-1, :-2]
    rt = g[1:-1, 2:]

    # Modified Laplacian
    ml=np.abs(2*c - up - dn) + np.abs(2*c - lf - rt)

    # Local weighting kernel (3x3)
    H = np.array([
        [1 / (np.sqrt((i - 1) ** 2 + (j - 1) ** 2) + 1) for j in range(3)]
        for i in range(3)
    ], dtype=np.float64)

    # Weighted modified Laplacian
    wml = cv2.filter2D(ml, -1, H, borderType=cv2.BORDER_REFLECT)

    return wml
def gradient_mapping(img):
    img = img.astype(np.float64) #converting to floating point vals
    i = np.pad(img,((1,1),(1,1)), mode='symmetric') #padding symmetrically on the array
    c = i[1:-1, 1:-1]
    up = i[:-2, 1:-1]
    dn = i[2:, 1:-1]
    lf = i[1:-1, :-2]
    rt = i[1:-1, 2:]
    ml=np.abs(2*c-up-dn) + np.abs(2*c-lf-rt)
    




# --------------------------------------------------
# Step 2: Pad image to square power-of-2 size
# --------------------------------------------------
def pad_to_square_power2(img):
    h, w = img.shape
    s = max(h, w)

    p = 1
    while p < s:
        p *= 2

    out = np.zeros((p, p), dtype=img.dtype)
    out[:h, :w] = img

    return out, h, w


# --------------------------------------------------
# Step 3: Recursive quadtree decomposition
# --------------------------------------------------
def quadtree_decompose(gm1, gm2, x, y, size, blocks, real_h, real_w, min_size=2):
    # Ignore blocks fully outside the real image
    if x >= real_w or y >= real_h:
        return

    # Clip block to real image bounds
    x2 = min(x + size, real_w)
    y2 = min(y + size, real_h)

    b1 = gm1[y:y2, x:x2]
    b2 = gm2[y:y2, x:x2]

    if b1.size == 0 or b2.size == 0:
        return

    # Focus measures
    FM1 = np.sum(b1)
    FM2 = np.sum(b2)

    # MDFM = |FM1 - FM2|
    MDFM = abs(FM1 - FM2)

    # SMDG = sum(max - min) pixelwise
    SMDG = np.sum(np.maximum(b1, b2) - np.minimum(b1, b2))

    print(f"Block: x={x}, y={y}, size={size}, real=({x}:{x2}, {y}:{y2})")
    print(f"  FM1={FM1:.2f}, FM2={FM2:.2f}")
    print(f"  MDFM={MDFM:.2f}, SMDG={SMDG:.2f}, threshold={0.98 * SMDG:.2f}")

    # Stop if smallest block
    if size <= min_size:
        chosen = 1 if FM1 > FM2 else 2
        blocks.append((x, y, x2 - x, y2 - y, chosen))
        print(f"  STOP (min size), choose image {chosen}")
        return

    # Paper rule
    if MDFM >= 0.98 * SMDG:
        chosen = 1 if FM1 > FM2 else 2
        blocks.append((x, y, x2 - x, y2 - y, chosen))
        print(f"  STOP (clear focus), choose image {chosen}")
    else:
        print("  SPLIT")
        half = size // 2

        quadtree_decompose(gm1, gm2, x, y, half, blocks, real_h, real_w, min_size)
        quadtree_decompose(gm1, gm2, x + half, y, half, blocks, real_h, real_w, min_size)
        quadtree_decompose(gm1, gm2, x, y + half, half, blocks, real_h, real_w, min_size)
        quadtree_decompose(gm1, gm2, x + half, y + half, half, blocks, real_h, real_w, min_size)


# --------------------------------------------------
# Step 4: Build fused image from final blocks
# --------------------------------------------------
def fuse_from_blocks(img1, img2, blocks):
    fused = np.zeros_like(img1)

    for x, y, w, h, chosen in blocks:
        if chosen == 1:
            fused[y:y+h, x:x+w] = img1[y:y+h, x:x+w]
        else:
            fused[y:y+h, x:x+w] = img2[y:y+h, x:x+w]

    return fused


# --------------------------------------------------
# Step 5: Run on one dataset
# --------------------------------------------------
def run_fusion(folder_path):
    bmp_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith(".bmp")])

    if len(bmp_files) < 2:
        print(f"Not enough bmp files in {folder_path}")
        return

    img1_path = os.path.join(folder_path, bmp_files[0])
    img2_path = os.path.join(folder_path, bmp_files[1])

    img1 = cv2.imread(img1_path, 0)
    img2 = cv2.imread(img2_path, 0)

    if img1 is None or img2 is None:
        print("Failed to load images")
        return

    print("Loaded:")
    print(bmp_files[0], img1.shape)
    print(bmp_files[1], img2.shape)

    # Keep original images for final fusion
    real_img1 = img1.copy()
    real_img2 = img2.copy()

    # Pad for quadtree
    img1_pad, h, w = pad_to_square_power2(img1)
    img2_pad, _, _ = pad_to_square_power2(img2)

    # Focus maps
    gm1 = gradient_map(img1_pad)
    gm2 = gradient_map(img2_pad)

    # Decompose
    blocks = []
    quadtree_decompose(gm1, gm2, 0, 0, img1_pad.shape[0], blocks, h, w, min_size=2)

    print("\nFinal blocks:")
    for b in blocks:
        print(b)

    # Fuse only real image area
    fused = fuse_from_blocks(real_img1, real_img2, blocks)

    return fused, blocks


# --------------------------------------------------
# Step 6: Example usage
# --------------------------------------------------
folder = r"D:\Important documents\Mahnoor_Evaluation_Tasks\Image_Fusion_Task\TestData\Data_balloon"

result = run_fusion(folder)

if result is not None:
    fused_img, blocks = result

    cv2.imshow("Fused Image", fused_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    cv2.imwrite("fused_result.bmp", fused_img)
    print("\nSaved fused_result.bmp")
