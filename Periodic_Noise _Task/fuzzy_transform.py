import cv2
import numpy as np

def preprocessing_magnitude_normalization(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    img_gray = img.astype(np.float64)

    # Shifted FFT so DC is at the center
    F = np.fft.fftshift(np.fft.fft2(img_gray))
    magnitude = np.abs(F)

    max_val = np.max(magnitude)
    ns = magnitude / max_val if max_val > 0 else np.zeros_like(magnitude)

    return img_gray, F, magnitude, ns


def triangular_membership(x, nodes, idx):
    center = nodes[idx]
    left = nodes[idx - 1] if idx > 0 else center
    right = nodes[idx + 1] if idx < len(nodes) - 1 else center

    if x == center:
        return 1.0
    if x < left or x > right:
        return 0.0
    if x < center:
        if center == left:
            return 0.0
        return (x - left) / (center - left)
    else:
        if right == center:
            return 0.0
        return (right - x) / (right - center)


def find_polar_coord(ns):
    """
    Returns:
        rho      : normalized rho for threshold function
        rho_pix  : pixel-distance rho for F-transform partitioning
        phi      : angle in [0, pi)
    """
    M, N = ns.shape

    # Use integer-centered shifted coordinates
    u = np.arange(M)[:, None] - (M // 2)
    v = np.arange(N)[None, :] - (N // 2)

    # Paper Eq. (12)-style normalized rho
    rho = np.sqrt((u / M) ** 2 + (v / N) ** 2)

    # Pixel radius for paper-style non-uniform partition nodes
    rho_pix = np.sqrt(u**2 + v**2)

    # Angle
    phi = np.mod(np.arctan2(v, u), np.pi)

    return rho, rho_pix, phi


def scale_rho_for_threshold(rho, out_max=100.0):
    """
    Rescale rho to [1, out_max] so Eq. (15) is numerically well-defined.
    """
    rho_min = np.min(rho)
    rho_max = np.max(rho)

    if rho_max - rho_min < 1e-12:
        return np.ones_like(rho, dtype=np.float64)

    rho_scaled = 1.0 + (rho - rho_min) * (out_max - 1.0) / (rho_max - rho_min)
    return rho_scaled


def build_paper_nodes(rho_pix):
    """
    Paper-style nodes:
    - rho nodes: {2^i}
    - phi nodes: 0,10,20,...,180 degrees
    """
    rho_max = np.max(rho_pix)

    rho_nodes = []
    val = 1.0
    while val <= rho_max:
        rho_nodes.append(val)
        val *= 2.0

    # Ensure at least 2 nodes
    if len(rho_nodes) < 2:
        rho_nodes = [1.0, max(2.0, rho_max)]

    rho_nodes = np.array(rho_nodes, dtype=np.float64)

    phi_nodes_deg = np.arange(0, 181, 10, dtype=np.float64)
    phi_nodes = np.deg2rad(phi_nodes_deg)

    return rho_nodes, phi_nodes


def build_membership_matrices(rho_pix, phi):
    """
    Precompute A_k(rho_pix) and B_l(phi) for all pixels.
    """
    rho_flat = rho_pix.ravel()
    phi_flat = phi.ravel()

    rho_nodes, phi_nodes = build_paper_nodes(rho_pix)
    n = len(rho_nodes)
    m = len(phi_nodes)

    A = np.zeros((rho_flat.size, n), dtype=np.float64)
    B = np.zeros((phi_flat.size, m), dtype=np.float64)

    for p in range(rho_flat.size):
        for k in range(n):
            A[p, k] = triangular_membership(rho_flat[p], rho_nodes, k)
        for l in range(m):
            B[p, l] = triangular_membership(phi_flat[p], phi_nodes, l)

    return A, B, rho_nodes, phi_nodes


def direct_f_transform(ns, rho_pix, phi, exclude_dc=True):
    """
    Equation (13)
    """
    M, N = ns.shape
    ns_flat = ns.ravel()

    A, B, rho_nodes, phi_nodes = build_membership_matrices(rho_pix, phi)

    n = len(rho_nodes)
    m = len(phi_nodes)

    # Exclude DC coefficient at the center of shifted spectrum
    valid_mask = np.ones(M * N, dtype=np.float64)
    if exclude_dc:
        center_idx = (M // 2) * N + (N // 2)
        valid_mask[center_idx] = 0.0

    NS = np.zeros((n, m), dtype=np.float64)

    for k in range(n):
        for l in range(m):
            w = A[:, k] * B[:, l]
            w = w * valid_mask

            denom = np.sum(w)
            if denom > 0:
                NS[k, l] = np.sum(ns_flat * w) / denom
            else:
                NS[k, l] = 0.0

    return NS, rho_nodes, phi_nodes, A, B


def inverse_f_transform(NS, A, B, out_shape):
    """
    Equation (14)
    """
    P = A.shape[0]
    n, m = NS.shape

    ns_hat_flat = np.zeros(P, dtype=np.float64)

    for k in range(n):
        for l in range(m):
            ns_hat_flat += NS[k, l] * (A[:, k] * B[:, l])

    return ns_hat_flat.reshape(out_shape)


def compute_chi(rho_scaled, power=10, eps=1e-6):
    """
    Equation (15)
    """
    rho_max = np.max(rho_scaled)

    denom = 2.0 * (rho_max - 1.0)
    if abs(denom) < eps:
        return np.full_like(rho_scaled, eps, dtype=np.float64)

    chi = ((rho_scaled - rho_max) / denom) ** power
    chi = np.maximum(eps, chi)
    return chi


def compute_cf(ns, ns_hat, chi, eps=1e-12):
    """
    Equation (15)
    CF(u,v) = 1 if ns_hat/ns < chi, else 0
    """
    ratio = ns_hat / np.maximum(ns, eps)
    CF = (ratio < chi).astype(np.uint8)

    print("chi min/max:", chi.min(), chi.max())
    print("ratio min/max:", ratio.min(), ratio.max())
    print("CF count:", np.count_nonzero(CF))

    return CF, ratio


def compute_noisemap(CF):
    """
    Equation (16): expand each detected point to its 3x3 neighborhood
    """
    M, N = CF.shape
    NOISEMAP = np.zeros_like(CF, dtype=np.uint8)

    coords = np.argwhere(CF == 1)
    for i, j in coords:
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                ni = i + di
                nj = j + dj
                if 0 <= ni < M and 0 <= nj < N:
                    NOISEMAP[ni, nj] = 1

    return NOISEMAP


def compute_std(ns, ns_hat):
    """
    Equation (18)
    """
    return np.sqrt((ns - ns_hat) ** 2)


def compute_ncoef(ns, ns_hat, NOISEMAP, theta1=0.5, theta2=9e-4, eps=1e-12):
    ratio = ns_hat / np.maximum(ns, eps)
    STD = compute_std(ns, ns_hat)

    Ncoef = np.ones_like(ns, dtype=np.float64)

    cond_noise = (NOISEMAP == 1)
    cond_std = (STD > theta1)
    cond_ratio = (ratio < theta2)

    print("STD min/max:", STD.min(), STD.max())
    print("ratio min/max in compute_ncoef:", ratio.min(), ratio.max())
    print("NOISEMAP count:", np.count_nonzero(cond_noise))
    print("STD > theta1 count:", np.count_nonzero(cond_std))
    print("ratio < theta2 count:", np.count_nonzero(cond_ratio))
    print("all 3 conditions count:", np.count_nonzero(cond_noise & cond_std & cond_ratio))

    mask = cond_noise & cond_std & cond_ratio
    Ncoef[mask] = ratio[mask]
    mask_noise = NOISEMAP
    mask_std = STD > theta1
    mask_ratio = ratio < theta2

    print("noise only:", np.count_nonzero(mask_noise))
    print("std only:", np.count_nonzero(mask_std))
    print("ratio only:", np.count_nonzero(mask_ratio))
    print("noise & std:", np.count_nonzero(mask_noise & mask_std))
    print("noise & ratio:", np.count_nonzero(mask_noise & mask_ratio))
    print("std & ratio:", np.count_nonzero(mask_std & mask_ratio))
    print("noise & std & ratio:", np.count_nonzero(mask_noise & mask_std & mask_ratio))
    return Ncoef, STD, ratio
    
def gaussian_kernel(ksize=5, sigma=0.08):
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")

    ax = np.arange(-(ksize // 2), ksize // 2 + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)

    hg = np.exp(-((xx**2 + yy**2) / (2.0 * sigma**2)))
    kernel_sum = np.sum(hg)

    if not np.isfinite(kernel_sum) or kernel_sum == 0:
        raise ValueError(f"Invalid Gaussian kernel sum: {kernel_sum}")

    return hg / kernel_sum


def compute_ftmask(Ncoef, ksize=5, sigma=0.08):
    """
    Equation (19)
    FTmask(u,v) = min(Ncoef(u,v), GaussianConvolution(Ncoef))
    """
    Ga = gaussian_kernel(ksize=ksize, sigma=sigma)

    smoothed = cv2.filter2D(
        Ncoef.astype(np.float64),
        -1,
        Ga,
        borderType=cv2.BORDER_REFLECT
    )

    FTmask = np.minimum(Ncoef, smoothed)
    return FTmask, smoothed, Ga


def restore_image(F, FTmask):
    """
    Equation (20)
    """
    FTmask = np.nan_to_num(FTmask, nan=1.0, posinf=1.0, neginf=1.0)

    F_tilde = F * FTmask
    restored = np.fft.ifft2(np.fft.ifftshift(F_tilde))
    restored = np.real(restored)
    restored = np.clip(restored, 0, 255)

    return restored.astype(np.uint8), F_tilde


def ftbpnr(
    image_path,
    power=10,
    theta1=0.5,
    theta2=9e-4,
    gauss_ksize=5,
    gauss_sigma=0.08
):
    img_gray, F, magnitude, ns = preprocessing_magnitude_normalization(image_path)

    # rho for thresholding, rho_pix for fuzzy partitioning
    rho, rho_pix, phi = find_polar_coord(ns)
    rho_scaled = scale_rho_for_threshold(rho, out_max=100.0)

    NS, rho_nodes, phi_nodes, A, B = direct_f_transform(
        ns, rho_pix, phi, exclude_dc=True
    )

    ns_hat = inverse_f_transform(NS, A, B, ns.shape)

    print("NS shape:", NS.shape)
    print("rho node count:", len(rho_nodes))
    print("phi node count:", len(phi_nodes))
    print("mean |ns - ns_hat|:", np.mean(np.abs(ns - ns_hat)))

    # Exclude DC from detection
    center_i, center_j = ns.shape[0] // 2, ns.shape[1] // 2
    ns_hat[center_i, center_j] = ns[center_i, center_j]

    chi = compute_chi(rho_scaled, power=power)
    CF, ratio_cf = compute_cf(ns, ns_hat, chi)
    CF[center_i, center_j] = 0

    NOISEMAP = compute_noisemap(CF)
    NOISEMAP[center_i, center_j] = 0

    Ncoef, STD, ratio = compute_ncoef(
        ns, ns_hat, NOISEMAP, theta1=theta1, theta2=theta2
    )

    FTmask, smoothed_ncoef, Ga = compute_ftmask(
        Ncoef, ksize=gauss_ksize, sigma=gauss_sigma
    )

    restored_img, F_tilde = restore_image(F, FTmask)

    return {
        "input_image": img_gray.astype(np.uint8),
        "F_shifted": F,
        "magnitude": magnitude,
        "ns": ns,
        "rho": rho,
        "rho_pix": rho_pix,
        "phi": phi,
        "rho_scaled": rho_scaled,
        "rho_nodes": rho_nodes,
        "phi_nodes": phi_nodes,
        "NS": NS,
        "ns_hat": ns_hat,
        "chi": chi,
        "CF": CF,
        "NOISEMAP": NOISEMAP,
        "STD": STD,
        "ratio": ratio,
        "Ncoef": Ncoef,
        "FTmask": FTmask,
        "F_tilde": F_tilde,
        "restored_image": restored_img,
        "gaussian_kernel": Ga,
        "smoothed_ncoef": smoothed_ncoef,
    }


if __name__ == "__main__":
    image_path = r"D:\Important documents\Mahnoor_Evaluation_Tasks\Periodic_Noise _Task\Test Data\image1.jpg"
    results = ftbpnr(
        image_path=image_path,
        power=10,
        theta1=0.001,
        theta2=9e-4,
        gauss_ksize=5,
        gauss_sigma=0.08
    )

    print("Input image shape:", results["input_image"].shape)
    print("Restored image shape:", results["restored_image"].shape)
    print("Ncoef min/max:", results["Ncoef"].min(), results["Ncoef"].max())
    print("FTmask min/max:", results["FTmask"].min(), results["FTmask"].max())

    # Displays
    cv2.imshow("Input Image", results["input_image"])

    mag_disp = np.log1p(results["magnitude"])
    mag_disp = cv2.normalize(mag_disp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imshow("Shifted Magnitude Spectrum", mag_disp)

    ns_disp = cv2.normalize(results["ns"], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imshow("Normalized Spectrum ns", ns_disp)

    ns_hat_disp = cv2.normalize(results["ns_hat"], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imshow("Inverse F-Transform ns_hat", ns_hat_disp)

    CF_disp = (results["CF"] * 255).astype(np.uint8)
    cv2.imshow("CF", CF_disp)

    NOISEMAP_disp = (results["NOISEMAP"] * 255).astype(np.uint8)
    cv2.imshow("NOISEMAP", NOISEMAP_disp)

    ncoef_disp = cv2.normalize(results["Ncoef"], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imshow("Ncoef", ncoef_disp)

    ftmask_disp = cv2.normalize(results["FTmask"], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imshow("FTmask", ftmask_disp)

    diff = cv2.absdiff(results["input_image"], results["restored_image"])
    print("Difference min/max:", diff.min(), diff.max())
    print("Difference mean:", diff.mean())
    cv2.imshow("Absolute Difference", diff)

    cv2.imshow("Restored Image", results["restored_image"])

    cv2.waitKey(0)
    cv2.destroyAllWindows()