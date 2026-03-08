import cv2
import numpy as np
# =========================
# 1) LOAD IMAGE
# =========================
def load_grayscale_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return img.astype(np.float64)
# =========================
# 2) EQ. (10): SHIFTED FOURIER TRANSFORM
# Paper:
# Gbar(u,v) = (1/MN) * sum_x sum_y (-1)^(x+y) g(x,y) exp(-j2pi(ux/M + vy/N))
#
# In practice:
# multiplying by (-1)^(x+y) before FFT is equivalent to centering
# =========================
def shifted_fourier_transform(img):
    M, N = img.shape

    # (-1)^(x+y)
    x = np.arange(M).reshape(-1, 1)
    y = np.arange(N).reshape(1, -1)
    shift_factor = (-1.0) ** (x + y)

    shifted_img = img * shift_factor

    # FFT with 1/(MN) normalization to match the paper more closely
    Gbar = np.fft.fft2(shifted_img) / (M * N)
    return Gbar


# =========================
# 3) EQ. (11): NORMALIZED MAGNITUDE SPECTRUM
# ns(u,v) = |Gbar(u,v)| / max |Gbar|
# =========================
def normalized_spectrum(Gbar, eps=1e-12):
    mag = np.abs(Gbar)
    ns = mag / (mag.max() + eps)
    return mag, ns
# =========================
# 4) EQ. (12): POLAR COORDINATES
# rho = sqrt((u/M)^2 + (v/N)^2)
# phi = angle from u-axis
#
# We use centered frequency coordinates so that origin is at the center.
# =========================
def compute_polar_grid(shape):
    M, N = shape

    u = np.arange(M) - M // 2
    v = np.arange(N) - N // 2
    U, V = np.meshgrid(u, v, indexing="ij")

    # Eq. (12)-style normalized rho, only for reporting/debug if needed
    rho_raw = np.sqrt((U / M) ** 2 + (V / N) ** 2)

    # pixel-radius rho for partitioning and thresholding
    rho_partition = np.sqrt(U**2 + V**2)
    rho_partition = np.maximum(rho_partition, 1.0)

    phi = np.mod(np.arctan2(V, U), np.pi)

    return U, V, rho_raw, rho_partition, phi

def triangular_membership(x, nodes):
    x = np.asarray(x, dtype=np.float64)
    nodes = np.asarray(nodes, dtype=np.float64)

    K = len(nodes)
    P = len(x)
    mu = np.zeros((K, P), dtype=np.float64)

    for k in range(K):
        c = nodes[k]

        if k == 0:
            right = nodes[k + 1]
            vals = np.where(
                x <= c,
                1.0,
                np.maximum(0.0, (right - x) / (right - c + 1e-12))
            )

        elif k == K - 1:
            left = nodes[k - 1]
            vals = np.where(
                x >= c,
                1.0,
                np.maximum(0.0, (x - left) / (c - left + 1e-12))
            )

        else:
            left = nodes[k - 1]
            right = nodes[k + 1]

            vals = np.zeros_like(x, dtype=np.float64)
            rising = (x >= left) & (x <= c)
            falling = (x >= c) & (x <= right)

            vals[rising] = (x[rising] - left) / (c - left + 1e-12)
            vals[falling] = (right - x[falling]) / (right - c + 1e-12)

        mu[k] = np.clip(vals, 0.0, 1.0)

    s = mu.sum(axis=0, keepdims=True)
    valid = s > 1e-12
    mu[:, valid[0]] /= s[:, valid[0]]

    return mu


def make_paper_nodes(rho_part_vals):
    """
    Paper-faithful node construction for the modified F-transform domain.
    rho_part_vals should live on [1, max(rho)].
    """
    rho_max = float(np.max(rho_part_vals))

    max_i = int(np.floor(np.log2(rho_max)))
    rho_nodes = 2.0 ** np.arange(0, max_i + 1, dtype=np.float64)

    if rho_nodes[-1] < rho_max:
        rho_nodes = np.append(rho_nodes, rho_max)

    phi_nodes = np.deg2rad(10.0 * np.arange(0, 19, dtype=np.float64))
    return rho_nodes, phi_nodes


def f_transform_polar(ns, rho_partition, phi):
    M, N = ns.shape

    ns_flat = ns.ravel()
    rho_flat = rho_partition.ravel()
    phi_flat = phi.ravel()

    center_idx = (M // 2) * N + (N // 2)

    keep = np.ones(ns_flat.shape[0], dtype=bool)
    keep[center_idx] = False

    ns_vals = ns_flat[keep]
    rho_vals = rho_flat[keep]
    phi_vals = phi_flat[keep]

    rho_nodes, phi_nodes = make_paper_nodes(rho_vals)

    A = triangular_membership(rho_vals, rho_nodes)
    B = triangular_membership(phi_vals, phi_nodes)

    nrho = len(rho_nodes)
    nphi = len(phi_nodes)

    NS = np.zeros((nrho, nphi), dtype=np.float64)

    for k in range(nrho):
        for l in range(nphi):
            w = A[k] * B[l]
            denom = np.sum(w)
            if denom > 1e-12:
                NS[k, l] = np.sum(ns_vals * w) / denom

    A_all = triangular_membership(rho_flat, rho_nodes)
    B_all = triangular_membership(phi_flat, phi_nodes)

    ns_hat_flat = np.zeros_like(ns_flat)

    for idx in range(ns_flat.size):
        val = 0.0
        for k in range(nrho):
            for l in range(nphi):
                val += NS[k, l] * A_all[k, idx] * B_all[l, idx]
        ns_hat_flat[idx] = val

    ns_hat = ns_hat_flat.reshape(M, N)
    ns_hat[M // 2, N // 2] = ns[M // 2, N // 2]

    return NS, ns_hat, rho_nodes, phi_nodes
def compute_chi(rho_partition, epsilon=0.08, power=10):
    rho_max = np.max(rho_partition)
    term = ((rho_partition - rho_max) ** power) / (
        2.0 * ((rho_max - 1.0) ** power) + 1e-12
    )
    chi = np.maximum(epsilon, term)
    return chi

def compute_cf_map(ns, ns_hat, chi, eps=1e-12):
    ratio = ns_hat / (ns + eps)
    cf_map = ratio < chi

    M, N = ns.shape
    cf_map[M // 2, N // 2] = False

    return ratio, cf_map


def build_noisemap_from_cf(cf_map):
    M, N = cf_map.shape
    noisemap = np.zeros_like(cf_map, dtype=bool)

    coords = np.argwhere(cf_map)
    for u, v in coords:
        rows = [(u - 1) % M, u % M, (u + 1) % M]
        cols = [(v - 1) % N, v % N, (v + 1) % N]

        noisemap[rows, :] = True
        noisemap[:, cols] = True

    return noisemap


def compute_ncoef(ns, ns_hat, noisemap, theta1=0.5, theta2=9e-4, eps=1e-12):
    ratio = ns_hat / (ns + eps)
    std = np.abs(ns - ns_hat)

    Ncoef = np.ones_like(ns, dtype=np.float64)
    cond = noisemap & (std > theta1) & (ratio < theta2)
    Ncoef[cond] = ratio[cond]

    return std, ratio, Ncoef, cond# =========================
# 11) EQ. (19): GAUSSIAN-SMOOTHED FT MASK
# FTmask(u,v) = min(Ncoef(u,v), gaussian_convolution(Ncoef))
# =========================
def gaussian_kernel(ksize=9, sigma=2.0):
    ax = np.arange(-(ksize // 2), ksize // 2 + 1)
    X, Y = np.meshgrid(ax, ax)
    hg = np.exp(-(X**2 + Y**2) / (2.0 * sigma**2))
    ga = hg / np.sum(hg)
    return ga


def gaussian_smoothed_mask(Ncoef, ksize=9, sigma=2.0):
    kernel = gaussian_kernel(ksize=ksize, sigma=sigma)
    spc = cv2.filter2D(Ncoef, -1, kernel, borderType=cv2.BORDER_WRAP)
    FTmask = np.minimum(Ncoef, spc)
    return spc, FTmask


# =========================
# 12) EQ. (20): FILTERED SPECTRUM AND RESTORED IMAGE
# F_hat = Gbar * FTmask
# inverse shifted transform
# =========================
def restore_from_filtered_spectrum(F_filtered):
    M, N = F_filtered.shape

    shifted_back = np.fft.ifft2(F_filtered * (M * N)).real

    x = np.arange(M).reshape(-1, 1)
    y = np.arange(N).reshape(1, -1)
    shift_factor = (-1.0) ** (x + y)

    restored = shifted_back * shift_factor
    restored = np.clip(restored, 0, 255)
    return restored


# =========================
# 13) TRACE ONE COORDINATE STEP BY STEP
# This is the part you wanted most: show actual values
# =========================
def trace_frequency_point(u, v, Gbar, mag, ns, rho, phi, ns_hat, chi, cf_map, noisemap, std, ratio, Ncoef, FTmask):
    print(f"\n--- TRACE AT (u={u}, v={v}) ---")
    print(f"Gbar(u,v)        = {Gbar[u, v]}")
    print(f"Real part R      = {Gbar[u, v].real}")
    print(f"Imag part I      = {Gbar[u, v].imag}")
    print(f"|Gbar(u,v)|      = {mag[u, v]}")
    print(f"ns(u,v)          = {ns[u, v]}")
    print(f"rho(u,v)         = {rho[u, v]}")
    print(f"phi(u,v)         = {phi[u, v]}")
    print(f"ns_hat(u,v)      = {ns_hat[u, v]}")
    print(f"ratio            = ns_hat/ns = {ratio[u, v]}")
    print(f"chi(u,v)         = {chi[u, v]}")
    print(f"CF(u,v)          = {int(cf_map[u, v])}")
    print(f"NOISEMAP(u,v)    = {int(noisemap[u, v])}")
    print(f"STD(u,v)         = {std[u, v]}")
    print(f"Ncoef(u,v)       = {Ncoef[u, v]}")
    print(f"FTmask(u,v)      = {FTmask[u, v]}")


# =========================
# 14) FULL PIPELINE
# =========================
def run_fuzzy_periodic_noise_pipeline(
    image_path,
    epsilon=0.08,
    power=10,
    theta1=0.5,
    theta2=9e-4,
    gauss_ksize=9,
    gauss_sigma=2.0,
):
    img = load_grayscale_image(image_path)
    M, N = img.shape
    print("Input image shape:", img.shape)

    # Eq. (10)
    Gbar = shifted_fourier_transform(img)

    # Eq. (11)
    mag, ns = normalized_spectrum(Gbar)
    log_mag = np.log1p(mag)
    log_mag_vis = log_mag / log_mag.max() * 255.0
    cv2.imwrite("spectrum_log.png", log_mag_vis.astype(np.uint8))
    # Eq. (12)
    U, V, rho_raw, rho_partition, phi = compute_polar_grid(img.shape)
    NS, ns_hat, rho_nodes, phi_nodes = f_transform_polar(ns, rho_partition, phi)
    chi = compute_chi(rho_partition, epsilon=epsilon, power=power)
    ratio, cf_map = compute_cf_map(ns, ns_hat, chi)
    noisemap = build_noisemap_from_cf(cf_map)
    std, ratio, Ncoef, cond = compute_ncoef(ns, ns_hat, noisemap, theta1=theta1, theta2=theta2)   
    # Eq. (19)
    spc, FTmask = gaussian_smoothed_mask(Ncoef, ksize=gauss_ksize, sigma=gauss_sigma)

    # Eq. (20)
    F_filtered = Gbar * FTmask
    restored = restore_from_filtered_spectrum(F_filtered)
    F_std = np.fft.fftshift(np.fft.fft2(img)) / (img.shape[0] * img.shape[1])
    mag_std = np.abs(F_std)
    diff = np.abs(mag - mag_std)
    print("mag diff min/max:", diff.min(), diff.max())
    print("mag diff mean:", diff.mean())
    print("rho node count:", len(rho_nodes))
    print("phi node count:", len(phi_nodes))
    print("mean |ns - ns_hat|:", np.mean(np.abs(ns - ns_hat)))
    print("chi min/max:", chi.min(), chi.max())
    print("ratio min/max:", ratio.min(), ratio.max())
    print("CF count:", np.sum(cf_map))
    print("STD min/max:", std.min(), std.max())
    print("NOISEMAP count:", np.sum(noisemap))
    print("STD > theta1 count:", np.sum(std > theta1))
    print("ratio < theta2 count:", np.sum(ratio < theta2))
    print("all 3 conditions count:", np.sum(cond))
    print("Restored image shape:", restored.shape)
    print("CF count:", np.sum(cf_map))
    print("NOISEMAP count:", np.sum(noisemap))
    print("min ratio in NOISEMAP:", ratio[noisemap].min())
    print("10 smallest ratios in NOISEMAP:", np.sort(ratio[noisemap])[:10])
    print("10 largest STD in NOISEMAP:", np.sort(std[noisemap])[-10:])
    print("rho_nodes:", rho_nodes)
    print("phi_nodes (deg):", np.rad2deg(phi_nodes))
    coords = np.argwhere(cond)

    print("Selected coefficient count:", len(coords))
    for i, (u, v) in enumerate(coords):
        print(f"\n#{i} ({u},{v})")
        print("ns     =", ns[u, v])
        print("ns_hat =", ns_hat[u, v])
        print("ratio  =", ratio[u, v])
        print("std    =", std[u, v])
        print("chi    =", chi[u, v])
        print("Ncoef  =", Ncoef[u, v])
    print("Ncoef min/max:", Ncoef.min(), Ncoef.max())
    print("FTmask min/max:", FTmask.min(), FTmask.max())
    results = {
        "img": img,
        "Gbar": Gbar,
        "mag": mag,
        "ns": ns,
        "U": U,
        "V": V,
        "rho": rho_raw,
        "rho_partition": rho_partition,
        "phi": phi,
        "NS": NS,
        "ns_hat": ns_hat,
        "rho_nodes": rho_nodes,
        "phi_nodes": phi_nodes,
        "chi": chi,
        "ratio": ratio,
        "cf_map": cf_map,
        "noisemap": noisemap,
        "std": std,
        "Ncoef": Ncoef,
        "spc": spc,
        "FTmask": FTmask,
        "F_filtered": F_filtered,
        "restored": restored,
    }

    return results


# =========================
# 15) EXAMPLE USAGE
# =========================
if __name__ == "__main__":
    image_path = "D:\Important documents\Mahnoor_Evaluation_Tasks\Periodic_Noise _Task\Test Data\image2.jpg"   # <-- change this

    results = run_fuzzy_periodic_noise_pipeline(
        image_path=image_path,
        epsilon=0.08,
        power=10,
        theta1=0.05,
        theta2=0.02,
        gauss_ksize=9,
        gauss_sigma=2.0,
    )
    
    # Example trace points:
    # center
    M, N = results["img"].shape
    trace_frequency_point(
        M // 2,
        N // 2,
        results["Gbar"],
        results["mag"],
        results["ns"],
        results["rho"],
        results["phi"],
        results["ns_hat"],
        results["chi"],
        results["cf_map"],
        results["noisemap"],
        results["std"],
        results["ratio"],
        results["Ncoef"],
        results["FTmask"],
    )

    # another example point
    trace_frequency_point(
        M // 2 + 20,
        N // 2 + 30,
        results["Gbar"],
        results["mag"],
        results["ns"],
        results["rho"],
        results["phi"],
        results["ns_hat"],
        results["chi"],
        results["cf_map"],
        results["noisemap"],
        results["std"],
        results["ratio"],
        results["Ncoef"],
        results["FTmask"],
    )

    # Save restored image if needed
    cv2.imwrite("restored.png", results["restored"].astype(np.uint8))
