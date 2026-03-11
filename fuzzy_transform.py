import cv2
import numpy as np
import os

# load the grayscale img

def loadimg(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot load: {path}")
    return img.astype(np.float64)

# eq 10: origin-shifted fourier transform
#    G_bar(u,v) = (1/MN) Σ_x,y (-1)^(x+y) g(x,y) e^{-j2π(ux/M + vy/N)}

def shiftfft(img):  #eq 10 
    M, N = img.shape
    x = np.arange(M).reshape(-1, 1)
    y = np.arange(N).reshape(1, -1)
    shift = (-1.0) ** (x + y)
    return np.fft.fft2(img * shift) / (M * N)

def shiftifft(Gbar): #inv of eq 10 
    M, N = Gbar.shape
    x = np.arange(M).reshape(-1, 1)
    y = np.arange(N).reshape(1, -1)
    shift = (-1.0) ** (x + y)
    return np.clip(np.fft.ifft2(Gbar * (M * N)).real * shift, 0, 255)

# eq 11: normalized spectrum
#    ns(u,v) = |G_bar(u,v)| / max|G_bar|

def normspec(Gbar, eps=1e-15):
    mag = np.abs(Gbar)
    ns  = mag / (mag.max() + eps)
    return mag, ns

# eq 12: polar coordinates (centred at M//2, N//2)
#    rho_norm = sqrt((u/M)^2 + (v/N)^2)  – normalized 
#    rho_pix  = sqrt(u^2 + v^2)          – pixel dist
#    phi = angle in [0, π)

def polarcoord(shape):
    M, N = shape
    u = np.arange(M).reshape(-1, 1) - M // 2
    v = np.arange(N).reshape(1, -1) - N // 2
    rho_norm = np.sqrt((u / M) ** 2 + (v / N) ** 2)
    rho_pix  = np.maximum(np.sqrt(u ** 2 + v ** 2), 1.0)
    phi      = np.mod(np.arctan2(v, u), np.pi)
    return rho_norm, rho_pix, phi

def trimemship(x_flat, nodes):
    nodes = np.asarray(nodes, dtype=np.float64)
    K, P  = len(nodes), len(x_flat)
    A     = np.zeros((K, P), dtype=np.float64)
    x     = x_flat
    for k in range(K):
        c     = nodes[k]
        left  = nodes[k - 1] if k > 0     else c
        right = nodes[k + 1] if k < K - 1 else c

        # left of first node
        if k == 0:
            A[k, x <= c] = 1.0
        else:
            drise = c - left
            if drise > 1e-12:
                m = (x >= left) & (x <= c)
                A[k, m] = (x[m] - left) / drise

        # right of last node? 
        if k == K - 1:
            A[k, x >= c] = 1.0
        else:
            dfall = right - c
            if dfall > 1e-12:
                m = (x > c) & (x <= right)
                A[k, m] = (right - x[m]) / dfall

        A[k] = np.clip(A[k], 0.0, 1.0)

    return A

#    rho nodes = {1, 2, 4, …, 2^k} upto (rho_pix)
#    phi nodes =  0°, 10°, …, 180°

def makeftnodes(rho_pix_flat):
    rho_max   = float(np.max(rho_pix_flat))
    rho_nodes = []
    v = 1.0
    while v <= rho_max:
        rho_nodes.append(v)
        v *= 2.0
    if len(rho_nodes) < 2:
        rho_nodes = [1.0, max(2.0, rho_max)]
    rho_nodes = np.array(rho_nodes, dtype=np.float64)
    phi_nodes = np.deg2rad(np.arange(0, 181, 10, dtype=np.float64))
    return rho_nodes, phi_nodes

# direct + inverse f-transform 

def fptransfrm(ns, rho_pix, phi, exclude_dc=True):
    M, N     = ns.shape
    ns_flat  = ns.ravel()
    rho_flat = rho_pix.ravel()
    phi_flat = phi.ravel()
    rho_nodes, phi_nodes = makeftnodes(rho_flat)
    n_rho, n_phi         = len(rho_nodes), len(phi_nodes)
    A = trimemship(rho_flat, rho_nodes)  
    B = trimemship(phi_flat, phi_nodes)   
    valid = np.ones(M * N, dtype=np.float64)
    if exclude_dc:
        valid[(M // 2) * N + (N // 2)] = 0.0
    NS = np.zeros((n_rho, n_phi), dtype=np.float64)
    for k in range(n_rho):
        akv = A[k] * valid
        for l in range(n_phi):
            w     = akv * B[l]
            denom = w.sum()
            if denom > 1e-12:
                NS[k, l] = (ns_flat * w).sum() / denom
    ns_hat_flat = np.zeros(M * N, dtype=np.float64)
    for k in range(n_rho):
        for l in range(n_phi):
            if abs(NS[k, l]) > 1e-15:
                ns_hat_flat += NS[k, l] * (A[k] * B[l])
    ns_hat                     = ns_hat_flat.reshape(M, N)
    ns_hat[M // 2, N // 2]    = ns[M // 2, N // 2]   # protect DC
    return NS, ns_hat, rho_nodes, phi_nodes

# 8. eq 15: descending chi threshold + CF map

def compchi(rho_pix, epsilon=0.08, power=10):
    rho_max = float(np.max(rho_pix))
    denom = 2.0 * ((rho_max - 1.0) ** power)
    if abs(denom) < 1e-20:
        return np.full_like(rho_pix, epsilon, dtype=np.float64)
    chi= ((rho_pix - rho_max) ** power)/denom
    return np.maximum(epsilon, chi)

def compcf(ns, ns_hat, chi, eps=1e-15):
    ratio= ns_hat/(ns + eps)
    CF= (ratio<chi).astype(np.uint8)
    M, N = ns.shape
    CF[M//2, N//2] = 0
    return CF,ratio

#find noisemap 
def compnoisemap(CF):
    M, N = CF.shape
    NOISEMAP = np.zeros((M, N), dtype=np.uint8)
    coords = np.argwhere(CF == 1)
    for u, v in coords:
        for du in (-1, 0, 1):
            NOISEMAP[(u + du) % M, :] = 1
        for dv in (-1, 0, 1):
            NOISEMAP[:, (v + dv) % N] = 1
    NOISEMAP[M // 2, N // 2] = 0
    return NOISEMAP

# ncoef mask
#STD(u,v) = |ns(u,v) - ns_hat(u,v)|   eq 18
#paper thresholds are calibrated, compute adaptive thresholds
#pass explicit theta1/theta2 to override

def compncoef(ns, ns_hat, NOISEMAP, CF, theta1=None, theta2=None, eps=1e-15):
    ratio = ns_hat / (ns + eps)
    STD   = np.abs(ns - ns_hat)
    cf_mask = CF == 1
    if cf_mask.sum() == 0:
        Ncoef = np.ones_like(ns, dtype=np.float64)
        return Ncoef, STD, ratio, np.zeros_like(cf_mask)
    std_at_cf   = STD[cf_mask]
    ratio_at_cf = ratio[cf_mask]
    if theta1 is None:
        theta1 = float(np.percentile(std_at_cf, 10))
        theta1 = max(theta1, 1e-6)
    if theta2 is None:
        theta2 = float(np.percentile(ratio_at_cf, 90))
        theta2 = min(theta2, 0.99)
    Ncoef = np.ones_like(ns, dtype=np.float64)
    mask  = ((NOISEMAP == 1) & (STD > theta1) & (ratio < theta2))
    Ncoef[mask] = ratio[mask]
    return Ncoef, STD, ratio, mask, theta1, theta2

#FT notch filter
#SPC = Gaussian convolution of Ncoef (BORDER_WRAP)
# FTmask = min(Ncoef, SPC)

def compftmask(Ncoef, ksize=9, sigma=1.5):
    ax = np.arange(-(ksize // 2), ksize // 2 + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    hg     = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    Ga     = hg / hg.sum()
    SPC    = cv2.filter2D(Ncoef.astype(np.float64), -1, Ga,
                          borderType=cv2.BORDER_WRAP)
    FTmask = np.minimum(Ncoef, SPC)
    return FTmask, SPC

def restreimg(Gbar, FTmask):
    FTmask   = np.nan_to_num(FTmask, nan=1.0, posinf=1.0, neginf=0.0)
    F_hat    = Gbar * FTmask
    restored = shiftifft(F_hat)
    return restored.astype(np.uint8), F_hat

def savenorm(arr, path):
    arr = np.asarray(arr, dtype=np.float64)
    lo, hi = arr.min(), arr.max()
    if hi - lo > 1e-12:
        arr = (arr - lo) / (hi - lo)
    cv2.imwrite(path, (arr * 255).astype(np.uint8))

def save_debug_images(results, prefix=""):
    savenorm(np.log1p(results["magnitude"]),          f"{prefix}spec_log.png")
    savenorm(results["ns"],                            f"{prefix}ns.png")
    savenorm(results["ns_hat"],                        f"{prefix}ns_hat.png")
    savenorm(np.abs(results["ns"] - results["ns_hat"]),f"{prefix}std.png")
    savenorm(results["chi"],                            f"{prefix}chi.png")
    savenorm(results["ratio"],                          f"{prefix}ratio.png")
    savenorm(results["CF"].astype(float),               f"{prefix}CF.png")
    savenorm(results["NOISEMAP"].astype(float),         f"{prefix}noisemap.png")
    savenorm(results["Ncoef"],                          f"{prefix}ncoef.png")
    savenorm(results["FTmask"],                         f"{prefix}ftmask.png")
    cv2.imwrite(f"{prefix}restored.png", results["restored"])

def ftbpnr(
    image_path,
    epsilon    = 0.08,
    power      = 10,
    theta1     = None,   
    theta2     = None,   
    gauss_ksize= 9,
    gauss_sigma= 1.5,
    verbose    = True,
):
    img=loadimg(image_path)
    M,N=img.shape
    if verbose:
        print(f"  {os.path.basename(image_path)}  {M}×{N}")
    Gbar=shiftfft(img)                        # eq 10 
    magnitude,ns=normspec(Gbar)                # eq 11
    rho_norm,rho_pix,phi= polarcoord(img.shape)            # eq 12
    NS,ns_hat,rho_nodes,phi_nodes = fptransfrm(       # eq 13-14
        ns, rho_pix, phi, exclude_dc=True
    )
    if verbose:
        print(f"  rho nodes: {len(rho_nodes)}  phi nodes: {len(phi_nodes)}")
        print(f"  mean|ns-ns_hat|: {np.mean(np.abs(ns-ns_hat)):.6f}")
    chi       = compchi(rho_pix, epsilon=epsilon, power=power)  #eq 15
    CF, ratio = compcf(ns, ns_hat, chi)
    if verbose:
        print(f"  chi [{chi.min():.3f}, {chi.max():.3f}]  "
              f"ratio [{ratio.min():.4f}, {ratio.max():.4f}]  "
              f"CF count: {int(CF.sum())}")
    NOISEMAP = compnoisemap(CF)                             #eq 16
    if verbose:
        print(f"  NOISEMAP count: {int(NOISEMAP.sum())}")
    Ncoef, STD, ratio_n, noise_mask, t1, t2 = compncoef(   #eq 17-18
        ns, ns_hat, NOISEMAP, CF, theta1=theta1, theta2=theta2
    )
    if verbose:
        print(f"  theta1={t1:.6f}  theta2={t2:.6f}")
        print(f"Ncoef suppressed: {int(noise_mask.sum())}  "
              f"Ncoef min: {Ncoef.min():.6f}")
    FTmask, SPC = compftmask(Ncoef, ksize=gauss_ksize,     # eq 19
                                  sigma=gauss_sigma)
    if verbose:
        print(f" FTmask [{FTmask.min():.6f}, {FTmask.max():.6f}]")
    restored, F_hat = restreimg(Gbar, FTmask)              # eq 20 
    return dict(
        img = img.astype(np.uint8),Gbar= Gbar,
        magnitude  = magnitude,
        ns         = ns,
        rho_norm   = rho_norm,
        rho_pix    = rho_pix,
        phi        = phi,
        rho_nodes  = rho_nodes,
        phi_nodes  = phi_nodes,
        NS         = NS,
        ns_hat     = ns_hat,
        chi        = chi,
        ratio      = ratio,
        CF         = CF,
        NOISEMAP   = NOISEMAP,
        STD        = STD,
        Ncoef      = Ncoef,
        FTmask     = FTmask,
        SPC        = SPC,
        F_hat      = F_hat,
        restored   = restored,
        noise_mask = noise_mask,
        theta1_used= t1,
        theta2_used= t2,
    )

if __name__ == "__main__":
    DATA_DIR = r"D:\Important documents\Mahnoor_Evaluation_Tasks\Periodic_Noise _Task\Test Data"
    OUT_DIR  = r"D:\Important documents\Mahnoor_Evaluation_Tasks\Periodic_Noise _Task\output"
    os.makedirs(OUT_DIR, exist_ok=True)
    test_images = ["image1.jpg","image2.jpg","image3.png","image4.png","image5.png","image6.png","image7.png","image8.png"]
    for fname in test_images:
        img_path = os.path.join(DATA_DIR, fname)
        stem     = os.path.splitext(fname)[0]
        print(f"\n{'='*60}\nProcessing {fname}\n{'='*60}")
        try:
            results = ftbpnr(img_path, verbose=True)
            prefix  = os.path.join(OUT_DIR, f"{stem}_")
            save_debug_images(results, prefix=prefix)
            print(f"  → {prefix}restored.png")
        except Exception as exc:
            import traceback
            print(f"  ERROR: {exc}")
            traceback.print_exc()

    print("\nCheck the 'output' folder.")