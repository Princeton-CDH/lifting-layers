import marimo

__generated_with = "0.26.1"
app = marimo.App()

with app.setup:
    import io
    import os
    import sys
    import time
    from dataclasses import dataclass

    import marimo as mo
    import numpy as np
    import scipy.sparse
    from PIL import Image
    from scipy.ndimage import uniform_filter
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, Delaunay, QhullError
    from skimage import color as skcolor


@app.function
def closest_points_on_triangles(points, triangles):
    """Closest point on each triangle to each point.

    points: (N, 3); triangles: (T, 3, 3).  Returns (N, T, 3) closest points.
    Exact region-based closest-point-on-triangle computation, evaluated with
    numpy broadcasting.
    """
    p = np.asarray(points, dtype=float)[:, None, :]
    tri = np.asarray(triangles, dtype=float)[None]
    a, b, c = tri[:, :, 0], tri[:, :, 1], tri[:, :, 2]
    ab, ac = b - a, c - a
    ap = p - a
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    bp = p - b
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    cp = p - c
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v_in = vb / denom
        w_in = vc / denom
        interior = a + ab * v_in[..., None] + ac * w_in[..., None]
        t_ab = d1 / (d1 - d3)
        on_ab = a + ab * t_ab[..., None]
        t_ac = d2 / (d2 - d6)
        on_ac = a + ac * t_ac[..., None]
        t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        on_bc = b + (c - b) * t_bc[..., None]

    res = interior
    res = np.where(
        ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0))[..., None], on_bc, res
    )
    res = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None], on_ac, res)
    res = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None], on_ab, res)
    res = np.where(((d6 >= 0) & (d5 <= d6))[..., None], c + 0 * a, res)
    res = np.where(((d3 >= 0) & (d4 <= d3))[..., None], b + 0 * a, res)
    res = np.where(((d1 <= 0) & (d2 <= 0))[..., None], a + 0 * p, res)
    return res


@app.function
def nearest_point_on_surface(points, triangles, chunk=None):
    """For each point, the closest point over all triangles and its distance.

    Returns (closest (N, 3), distance (N,)).
    """
    points = np.asarray(points, dtype=float)
    triangles = np.asarray(triangles, dtype=float)
    n, t = len(points), len(triangles)
    if chunk is None:
        chunk = max(1, 2_000_000 // max(t, 1))
    closest = np.empty((n, 3))
    dist = np.empty(n)
    for s in range(0, n, chunk):
        pts = points[s : s + chunk]
        cand = closest_points_on_triangles(pts, triangles)  # (n, T, 3)
        d2 = ((cand - pts[:, None, :]) ** 2).sum(-1)
        d2 = np.where(np.isnan(d2), np.inf, d2)
        idx = d2.argmin(axis=1)
        rows = np.arange(len(pts))
        closest[s : s + chunk] = cand[rows, idx]
        dist[s : s + chunk] = np.sqrt(d2[rows, idx])
    return closest, dist


@app.function
def oriented_hull_faces(hull):
    """Faces of a scipy hull as indices into hull.vertices, counter-clockwise
    seen from outside.  Returns (vertices (V, 3), faces (F, 3))."""
    verts = hull.points[hull.vertices]
    remap = -np.ones(hull.points.shape[0], dtype=np.int64)
    remap[hull.vertices] = np.arange(len(hull.vertices))
    faces = remap[hull.simplices]
    p0, p1, p2 = (verts[faces[:, i]] for i in range(3))
    n = np.cross(p1 - p0, p2 - p0)
    flip = (hull.equations[:, :3] * n).sum(1) < 0
    faces[flip] = faces[flip][:, [1, 0, 2]]
    return verts, faces


@app.function
def tetra_volume(face, point):
    n = np.cross(face[1] - face[0], face[2] - face[0])
    return abs(np.dot(n, point - face[0])) / 6.0


@app.function
def collapse_candidates(verts, faces, cache):
    """For every edge, the best point replacing the edge's two vertices and
    the total volume added.  Returns list of (volume, v1, v2, point)."""
    nv = len(verts)
    vface = [[] for _ in range(nv)]
    for fi, f in enumerate(faces):
        for v in f:
            vface[v].append(fi)
    edges = set()
    for f in faces:
        for i in range(3):
            a, b = int(f[i]), int(f[(i + 1) % 3])
            edges.add((a, b) if a < b else (b, a))

    out = []
    for v1, v2 in sorted(edges):
        fidx = sorted(set(vface[v1]) | set(vface[v2]))
        tri = verts[faces[fidx]]  # (F, 3, 3)
        key = (len(fidx), frozenset(map(bytes, tri.reshape(len(fidx), 9))))
        if key in cache:
            res = cache[key]
        else:
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n = n / np.sqrt((n * n).sum(1))[:, None]
            b = (n * tri[:, 0]).sum(1)
            c = n.sum(0)
            # minimize c.x subject to n_i . x >= n_i . p0_i
            lp = linprog(c, A_ub=-n, b_ub=-b, bounds=(None, None), method="highs")
            if lp.status == 0:
                x = np.asarray(lp.x, dtype=float)
                vol = sum(tetra_volume(t, x) for t in tri)
                res = (vol, x)
            else:
                res = None
            cache[key] = res
        if res is not None:
            out.append((res[0], v1, v2, res[1]))
    return out


@app.function
def outside_rms_error(hull_vertices, colors, counts):
    """Weighted RMS distance from the given colors to the hull of
    ``hull_vertices`` (zero for colors inside)."""
    hull = ConvexHull(hull_vertices)
    de = Delaunay(hull_vertices)
    outside = de.find_simplex(colors, tol=1e-8) < 0
    if not outside.any():
        return 0.0
    _, dist = nearest_point_on_surface(colors[outside], hull.points[hull.simplices])
    return float((((dist**2) * counts[outside]).sum() / counts.sum()) ** 0.5)


@app.function
def auto_palette_rgbxy(img, rmse_tol=2.0 / 255.0, max_k=16):
    """Palette by progressive convex hull simplification.

    The convex hull of the pixel colors is simplified by repeatedly collapsing
    the edge whose replacement adds the least volume.  Once the hull has at
    most 10 vertices the reconstruction error (RMS distance of the colors,
    quantized to 8 levels, to the hull) is checked; when it exceeds
    ``rmse_tol`` the previous hull is returned.  The result is never larger
    than ``max_k`` vertices.

    Reference: J. Tan, J. Echevarria, Y. Gingold, "Efficient palette-based
    decomposition and recoloring of images via RGBXY-space geometry", ACM
    Transactions on Graphics (SIGGRAPH Asia) 37(6), 2018.

    img: (H, W, 3) float in [0, 1].  Returns (K, 3) float in [0, 1].
    """
    data = np.asarray(img, dtype=float).reshape(-1, 3)
    # The hull only depends on distinct colors.
    hull = ConvexHull(np.unique(data, axis=0))
    verts = hull.points[hull.vertices]

    quant = (((data * 255).round().astype(np.uint8) // 8) * 8 + 4) / 255.0
    uniq, counts = np.unique(quant, axis=0, return_counts=True)

    cache = {}
    for _ in range(5000):
        old_verts = verts
        _, faces = oriented_hull_faces(ConvexHull(verts))
        cands = collapse_candidates(verts, faces, cache)
        if cands:
            _, v1, v2, point = min(cands, key=lambda t: t[0])
            keep = np.ones(len(verts), dtype=bool)
            keep[[v1, v2]] = False
            new_pts = np.vstack([verts[keep], point])
            hull = ConvexHull(new_pts)
            verts = hull.points[hull.vertices]
        else:
            hull = ConvexHull(verts)

        n = len(verts)
        if n <= 10:
            err = outside_rms_error(verts.clip(0.0, 1.0), uniq, counts)
            if err > rmse_tol and len(old_verts) <= max_k:
                return old_verts.clip(0.0, 1.0)
        if n == len(old_verts) or n == 4:
            return verts.clip(0.0, 1.0)
    return verts.clip(0.0, 1.0)


@app.function
def delaunay_barycentric_sparse(vertices, points, chunk=200000):
    """Barycentric weights of ``points`` in the Delaunay triangulation of
    ``vertices`` as a sparse (N, V) matrix."""
    tri = Delaunay(vertices)
    d = vertices.shape[1]
    n = len(points)
    rows, cols, vals = [], [], []
    for s in range(0, n, chunk):
        targets = points[s : s + chunk]
        simplex = tri.find_simplex(targets, tol=1e-6)
        bad = simplex < 0
        if bad.any():
            # numerically outside: use the nearest-by-tolerance simplex
            simplex[bad] = tri.find_simplex(targets[bad], tol=1e-3)
            still = simplex < 0
            simplex[still] = 0
        X = tri.transform[simplex, :d]
        Y = targets - tri.transform[simplex, d]
        b = np.einsum("...jk,...k->...j", X, Y)
        bary = np.c_[b, 1 - b.sum(axis=1)]
        rows.append(np.repeat(np.arange(s, s + len(targets)), d + 1))
        cols.append(tri.simplices[simplex].ravel())
        vals.append(bary.ravel())
    return scipy.sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, len(vertices)),
    ).tocsr()


@app.function
def star_triangulation_weights(colors, palette):
    """RGB weights of each color with respect to the palette using a star
    triangulation of the palette hull around the palette color nearest black.
    Colors outside the palette hull are first projected onto its surface.

    colors: (N, 3); palette: (K, 3).  Returns (N, K) weights summing to 1.
    """
    order = np.argsort(np.abs(palette).sum(axis=-1), kind="stable")
    tp = palette[order]
    k = len(tp)
    pts = np.array(colors, dtype=float)

    hull = ConvexHull(tp)
    inside = Delaunay(tp).find_simplex(pts, tol=1e-8) >= 0
    if (~inside).any():
        closest, _ = nearest_point_on_surface(pts[~inside], hull.points[hull.simplices])
        pts[~inside] = closest

    unique_pts, inverse = np.unique(pts, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    m = len(unique_pts)
    weights = np.zeros((m, k))
    remaining = np.arange(m)
    tol = 1e-8

    v0 = tp[0]
    for f in hull.simplices:
        if (f == 0).any():
            continue
        i, j, k_ = sorted(int(x) for x in f)
        E = np.stack([tp[i] - v0, tp[j] - v0, tp[k_] - v0], axis=1)  # columns
        if abs(np.linalg.det(E)) < 1e-14:
            continue  # flat tetrahedron
        if len(remaining) == 0:
            break
        bary = np.linalg.solve(E, (unique_pts[remaining] - v0).T).T  # (R, 3)
        w0 = 1 - bary.sum(1)
        full = np.c_[w0, bary]
        ok = (full >= -tol).all(axis=1)
        sel = remaining[ok]
        if len(sel):
            weights[np.ix_(sel, [0, i, j, k_])] = full[ok]
            remaining = remaining[~ok]
    if len(remaining):
        # Numerical leftovers: assign to the tetrahedron where they are
        # "most inside" (least negative minimum coordinate).
        for idx in remaining:
            bestv, bestw, bestcols = -np.inf, None, None
            for f in hull.simplices:
                if (f == 0).any():
                    continue
                i, j, k_ = sorted(int(x) for x in f)
                E = np.stack([tp[i] - v0, tp[j] - v0, tp[k_] - v0], axis=1)
                if abs(np.linalg.det(E)) < 1e-14:
                    continue
                bb = np.linalg.solve(E, unique_pts[idx] - v0)
                full = np.r_[1 - bb.sum(), bb]
                if full.min() > bestv:
                    bestv, bestw, bestcols = full.min(), full, [0, i, j, k_]
            weights[idx, bestcols] = bestw

    out = np.zeros_like(weights)
    out[:, order] = weights
    return out[inverse]


@app.function
def decompose_rgbxy(img, palette):
    """Mixing weights of every pixel with respect to the palette (RGBXY
    method): a 5D convex hull of (R, G, B, x, y) gives a Delaunay-barycentric
    weighting of its vertices, and each vertex gets RGB weights from a star
    triangulation of the palette hull.

    Reference: J. Tan, J. Echevarria, Y. Gingold, "Efficient palette-based
    decomposition and recoloring of images via RGBXY-space geometry", ACM
    Transactions on Graphics (SIGGRAPH Asia) 37(6), 2018.

    img: (H, W, 3) float in [0, 1]; palette: (K, 3).
    Returns (H, W, K) float, non-negative, summing to 1 per pixel.
    """
    img = np.asarray(img, dtype=float)
    palette = np.asarray(palette, dtype=float)
    h, w = img.shape[:2]
    kk = len(palette)

    xs, ys = np.mgrid[0:h, 0:w]
    data = np.dstack((img, xs * 1.0 / h, ys * 1.0 / w)).reshape(-1, 5)
    hull = ConvexHull(data)
    hv = hull.vertices

    rgb_weights = star_triangulation_weights(data[hv, :3], palette)  # (V, K)
    vertex_weights = delaunay_barycentric_sparse(data[hv], data)  # (N, V)

    mix = vertex_weights.dot(rgb_weights).reshape(h, w, kk).clip(0, 1)
    mix /= mix.sum(axis=-1, keepdims=True)
    return mix


@app.cell
def _():
    mo.md(r"""
    # Lifting Layers

    Upload an image; every method below is run on it and the results are shown
    side by side.

    - **RGBXY**: Tan et al. 2018 RGBXY convex-hull palette and layer weights
      (automatic number of layers).
    - **FSCS** (Fast Soft Color Segmentation, Akimoto et al., CVPR 2020): the
      official pretrained 7-layer neural network, run on a K-means palette
      (K = 7) as in the authors' inference notebook. Official implementation by
      Preferred Networks
      ([pfnet-research/FSCS](https://github.com/pfnet-research/FSCS), MIT license,
      Copyright (c) 2020 Preferred Networks, Inc.); the numpy forward pass is a
      port of its inference code and the weights are converted from its released
      `mask_generator.pth` and `residue_predictor.pth`.
    """)


@app.cell
def _():
    upload = mo.ui.file(
        kind="area",
        label="Image",
        filetypes=[".jpg", ".jpeg", ".png", ".tif", ".tiff"],
    )
    weights_upload = mo.ui.file(
        kind="button",
        label="Load FSCS weights (.npz)",
        filetypes=[".npz"],
    )
    upload
    return upload, weights_upload


@app.cell
def _():
    # Images are downscaled to this long side before decomposition. In Pyodide
    # at 512 px the RGBXY method takes about 5 s and FSCS about 13 s; 1024 px
    # takes about 11 s and 49 s.
    LONG_SIDE = 512
    return (LONG_SIDE,)


@app.cell
def _(LONG_SIDE, upload):
    mo.stop(not upload.value, mo.md("*Upload an image to begin.*"))
    Image.MAX_IMAGE_PIXELS = None
    _im = Image.open(io.BytesIO(upload.contents())).convert("RGB")
    _s = min(1.0, LONG_SIDE / max(_im.size))  # never upscale
    _small = _im.resize(
        (max(1, round(_im.width * _s)), max(1, round(_im.height * _s))),
        Image.Resampling.LANCZOS,
    )
    img = np.asarray(_small, dtype=np.float32) / 255.0
    return (img,)


@app.class_definition
@dataclass
class LayerSet:
    """Soft layers: palette (K, 3), colors (K, H, W, 3), alphas (K, H, W).

    alphas sum to 1 over K at every pixel.
    """

    palette: np.ndarray
    colors: np.ndarray
    alphas: np.ndarray


@app.cell
def _():
    _BAND_BYTES = 48 * 1024 * 1024  # im2col scratch budget per matmul
    _BN_ORDER = ("bn1", "bn2", "bn3", "bnde1", "bnde2", "bnde3", "bn4")

    # --------------------------------------------------------------------------- palette
    def auto_palette_kmeans(img, k=7, seed=0, n_samples=20000):
        """Plain RGB K-means on a random pixel sample.

        img: (H,W,3) uint8 or float in [0,1].  Returns (k,3) float32 in [0,1].
        Ordering: sorted by BT.601 luma, DARKEST first (ties broken by R,G,B).  The FSCS
        inference notebook only uses K-means order (arbitrary; the training palettes are in
        no particular order -- sample palette is neither luma- nor hue-sorted), so the network
        is not known to depend on order; we sort only for determinism.
        """
        from sklearn.cluster import KMeans

        a = np.asarray(img)
        a = (
            a.astype(np.float32) / 255.0
            if a.dtype == np.uint8
            else a.astype(np.float32)
        )
        px = a.reshape(-1, 3)
        rng = np.random.RandomState(seed)
        if px.shape[0] > n_samples:
            px = px[rng.choice(px.shape[0], n_samples, replace=False)]
        km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(px)
        c = km.cluster_centers_.astype(np.float32)
        luma = c @ np.array([0.299, 0.587, 0.114], np.float32)
        order = np.lexsort((c[:, 2], c[:, 1], c[:, 0], luma))
        return np.clip(c[order], 0, 1)

    # --------------------------------------------------------------------------- weights
    def load_weights(path):
        """Load .npz written by convert_weights.py (float32 or float16 storage) -> dict of float32 arrays."""
        with np.load(path) as z:
            return {k: z[k].astype(np.float32) for k in z.files}

    # --------------------------------------------------------------------------- layers
    class _Rows:
        """Lazy NHWC row source: .shape and .rows(r0, r1) -> (r1-r0, W, C) float32."""

        def __init__(self, fn, shape):
            self.rows, self.shape = fn, shape

    def _as_rows(x):
        return x if isinstance(x, _Rows) else _Rows(lambda r0, r1: x[r0:r1], x.shape)

    def _conv3x3(x, w, b, stride, scale=None, shift=None, relu=True):
        """3x3 conv, pad 1, NHWC, via banded im2col + matmul. Optional fused ReLU then BN(scale,shift)
        (the net does conv -> relu -> bn).  w: (9*Cin, Cout)."""
        x = _as_rows(x)
        H, W, C = x.shape
        Ho, Wo = (H + stride - 1) // stride, (W + stride - 1) // stride
        Co = w.shape[1]
        out = np.empty((Ho, Wo, Co), np.float32)
        rows = max(1, _BAND_BYTES // (Wo * 9 * C * 4))
        for o0 in range(0, Ho, rows):
            o1 = min(Ho, o0 + rows)
            r0, r1 = stride * o0 - 1, stride * (o1 - 1) + 2  # input rows [r0, r1)
            slab = np.zeros((r1 - r0, W + 2, C), np.float32)
            s0, s1 = max(r0, 0), min(r1, H)
            slab[s0 - r0 : s1 - r0, 1 : W + 1] = x.rows(s0, s1)
            cols = np.empty((o1 - o0, Wo, 9 * C), np.float32)
            for ky in range(3):
                for kx in range(3):
                    j = (ky * 3 + kx) * C
                    cols[:, :, j : j + C] = slab[
                        ky : ky + stride * (o1 - o0 - 1) + 1 : stride,
                        kx : kx + stride * (Wo - 1) + 1 : stride,
                    ]
            y = cols.reshape(-1, 9 * C) @ w
            if b is not None:
                y += b
            if relu:
                np.maximum(y, 0, out=y)
            if scale is not None:
                y *= scale
                y += shift
            out[o0:o1] = y.reshape(o1 - o0, Wo, Co)
        return out

    # transposed conv k=3,s=2,p=1,output_padding=1 -> out size 2H. Output (2m+a): taps (ky, input offset)
    _DECONV_TAPS = {0: ((1, 0),), 1: ((0, 1), (2, 0))}

    def _deconv3x3_s2(x, w, scale, shift, m0=0, m1=None):
        """Sub-pixel decomposition of ConvTranspose2d(3, stride 2, pad 1, out_pad 1), then ReLU+BN.
        w: (3,3,Cin,Cout).  Computes output rows [2*m0, 2*m1) only (default: all)."""
        H, W, C = x.shape
        Co = w.shape[3]
        m1 = H if m1 is None else m1
        out = np.empty((2 * (m1 - m0), 2 * W, Co), np.float32)
        step = max(1, _BAND_BYTES // (W * 4 * C * 4))
        for a in (0, 1):
            for bb in (0, 1):
                taps = [
                    (ky, dy, kx, dx)
                    for ky, dy in _DECONV_TAPS[a]
                    for kx, dx in _DECONV_TAPS[bb]
                ]
                wm = np.concatenate(
                    [w[ky, kx] for ky, _, kx, _ in taps], axis=0
                )  # (T*Cin, Cout)
                for b0 in range(m0, m1, step):
                    b1 = min(m1, b0 + step)
                    slab = np.zeros(
                        (b1 - b0 + 1, W + 1, C), np.float32
                    )  # input rows b0..b1, zero beyond image
                    e = min(b1 + 1, H)
                    slab[: e - b0, :W] = x[b0:e]
                    cols = np.concatenate(
                        [slab[dy : dy + b1 - b0, dx : dx + W] for _, dy, _, dx in taps],
                        axis=2,
                    )
                    y = cols.reshape(-1, len(taps) * C) @ wm
                    np.maximum(y, 0, out=y)
                    y *= scale
                    y += shift
                    out[2 * (b0 - m0) + a : 2 * (b1 - m0) : 2, bb::2] = y.reshape(
                        b1 - b0, W, Co
                    )
        return out

    def _unet(p, prefix, target, extra_rows, extra_c, sigmoid):
        """Shared U-Net body. target (H,W,3); extra_rows(r0,r1) -> (r1-r0,W,extra_c) lazily (palette /
        layer pack), so the full-resolution input stack is never materialised.  The full-res tail
        (deconv3 -> concat -> conv4 -> conv5) is evaluated in row bands with halo to bound memory."""
        g = lambda n: p[f"{prefix}.{n}"]
        bn = lambda n: (g(n + ".scale"), g(n + ".shift"))
        H, W, _ = target.shape
        x = _Rows(
            lambda r0, r1: np.concatenate([target[r0:r1], extra_rows(r0, r1)], axis=2),
            (H, W, 3 + extra_c),
        )
        h1 = _conv3x3(x, g("conv1.w"), None, 2, *bn("bn1"))
        h2 = _conv3x3(h1, g("conv2.w"), None, 2, *bn("bn2"))
        h3 = _conv3x3(h2, g("conv3.w"), None, 2, *bn("bn3"))
        h4 = np.concatenate(
            [_deconv3x3_s2(h3, g("deconv1.w"), *bn("bnde1")), h2], axis=2
        )
        del h3, h2
        h5 = np.concatenate(
            [_deconv3x3_s2(h4, g("deconv2.w"), *bn("bnde2")), h1], axis=2
        )
        del h4, h1
        Co = g("conv5.w").shape[1]
        out = np.empty((H, W, Co), np.float32)
        # band of output rows [o0,o1), even bounds; needs h6 rows [o0-2,o1+2) -> h5 rows [(o0-2)/2,(o1+2)/2)
        band = max(2, (_BAND_BYTES // (W * (g("conv4.w").shape[0] // 9) * 4)) // 2 * 2)
        for o0 in range(0, H, band):
            o1 = min(H, o0 + band)
            y0, y1 = max(0, o0 - 2), min(H, o1 + 2)
            h6 = _deconv3x3_s2(h5, g("deconv3.w"), *bn("bnde3"), y0 // 2, y1 // 2)
            h6 = np.concatenate([h6, target[y0:y1]], axis=2)
            h7 = _conv3x3(h6, g("conv4.w"), g("conv4.b"), 1, *bn("bn4"))
            y = _conv3x3(h7, g("conv5.w"), g("conv5.b"), 1, relu=False)
            out[o0:o1] = y[o0 - y0 : o1 - y0]
        del h5
        if sigmoid:
            return 1.0 / (1.0 + np.exp(-out, out=out))
        return np.tanh(out, out=out)

    # --------------------------------------------------------------------------- guided filter
    def _box(a, r):
        """Sum over (2r+1)^2 window clipped at borders (== guided_filter_pytorch boxfilter)."""
        s = 2 * r + 1
        return uniform_filter(a, size=s, mode="constant", cval=0.0) * np.float32(s * s)

    def _guided_filter(guide, src, r=3, eps=1e-6):
        """guided_filter_pytorch.GuidedFilter(r, eps) for a 1-channel guide and 1-channel src (H,W)."""
        H, W = guide.shape
        n = _box(np.ones((H, W), np.float32), r)
        mean_x = _box(guide, r) / n
        mean_y = _box(src, r) / n
        cov_xy = _box(guide * src, r) / n - mean_x * mean_y
        var_x = _box(guide * guide, r) / n - mean_x * mean_x
        A = cov_xy / (var_x + eps)
        b = mean_y - A * mean_x
        return _box(A, r) / n * guide + _box(b, r) / n

    # --------------------------------------------------------------------------- main
    def fscs_forward(img, palette, weights, guided_filter=True, clip_alpha=False):
        """Full FSCS forward pass.

        img: (H,W,3) uint8 or float [0,1].  palette: (7,3) float [0,1].
        clip_alpha: the official pipeline's guided filter + renormalisation yields alphas outside [0,1]
        (observed down to ~-0.4 on ~7% of pixels).  Default False = faithful to the notebook.  True clips
        the OUTPUT alphas to [0,1] and renormalises (colors still computed from the unclipped alphas).
        Returns (alphas (H,W,7) float32 summing to 1, colors (H,W,7,3) float32 in [0,1]).
        H and W are cropped to multiples of 8 inside the net (as in the official notebook) and the
        outputs are returned at the ORIGINAL size: the 0-7 cropped bottom/right rows/cols are filled
        by edge replication of the cropped result (deviation: the notebook just outputs the cropped image).
        """
        a = np.asarray(img)
        a = (
            a.astype(np.float32) / 255.0
            if a.dtype == np.uint8
            else a.astype(np.float32)
        )
        H0, W0 = a.shape[:2]
        H, W = H0 - H0 % 8, W0 - W0 % 8
        if H == 0 or W == 0:
            raise ValueError("image must be at least 8x8")
        t = np.ascontiguousarray(a[:H, :W])
        pal = np.asarray(palette, np.float32).reshape(-1, 3)
        K = pal.shape[0]
        palvec = pal.reshape(1, 1, K * 3)

        alpha = _unet(
            weights,
            "mg",
            t,
            lambda r0, r1: np.broadcast_to(palvec, (r1 - r0, W, K * 3)),
            K * 3,
            True,
        )  # (H,W,K)
        alpha /= alpha.sum(axis=2, keepdims=True) + 1e-8
        if guided_filter:
            guide = t @ np.array([0.299, 0.587, 0.114], np.float32)
            for k in range(K):
                alpha[:, :, k] = _guided_filter(
                    guide, np.ascontiguousarray(alpha[:, :, k])
                )
            alpha /= alpha.sum(axis=2, keepdims=True) + 1e-8

        def mono_rows(
            r0, r1
        ):  # (rows,W,K,4): palette rgb + alpha, layer-major like the torch view()
            m = np.empty((r1 - r0, W, K, 4), np.float32)
            m[:, :, :, :3] = pal[None, None]
            m[:, :, :, 3] = alpha[r0:r1]
            return m.reshape(r1 - r0, W, K * 4)

        res = _unet(weights, "rp", t, mono_rows, K * 4, False)  # (H,W,K*3)
        res = res.reshape(H, W, K, 3)
        res -= res.mean(
            axis=(0, 1), keepdims=True
        )  # per-layer/channel zero-mean (as in net.py)
        res += pal[None, None]
        colors = np.clip(res, 0.0, 1.0, out=res)

        if clip_alpha:
            np.clip(alpha, 0.0, 1.0, out=alpha)
            alpha /= alpha.sum(axis=2, keepdims=True) + 1e-8

        if (H, W) != (H0, W0):
            pad = ((0, H0 - H), (0, W0 - W))
            alpha = np.pad(alpha, pad + ((0, 0),), mode="edge")
            colors = np.pad(colors, pad + ((0, 0), (0, 0)), mode="edge")
        return alpha, colors

    def fscs_forward_tiled(img, palette, weights, tile=512, overlap=64, **kw):
        """Memory-bounded variant: run fscs_forward on overlapping tiles and stitch the tile centres.
        NOT identical to the full-image result: the residue predictor subtracts a per-image spatial mean
        (net.py), which becomes a per-tile mean here, and image-border zero padding appears at tile edges
        (mitigated by `overlap`).  tile/overlap should be multiples of 8."""
        a = np.asarray(img)
        H, W = a.shape[:2]
        K = np.asarray(palette).reshape(-1, 3).shape[0]
        alphas = np.empty((H, W, K), np.float32)
        colors = np.empty((H, W, K, 3), np.float32)
        for y0 in range(0, H, tile):
            for x0 in range(0, W, tile):
                y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
                ya, xa = max(0, y0 - overlap), max(0, x0 - overlap)
                yb, xb = min(H, y1 + overlap), min(W, x1 + overlap)
                al, co = fscs_forward(a[ya:yb, xa:xb], palette, weights, **kw)
                alphas[y0:y1, x0:x1] = al[y0 - ya : y1 - ya, x0 - xa : x1 - xa]
                colors[y0:y1, x0:x1] = co[y0 - ya : y1 - ya, x0 - xa : x1 - xa]
        return alphas, colors

    return auto_palette_kmeans, fscs_forward, load_weights


@app.cell
def _(fscs_forward, load_weights, weights_upload):
    def rgbxy_layers(img):
        t0 = time.perf_counter()
        palette = auto_palette_rgbxy(img)
        t1 = time.perf_counter()
        alphas = np.moveaxis(decompose_rgbxy(img, palette), -1, 0)
        t2 = time.perf_counter()
        k = len(palette)
        colors = np.broadcast_to(
            palette.astype(np.float32)[:, None, None, :], (k, *alphas.shape[1:], 3)
        )
        return LayerSet(palette, colors, alphas), (t1 - t0, t2 - t1)

    def fscs_layers(img, palette, weights):
        t0 = time.perf_counter()
        alphas, colors = fscs_forward(img, palette, weights)
        t1 = time.perf_counter()
        return LayerSet(
            palette, np.moveaxis(colors, 2, 0), np.moveaxis(alphas, -1, 0)
        ), t1 - t0

    def merge_similar_layers(layers, max_delta_e=10.0):
        """Merge layers whose palette colours are nearly identical.

        FSCS always returns 7 layers; when the image has fewer distinct
        colours, K-means gives near-duplicate palette entries and the network
        splits their region arbitrarily. Two layers closer than ``max_delta_e``
        (CIE76 in Lab) are replaced by one layer with alpha a_i + a_j and
        per-pixel colour (a_i c_i + a_j c_j) / (a_i + a_j), so the
        reconstruction and the per-pixel alpha sums are unchanged. Repeats
        until no pair is closer than the threshold.

        Returns (merged LayerSet, number of layers merged away).
        """
        palette = [p for p in np.asarray(layers.palette, dtype=np.float64)]
        colors = [c for c in layers.colors]
        alphas = [a for a in layers.alphas]
        merged = 0
        while len(palette) > 1:
            lab = skcolor.rgb2lab(np.clip(np.array(palette), 0, 1)[None])[0]
            dist = np.sqrt(((lab[:, None] - lab[None]) ** 2).sum(-1))
            dist[np.tril_indices(len(palette))] = np.inf
            i, j = np.unravel_index(np.argmin(dist), dist.shape)
            if dist[i, j] >= max_delta_e:
                break
            a_sum = alphas[i] + alphas[j]
            safe = np.abs(a_sum) > 1e-6
            weighted = (
                alphas[i][..., None] * colors[i] + alphas[j][..., None] * colors[j]
            )
            mean_color = 0.5 * (colors[i] + colors[j])
            colors[i] = np.where(
                safe[..., None],
                weighted / np.where(safe, a_sum, 1.0)[..., None],
                mean_color,
            )
            mass_i, mass_j = np.abs(alphas[i]).sum(), np.abs(alphas[j]).sum()
            palette[i] = (palette[i] * mass_i + palette[j] * mass_j) / max(
                mass_i + mass_j, 1e-12
            )
            alphas[i] = a_sum
            for lst in (palette, colors, alphas):
                del lst[j]
            merged += 1
        return LayerSet(np.array(palette), np.array(colors), np.array(alphas)), merged

    return fscs_layers, merge_similar_layers, rgbxy_layers


@app.cell
def _():
    def compose(layers):
        """Reconstruction: layers blended over white paper."""
        a = layers.alphas
        out = (a[..., None] * layers.colors).sum(axis=0)
        return out + (1 - a.sum(axis=0))[..., None]

    def render_layers(layers):
        """Each layer alone on white paper, as a list of (H, W, 3) images."""
        return [
            a[..., None] * c + (1 - a[..., None])
            for a, c in zip(layers.alphas, layers.colors, strict=True)
        ]

    def mean_delta_e(img, recon):
        """Mean CIE76 delta E between two RGB images in [0, 1]."""
        lab1 = skcolor.rgb2lab(np.clip(img, 0, 1))
        lab2 = skcolor.rgb2lab(np.clip(recon, 0, 1))
        return float(np.sqrt(((lab1 - lab2) ** 2).sum(axis=-1)).mean())

    def to_pil(a):
        return Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8))

    def swatches(palette):
        return mo.hstack(
            [
                mo.Html(
                    f'<div style="width:48px;height:32px;border:1px solid #888;'
                    f'background:rgb({int(c[0] * 255)},{int(c[1] * 255)},{int(c[2] * 255)})">'
                    "</div>"
                )
                for c in np.clip(palette, 0, 1)
            ],
            justify="start",
        )

    def show_layers(layers, width=160):
        return mo.hstack(
            [mo.image(to_pil(r), width=width) for r in render_layers(layers)],
            wrap=True,
            justify="start",
        )

    return compose, mean_delta_e, show_layers, swatches, to_pil


@app.cell
async def _(load_weights, weights_upload):
    # FSCS weights: the copy shipped in public/ (read from disk locally, fetched
    # over HTTP in the browser). An uploaded .npz is only a fallback.
    weights = None
    weights_source = "none"
    try:
        if sys.platform == "emscripten":
            from pyodide.http import pyfetch

            _url = str(mo.notebook_location() / "public" / "fscs_weights_fp16.npz")
            _resp = await pyfetch(_url)
            if _resp.ok:
                weights = load_weights(io.BytesIO(await _resp.bytes()))
                weights_source = _url
        else:
            _path = os.environ.get("LIFTING_LAYERS_WEIGHTS") or str(
                mo.notebook_location() / "public" / "fscs_weights_fp16.npz"
            )
            if os.path.exists(_path):
                weights = load_weights(_path)
                weights_source = _path
        if weights is None and weights_upload.value:
            weights = load_weights(io.BytesIO(weights_upload.contents()))
            weights_source = "uploaded"
    except Exception as _err:  # noqa: BLE001
        weights_source = f"failed: {_err!r}"
    return weights, weights_source


@app.cell
def _(
    auto_palette_kmeans, fscs_layers, merge_similar_layers, rgbxy_layers, img, weights
):
    try:
        geo, (geo_palette_s, geo_decomp_s) = rgbxy_layers(img)
    except QhullError:
        # Flat, single-colour or single-hue images have no 3D colour hull.
        geo, geo_palette_s, geo_decomp_s = None, 0.0, 0.0
    if weights is None:
        fscs, fscs_s, fscs_merged = None, None, 0
    else:
        fscs, fscs_s = fscs_layers(img, auto_palette_kmeans(img, k=7, seed=0), weights)
        fscs, fscs_merged = merge_similar_layers(fscs)
    return fscs, fscs_merged, fscs_s, geo, geo_decomp_s, geo_palette_s


@app.cell
def _(
    compose,
    fscs,
    fscs_merged,
    fscs_s,
    geo,
    geo_decomp_s,
    geo_palette_s,
    img,
    mean_delta_e,
    show_layers,
    swatches,
    to_pil,
    weights_source,
    weights_upload,
):
    _sections = [
        mo.md("## Original"),
        mo.image(to_pil(img), width=320),
    ]
    _rows = []
    for _name, _layers, _secs in [
        ("RGBXY (Tan et al. 2018, automatic K)", geo, geo_palette_s + geo_decomp_s),
        ("FSCS (Akimoto et al. 2020, K-means palette)", fscs, fscs_s),
    ]:
        if _layers is None and _name.startswith("RGBXY"):
            _sections.append(
                mo.callout(
                    mo.md(
                        f"**{_name}** could not run: this image does not have "
                        "enough colour variety (for example it is a single colour, "
                        "a single hue or a plain gradient). Try a different image."
                    ),
                    kind="warn",
                )
            )
            continue
        if _layers is None:
            _sections.append(
                mo.callout(
                    mo.vstack(
                        [
                            mo.md(
                                f"**{_name}** could not run: the model weights did "
                                f"not load ({weights_source}). Load the `.npz` "
                                "weights file manually:"
                            ),
                            weights_upload,
                        ]
                    ),
                    kind="warn",
                )
            )
            continue
        _recon = compose(_layers)
        _rows.append(
            {
                "method": _name,
                "K": len(_layers.alphas),
                "layers_merged": fscs_merged if _name.startswith("FSCS") else 0,
                "mean_dE": round(mean_delta_e(img, _recon), 2),
                "seconds": round(_secs, 1),
            }
        )
        _sections += [
            mo.md(f"## {_name}"),
            swatches(_layers.palette),
            show_layers(_layers),
            mo.md("Reconstruction"),
            mo.image(to_pil(_recon), width=320),
        ]
    mo.vstack([mo.ui.table(_rows, label="Summary"), *_sections])


if __name__ == "__main__":
    app.run()
