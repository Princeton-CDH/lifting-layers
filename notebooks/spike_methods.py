import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # Decomposition spike

    Local-only spike notebook for issue #6: compare the **geometric palette-based
    method** (candidate default for the teaching notebook) with the **FSCS baseline**
    (K-means K = 7 + official 7-layer model, following Tian et al. 2021).

    Run locally with `marimo edit`; this notebook is not exported or deployed.
    Test images are read from the folder in `LIFTING_LAYERS_IMAGES` and are never
    copied into the repository. FSCS weights are loaded from `LIFTING_LAYERS_WEIGHTS`
    (default `local_data/fscs_weights_fp16.npz`).

    FSCS: official implementation by Preferred Networks
    ([pfnet-research/FSCS](https://github.com/pfnet-research/FSCS), MIT license,
    Copyright (c) 2020 Preferred Networks, Inc.). The numpy forward pass below is a
    port of its inference code, and the weights are converted from its released
    `mask_generator.pth` and `residue_predictor.pth`.
    """)


@app.cell
def _():
    import os
    import time
    from dataclasses import dataclass
    from pathlib import Path

    import numpy as np
    import scipy.sparse
    from PIL import Image
    from scipy.ndimage import uniform_filter
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, Delaunay
    from skimage import color as skcolor

    return (
        ConvexHull,
        Delaunay,
        Image,
        Path,
        dataclass,
        linprog,
        np,
        os,
        scipy,
        skcolor,
        time,
        uniform_filter,
    )


@app.cell
def _(Path, mo, os):
    IMAGES_ENV = "LIFTING_LAYERS_IMAGES"
    WEIGHTS_ENV = "LIFTING_LAYERS_WEIGHTS"
    images_dir = Path(os.environ[IMAGES_ENV]) if os.environ.get(IMAGES_ENV) else None
    weights_path = Path(os.environ.get(WEIGHTS_ENV, "local_data/fscs_weights_fp16.npz"))
    mo.stop(
        images_dir is None or not images_dir.is_dir(),
        mo.md(
            f"Set the `{IMAGES_ENV}` environment variable to a local folder of "
            "test images, then restart the notebook."
        ),
    )
    image_files = sorted(
        p
        for p in images_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    )
    return image_files, weights_path


@app.cell
def _(dataclass, np):
    @dataclass
    class LayerSet:
        """Soft layers: palette (K, 3), colors (K, H, W, 3), alphas (K, H, W).

        alphas sum to 1 over K at every pixel.
        """

        palette: np.ndarray
        colors: np.ndarray
        alphas: np.ndarray

    return (LayerSet,)


@app.cell
def _(ConvexHull, Delaunay, linprog, np, scipy):
    # The reconstruction error is only evaluated once the hull is this small.
    _ERROR_CHECK_MAX_VERTICES = 10

    # ---------------------------------------------------------------------------
    # Point / triangle distance (vectorized)
    # ---------------------------------------------------------------------------

    def _closest_points_on_triangles(points, triangles):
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

    def _nearest_point_on_surface(points, triangles, chunk=None):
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
            cand = _closest_points_on_triangles(pts, triangles)  # (n, T, 3)
            d2 = ((cand - pts[:, None, :]) ** 2).sum(-1)
            d2 = np.where(np.isnan(d2), np.inf, d2)
            idx = d2.argmin(axis=1)
            rows = np.arange(len(pts))
            closest[s : s + chunk] = cand[rows, idx]
            dist[s : s + chunk] = np.sqrt(d2[rows, idx])
        return closest, dist

    # ---------------------------------------------------------------------------
    # Convex hull simplification (3D RGB hull)
    # ---------------------------------------------------------------------------

    def _oriented_hull_faces(hull):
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

    def _tetra_volume(face, point):
        n = np.cross(face[1] - face[0], face[2] - face[0])
        return abs(np.dot(n, point - face[0])) / 6.0

    def _collapse_candidates(verts, faces, cache):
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
                    vol = sum(_tetra_volume(t, x) for t in tri)
                    res = (vol, x)
                else:
                    res = None
                cache[key] = res
            if res is not None:
                out.append((res[0], v1, v2, res[1]))
        return out

    def _outside_rms_error(hull_vertices, colors, counts):
        """Weighted RMS distance from the given colors to the hull of
        ``hull_vertices`` (zero for colors inside)."""
        hull = ConvexHull(hull_vertices)
        de = Delaunay(hull_vertices)
        outside = de.find_simplex(colors, tol=1e-8) < 0
        if not outside.any():
            return 0.0
        _, dist = _nearest_point_on_surface(
            colors[outside], hull.points[hull.simplices]
        )
        return float((((dist**2) * counts[outside]).sum() / counts.sum()) ** 0.5)

    def auto_palette_hull(img, rmse_tol=2.0 / 255.0, max_k=16):
        """Palette by progressive convex hull simplification.

        The convex hull of the pixel colors is simplified by repeatedly collapsing
        the edge whose replacement adds the least volume.  Once the hull has at
        most 10 vertices the reconstruction error (RMS distance of the colors,
        quantized to 8 levels, to the hull) is checked; when it exceeds
        ``rmse_tol`` the previous hull is returned.  The result is never larger
        than ``max_k`` vertices.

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
            _, faces = _oriented_hull_faces(ConvexHull(verts))
            cands = _collapse_candidates(verts, faces, cache)
            if cands:
                _vol, v1, v2, point = min(cands, key=lambda t: t[0])
                keep = np.ones(len(verts), dtype=bool)
                keep[[v1, v2]] = False
                new_pts = np.vstack([verts[keep], point])
                hull = ConvexHull(new_pts)
                verts = hull.points[hull.vertices]
            else:
                hull = ConvexHull(verts)

            n = len(verts)
            if n <= _ERROR_CHECK_MAX_VERTICES:
                err = _outside_rms_error(verts.clip(0.0, 1.0), uniq, counts)
                if err > rmse_tol and len(old_verts) <= max_k:
                    return old_verts.clip(0.0, 1.0)
            if n == len(old_verts) or n == 4:
                return verts.clip(0.0, 1.0)
        return verts.clip(0.0, 1.0)

    # ---------------------------------------------------------------------------
    # Barycentric weights
    # ---------------------------------------------------------------------------

    def _delaunay_barycentric_sparse(vertices, points, chunk=200000):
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

    def _star_triangulation_weights(colors, palette):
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
            closest, _ = _nearest_point_on_surface(
                pts[~inside], hull.points[hull.simplices]
            )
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

    def geometric_alphas(img, palette):
        """Mixing weights of every pixel with respect to the palette (RGBXY
        method): a 5D convex hull of (R, G, B, x, y) gives a Delaunay-barycentric
        weighting of its vertices, and each vertex gets RGB weights from a star
        triangulation of the palette hull.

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

        rgb_weights = _star_triangulation_weights(data[hv, :3], palette)  # (V, K)
        vertex_weights = _delaunay_barycentric_sparse(data[hv], data)  # (N, V)

        mix = vertex_weights.dot(rgb_weights).reshape(h, w, kk).clip(0, 1)
        mix /= mix.sum(axis=-1, keepdims=True)
        return mix

    return auto_palette_hull, geometric_alphas


@app.cell
def _(np, uniform_filter):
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
def _(Image, LayerSet, fscs_forward, geometric_alphas, np):
    def load_image(path):
        """Read an image file as an (H, W, 3) float array in [0, 1]."""
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

    def preprocess(img, max_side=512):
        """Resize so the long side is at most max_side (never upscales)."""
        h, w = img.shape[:2]
        scale = max_side / max(h, w)
        if scale >= 1:
            return img
        size = (max(8, round(w * scale)), max(8, round(h * scale)))
        im = Image.fromarray((img * 255).round().astype(np.uint8))
        return np.asarray(im.resize(size, Image.LANCZOS), dtype=np.float32) / 255.0

    def decompose_geometric(img, palette):
        """Geometric (RGBXY) decomposition; layer colors are the palette colors."""
        alphas = np.moveaxis(geometric_alphas(img, palette), -1, 0)
        k = len(palette)
        colors = np.broadcast_to(
            np.asarray(palette, dtype=np.float32)[:, None, None, :],
            (k, *alphas.shape[1:], 3),
        )
        return LayerSet(np.asarray(palette), colors, alphas)

    def decompose_fscs(img, palette, weights, **kwargs):
        """One FSCS forward pass (7 layers)."""
        alphas, colors = fscs_forward(img, palette, weights, **kwargs)
        return LayerSet(
            np.asarray(palette), np.moveaxis(colors, 2, 0), np.moveaxis(alphas, -1, 0)
        )

    def compose(layers, on=None, opacity=None, paper=1.0):
        """Blend visible layers over paper. All on, opacity 1 = reconstruction."""
        k = len(layers.alphas)
        w = np.ones(k) if opacity is None else np.asarray(opacity, dtype=float)
        if on is not None:
            w = w * np.asarray(on, dtype=float)
        a = layers.alphas * w[:, None, None]
        out = (a[..., None] * layers.colors).sum(axis=0)
        return out + (1 - a.sum(axis=0))[..., None] * paper

    def render_layers(layers):
        """Each layer alone on white paper, as a list of (H, W, 3) images."""
        return [
            a[..., None] * c + (1 - a[..., None])
            for a, c in zip(layers.alphas, layers.colors, strict=True)
        ]

    return (
        compose,
        decompose_fscs,
        decompose_geometric,
        load_image,
        preprocess,
        render_layers,
    )


@app.cell
def _(np, skcolor):
    def mean_delta_e(img, recon):
        """Mean CIE76 delta E between two RGB images in [0, 1]."""
        lab1 = skcolor.rgb2lab(np.clip(img, 0, 1))
        lab2 = skcolor.rgb2lab(np.clip(recon, 0, 1))
        return float(np.sqrt(((lab1 - lab2) ** 2).sum(axis=-1)).mean())

    def layer_mean_colors(layers):
        """Alpha-weighted mean color of each layer, (K, 3)."""
        a = layers.alphas
        mass = a.sum(axis=(1, 2)) + 1e-12
        return (a[..., None] * layers.colors).sum(axis=(1, 2)) / mass[:, None]

    def count_paper_layers(layers, threshold=10.0):
        """Layers whose mean color is within delta E of the dominant light color.

        The dominant light color is the layer with L* > 60 holding the most alpha
        mass (or the lightest layer if none is that light).
        """
        mean_colors = layer_mean_colors(layers)
        lab = skcolor.rgb2lab(mean_colors[None])[0]
        mass = layers.alphas.sum(axis=(1, 2))
        light = np.where(lab[:, 0] > 60)[0]
        paper = (
            light[np.argmax(mass[light])] if len(light) else int(np.argmax(lab[:, 0]))
        )
        dist = np.sqrt(((lab - lab[paper]) ** 2).sum(axis=1))
        return int((dist < threshold).sum())

    def layer_cleanliness(layers):
        """Per-layer fraction of pixels with 0.1 < alpha < 0.9 (lower is cleaner)."""
        a = layers.alphas
        return ((a > 0.1) & (a < 0.9)).mean(axis=(1, 2))

    return count_paper_layers, layer_cleanliness, mean_delta_e


@app.cell
def _(
    auto_palette_hull,
    auto_palette_kmeans,
    compose,
    count_paper_layers,
    decompose_fscs,
    decompose_geometric,
    layer_cleanliness,
    mean_delta_e,
    time,
):
    def run_geometric(img):
        t0 = time.perf_counter()
        palette = auto_palette_hull(img)
        t1 = time.perf_counter()
        layers = decompose_geometric(img, palette)
        t2 = time.perf_counter()
        return layers, {"palette_s": t1 - t0, "decompose_s": t2 - t1}

    def run_fscs(img, weights):
        t0 = time.perf_counter()
        palette = auto_palette_kmeans(img, k=7, seed=0)
        t1 = time.perf_counter()
        layers = decompose_fscs(img, palette, weights)
        t2 = time.perf_counter()
        return layers, {"palette_s": t1 - t0, "decompose_s": t2 - t1}

    def summarize(img, layers, timing):
        recon = compose(layers)
        clean = layer_cleanliness(layers)
        return {
            "K": len(layers.alphas),
            "mean_dE": round(mean_delta_e(img, recon), 2),
            "paper_layers": count_paper_layers(layers),
            "cleanliness_mean": round(float(clean.mean()), 3),
            "palette_s": round(timing["palette_s"], 2),
            "decompose_s": round(timing["decompose_s"], 2),
            "min_alpha": round(float(layers.alphas.min()), 3),
        }

    return run_fscs, run_geometric, summarize


@app.cell
def _(
    compose,
    load_weights,
    mean_delta_e,
    np,
    run_fscs,
    run_geometric,
    weights_path,
):
    # Inline sanity checks on a small synthetic image
    _rng = np.random.default_rng(0)
    _pal = np.array(
        [[0.95, 0.92, 0.85], [0.1, 0.1, 0.12], [0.8, 0.25, 0.15], [0.3, 0.5, 0.55]]
    )
    _idx = np.zeros((64, 96), int)
    _idx[:, 32:64] = 1
    _idx[32:, :48] = 2
    _idx[40:, 64:] = 3
    _synth = np.clip(_pal[_idx] + _rng.normal(0, 0.01, (64, 96, 3)), 0, 1).astype(
        np.float32
    )

    _checks = {}
    _layers, _ = run_geometric(_synth)
    _k, _h, _w = _layers.alphas.shape
    assert _layers.colors.shape == (_k, _h, _w, 3) and (_h, _w) == (64, 96)
    assert np.allclose(_layers.alphas.sum(axis=0), 1, atol=1e-6)
    assert _layers.alphas.min() >= -1e-9
    _recon = compose(_layers)
    assert mean_delta_e(_synth, _recon) < 5
    assert np.allclose(compose(_layers, on=np.ones(_k), opacity=np.ones(_k)), _recon)
    _checks["geometric"] = "ok"

    if weights_path.exists():
        _weights = load_weights(weights_path)
        _layers, _ = run_fscs(_synth, _weights)
        assert _layers.alphas.shape == (7, 64, 96) and _layers.colors.shape == (
            7,
            64,
            96,
            3,
        )
        assert np.allclose(_layers.alphas.sum(axis=0), 1, atol=1e-4)
        assert np.isfinite(mean_delta_e(_synth, compose(_layers)))
        _checks["fscs"] = "ok"
    else:
        _checks["fscs"] = f"skipped (no weights at {weights_path})"
    _checks


@app.cell
def _(Image, image_files, mo, np):
    image_picker = mo.ui.dropdown(
        options={p.name: str(p) for p in image_files},
        value=image_files[0].name if image_files else None,
        label="Image",
    )
    size_picker = mo.ui.dropdown(
        options={"256": 256, "512": 512, "1024": 1024},
        value="512",
        label="Long side (px)",
    )

    def swatches(palette):
        chips = "".join(
            f'<span style="display:inline-block;width:28px;height:28px;'
            f"background:rgb({int(r * 255)},{int(g * 255)},{int(b * 255)});"
            f'border:1px solid #888;margin-right:2px"></span>'
            for r, g, b in np.clip(palette, 0, 1)
        )
        return mo.Html(chips)

    def montage(images, cols=4, gap=4):
        """Tile (H, W, 3) float images into one PIL image."""
        h, w = images[0].shape[:2]
        rows = -(-len(images) // cols)
        canvas = np.ones((rows * h + (rows - 1) * gap, cols * w + (cols - 1) * gap, 3))
        for i, im in enumerate(images):
            r, c = divmod(i, cols)
            canvas[
                r * (h + gap) : r * (h + gap) + h, c * (w + gap) : c * (w + gap) + w
            ] = im
        return Image.fromarray((np.clip(canvas, 0, 1) * 255).round().astype(np.uint8))

    mo.hstack([image_picker, size_picker], justify="start")
    return image_picker, montage, size_picker, swatches


@app.cell
def _(
    image_picker,
    load_image,
    load_weights,
    mo,
    preprocess,
    run_fscs,
    run_geometric,
    size_picker,
    weights_path,
):
    mo.stop(image_picker.value is None, mo.md("Pick an image."))
    img = preprocess(load_image(image_picker.value), size_picker.value)
    geo_layers, geo_timing = run_geometric(img)
    if weights_path.exists():
        fscs_layers, fscs_timing = run_fscs(img, load_weights(weights_path))
    else:
        fscs_layers, fscs_timing = None, None
    return fscs_layers, fscs_timing, geo_layers, geo_timing, img


@app.cell
def _(
    compose,
    fscs_layers,
    fscs_timing,
    geo_layers,
    geo_timing,
    img,
    mo,
    montage,
    render_layers,
    summarize,
    swatches,
):
    _rows = []
    _blocks = []
    for _name, _layers, _timing in [
        ("Geometric (Tan 2018, automatic K)", geo_layers, geo_timing),
        ("FSCS baseline (K-means 7)", fscs_layers, fscs_timing),
    ]:
        if _layers is None:
            _blocks.append(
                mo.md(f"**{_name}**: no weights found, set `LIFTING_LAYERS_WEIGHTS`.")
            )
            continue
        _rows.append({"method": _name, **summarize(img, _layers, _timing)})
        _blocks += [
            mo.md(f"### {_name}"),
            swatches(_layers.palette),
            mo.image(montage(render_layers(_layers), cols=4)),
            mo.md("Reconstruction"),
            mo.image(montage([compose(_layers)], cols=1)),
        ]
    mo.vstack(
        [
            mo.md("## Original"),
            mo.image(montage([img], cols=1)),
            mo.ui.table(_rows),
            *_blocks,
        ]
    )


@app.cell
def _(mo):
    run_all = mo.ui.run_button(label="Run all images (selected size)")
    run_all
    return (run_all,)


@app.cell
def _(
    image_files,
    load_image,
    load_weights,
    mo,
    preprocess,
    run_all,
    run_fscs,
    run_geometric,
    size_picker,
    summarize,
    weights_path,
):
    mo.stop(not run_all.value, mo.md("Click to run both methods on every image."))
    _weights = load_weights(weights_path) if weights_path.exists() else None
    summary_rows = []
    for _p in image_files:
        _img = preprocess(load_image(_p), size_picker.value)
        _l, _t = run_geometric(_img)
        summary_rows.append(
            {"image": _p.name, "method": "geometric", **summarize(_img, _l, _t)}
        )
        if _weights is not None:
            _l, _t = run_fscs(_img, _weights)
            summary_rows.append(
                {"image": _p.name, "method": "fscs", **summarize(_img, _l, _t)}
            )
    mo.ui.table(summary_rows)


@app.cell
def _(mo):
    run_bench = mo.ui.run_button(
        label="Benchmark runtime and memory (512 / 1024 / 2048 px)"
    )
    run_bench
    return (run_bench,)


@app.cell
def _(
    auto_palette_hull,
    auto_palette_kmeans,
    decompose_fscs,
    decompose_geometric,
    image_files,
    load_image,
    load_weights,
    mo,
    np,
    preprocess,
    run_bench,
    time,
    weights_path,
):
    mo.stop(not run_bench.value, mo.md("Click to benchmark (takes a few minutes)."))
    import resource

    def _rss_gb():
        # ru_maxrss is bytes on macOS and kilobytes on Linux; peak only grows.
        import sys

        scale = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 1e9

    _full = load_image(image_files[0])
    _weights = load_weights(weights_path) if weights_path.exists() else None
    bench_rows = []
    for _side in (512, 1024, 2048):
        _img = np.ascontiguousarray(preprocess(_full, _side))
        _t = time.perf_counter()
        _pal = auto_palette_hull(_img)
        decompose_geometric(_img, _pal)
        bench_rows.append(
            {
                "method": "geometric",
                "long_side": _side,
                "seconds": round(time.perf_counter() - _t, 2),
                "peak_rss_gb_so_far": round(_rss_gb(), 2),
            }
        )
        if _weights is not None:
            _t = time.perf_counter()
            _pal = auto_palette_kmeans(_img)
            decompose_fscs(_img, _pal, _weights)
            bench_rows.append(
                {
                    "method": "fscs (numpy)",
                    "long_side": _side,
                    "seconds": round(time.perf_counter() - _t, 2),
                    "peak_rss_gb_so_far": round(_rss_gb(), 2),
                }
            )
    mo.vstack(
        [
            mo.md("Peak RSS is for the whole process so far (it only grows)."),
            mo.ui.table(bench_rows),
        ]
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## One-time FSCS weight conversion

    Requires the optional `spike` dependency group (`uv sync --group spike`) and a
    local clone of the official FSCS repo. Set `LIFTING_LAYERS_FSCS_REPO` to that
    clone. Output goes to `local_data/` (not committed).
    """)


@app.cell
def _(mo):
    run_convert = mo.ui.run_button(label="Convert FSCS weights (needs torch)")
    run_convert
    return (run_convert,)


@app.cell
def _(Path, mo, np, os, run_convert):
    mo.stop(not run_convert.value, mo.md("Click to convert."))

    def convert_fscs_weights(src_dir, out_path, half=True):
        """Convert the released .pth files to one .npz for the numpy forward pass.

        Matrices are pre-arranged for im2col matmul; BatchNorm is folded into
        a per-channel scale and shift.
        """
        import torch

        eps = 1e-5
        convs = ["conv1", "conv2", "conv3", "conv4", "conv5"]
        deconvs = ["deconv1", "deconv2", "deconv3"]
        bns = ["bn1", "bn2", "bn3", "bnde1", "bnde2", "bnde3", "bn4"]
        mat = np.float16 if half else np.float32
        arrays = {}
        for prefix, name in [
            ("mg", "mask_generator.pth"),
            ("rp", "residue_predictor.pth"),
        ]:
            sd = torch.load(Path(src_dir) / name, map_location="cpu")
            for n in convs:
                w = sd[f"{n}.weight"].double().numpy()
                arrays[f"{prefix}.{n}.w"] = (
                    w.transpose(2, 3, 1, 0).reshape(-1, w.shape[0]).astype(mat)
                )
                if f"{n}.bias" in sd:
                    arrays[f"{prefix}.{n}.b"] = sd[f"{n}.bias"].float().numpy()
            for n in deconvs:
                w = sd[f"{n}.weight"].double().numpy()
                arrays[f"{prefix}.{n}.w"] = w.transpose(2, 3, 0, 1).astype(mat)
            for n in bns:
                g, b = sd[f"{n}.weight"].double(), sd[f"{n}.bias"].double()
                m, v = sd[f"{n}.running_mean"].double(), sd[f"{n}.running_var"].double()
                scale = g / torch.sqrt(v + eps)
                arrays[f"{prefix}.{n}.scale"] = scale.float().numpy()
                arrays[f"{prefix}.{n}.shift"] = (b - m * scale).float().numpy()
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **arrays)
        return out_path

    _repo = os.environ.get("LIFTING_LAYERS_FSCS_REPO")
    mo.stop(
        not _repo,
        mo.md("Set `LIFTING_LAYERS_FSCS_REPO` to a clone of pfnet-research/FSCS."),
    )
    _out = convert_fscs_weights(
        Path(_repo) / "src" / "results" / "sample", "local_data/fscs_weights_fp16.npz"
    )
    mo.md(f"Wrote `{_out}` ({_out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    app.run()
