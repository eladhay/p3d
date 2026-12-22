"""The designer's photos as a judge. Every Bambu project can carry pictures of the finished model
(``Auxiliaries/Model Pictures``); an assembly that is right looks like them, a wrong one does not. For each photo:

1. the model is told from the background (a smooth background fitted from the photo's border inwards), and each
   model pixel takes the filament colour it is nearest to (by chromaticity, then lightness), or none;
2. the assembled parts, as surface samples in their filament colours, are drawn by a camera that turns about the
   vertical axis, tilts and rolls, scales and shifts (an orthographic view: the photos are taken from far enough);
3. the camera is fitted to the photo (a coarse sweep of turn and tilt, then a simplex refine), maximising the score:
   the mean over colours of the overlap (intersection over union) of rendered and photographed pixels of that
   colour, with the silhouette's overlap, weighted PHOTO_SILHOUETTE.

A photo whose best score stays under PHOTO_MIN_SCORE is not a usable view (a hand-held shot, a busy background, a
collage) and says nothing. Alternatives (another pose for some parts) are scored photo by photo against the chosen
result, each under the chosen result's camera refined for it, so only the parts that differ change the picture."""

from __future__ import annotations

import io
import re
import zipfile
from typing import Optional

import numpy as np
from scipy import ndimage, optimize
from .params import DEFAULT, group

PHOTO = group("photos")
# former module constants other modules and tests read: the defaults (the active values are the
# GraphParams' in force, read through the groups above)
PHOTO_MIN_SCORE = DEFAULT.photos.photo_min_score
PHOTO_SIZE = DEFAULT.photos.photo_size


def model_pictures(path: str) -> list[tuple[str, np.ndarray]]:
    """The project's pictures of the finished model, as RGB arrays in [0, 1] at most PHOTO_SIZE on their longer
    side (the project's plate thumbnails are renders of the plate, not of the model, and are left out)."""
    from PIL import Image
    out = []
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if "/model pictures/" not in name.lower() or name.endswith("/"):
                continue
            try:                                     # reduced while decoding (a phone photo is tens of megapixels)
                im = Image.open(io.BytesIO(z.read(name)))
                im.draft("RGB", (PHOTO.photo_size, PHOTO.photo_size))
                im.thumbnail((PHOTO.photo_size, PHOTO.photo_size))
                im = im.convert("RGB")
            except Exception:                        # not an image Pillow reads: skipped
                continue
            out.append((name.rsplit("/", 1)[-1], np.asarray(im).astype(float) / 255.0))
    return out


def _background(img: np.ndarray, border: float = 0.06, iters: int = 5) -> np.ndarray:
    """A smooth background (a cubic in the image coordinates, per channel), fitted to the pixels judged background,
    starting from the photo's border."""
    H, W, _ = img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    u, v = xx.ravel() / W, yy.ravel() / H
    X = np.stack([u ** i * v ** j for i in range(4) for j in range(4 - i)], 1)
    b = max(1, int(border * min(H, W)))
    sel = np.zeros((H, W), bool)
    sel[:b], sel[-b:], sel[:, :b], sel[:, -b:] = True, True, True, True
    bg = img
    for _ in range(iters):
        if sel.sum() < X.shape[1]:
            break
        coef = [np.linalg.lstsq(X[sel.ravel()], img[..., c].ravel()[sel.ravel()], rcond=None)[0] for c in range(3)]
        bg = np.stack([(X @ cf).reshape(H, W) for cf in coef], -1)
        sel = ~ndimage.binary_dilation(np.abs(img - bg).max(-1) > 0.035, iterations=4)
    return bg


def model_mask(img: np.ndarray) -> np.ndarray:
    """The model's pixels: unlike the fitted background or textured, the largest connected piece, holes filled."""
    bg = _background(img)
    gray = img.mean(-1)
    texture = ndimage.generic_filter(gray, np.std, size=5)
    obj = (np.abs(img - bg).max(-1) > 0.06) | (texture > 0.025)
    obj = ndimage.binary_opening(obj, iterations=1)
    obj = ndimage.binary_closing(obj, iterations=2)
    obj = ndimage.binary_fill_holes(obj)
    lab, n = ndimage.label(obj)
    if n:
        sizes = ndimage.sum(obj, lab, range(1, n + 1))
        obj = lab == (1 + int(np.argmax(sizes)))
    return obj


def plain_view(obj: np.ndarray) -> bool:
    """The model stands out from a plain background: it covers at most PHOTO_MAX_COVER of the photo and reaches at
    most two of its edges (a busy background is read as model nearly everywhere)."""
    if not obj.any() or obj.mean() > PHOTO.photo_max_cover:
        return False
    edges = [obj[0].any(), obj[-1].any(), obj[:, 0].any(), obj[:, -1].any()]
    return sum(edges) <= 2


def _colour_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Distance of two filament colours as ``classify`` weighs it."""
    d = (lab(a) - lab(b)) * np.array([PHOTO.photo_lightness, 1.0, 1.0])
    return float(np.sqrt((d ** 2).sum()))


def lab(rgb: np.ndarray) -> np.ndarray:
    """CIE L*a*b* (D65) of sRGB values in [0, 1]."""
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def hex_rgb(colour: str) -> np.ndarray:
    c = str(colour).lstrip("#")[:6]
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0


def classify(img: np.ndarray, obj: np.ndarray, palette: list[np.ndarray]) -> np.ndarray:
    """Each model pixel's filament colour (1-based index into ``palette``), 0 for none or background: the nearest
    filament colour in L*a*b*, lightness weighted PHOTO_LIGHTNESS (shading and the camera change it most; a printed
    colour is duller than its swatch but keeps its hue), none beyond PHOTO_COLOUR_REACH."""
    out = np.zeros(obj.shape, int)
    if not palette:
        return out
    px = lab(img[obj])
    ref = lab(np.vstack(palette))
    # a photographed print is duller than its swatch and its white is the light's: the photo's colours are
    # white-balanced on the model's lightest pixels and their chroma stretched so its strongest colours reach the
    # palette's strongest (never dulled, at most PHOTO_STRETCH times)
    light = px[:, 0] >= np.percentile(px[:, 0], 95)
    px[:, 1:] -= np.median(px[light, 1:], 0) * (np.hypot(*np.median(px[light, 1:], 0)) < 15)
    chroma, ref_chroma = np.hypot(px[:, 1], px[:, 2]), np.hypot(ref[:, 1], ref[:, 2])
    if ref_chroma.max() > 20 and np.percentile(chroma, 95) > 1:
        px[:, 1:] *= np.clip(ref_chroma.max() / np.percentile(chroma, 95), 1.0, PHOTO.photo_stretch)
    w = np.array([PHOTO.photo_lightness, 1.0, 1.0])
    d = np.sqrt((((px[:, None, :] - ref[None]) * w) ** 2).sum(-1))
    arg = 1 + np.argmin(d, 1)
    arg[d.min(1) > PHOTO.photo_colour_reach] = 0
    out[obj] = arg
    return out


# the model's up axis is not always +Z (a modelling tool's frame may be Y-up): each turns that axis to +Z
UPS = [np.eye(3), np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]]),            # +Z, -Z
       np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]),   # +Y, -Y
       np.array([[0, 0, -1.0], [0, 1, 0], [1, 0, 0]]), np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]])]   # +X, -X


def _rot(turn: float, tilt: float, roll: float) -> np.ndarray:
    """World (Z up) to view: turn about Z, then tilt about the view's horizontal axis, then roll in the image."""
    a, e, r = np.radians([turn, tilt, roll])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    Ry = np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])
    return Ry @ Rx @ Rz


def render(X: np.ndarray, L: np.ndarray, cam: np.ndarray, shape: tuple, spacing: float = 0.0) -> np.ndarray:
    """A label image: each pixel takes the colour of the nearest sample drawn on it. The camera looks along +Y of
    the view frame; image x is the view's X, image y its -Z (up is up). ``cam``: turn, tilt, roll (degrees), log
    scale (px per mm), image shift x, y, and which axis of the model is up (an index into UPS). ``spacing``: the
    samples' typical spacing (mm); each sample covers a block that wide on the image, so the surface has no holes."""
    H, W = shape
    Y = X @ (_rot(*cam[:3]) @ UPS[int(cam[6]) if len(cam) > 6 else 0]).T
    s = float(np.exp(cam[3]))
    u = np.round(s * Y[:, 0] + cam[4]).astype(int)
    v = np.round(-s * Y[:, 2] + cam[5]).astype(int)
    z = -Y[:, 1]                                     # larger is nearer the camera
    lab = np.zeros(shape, int)
    best = np.full(H * W, -np.inf)
    blk = int(np.clip(np.ceil(s * spacing), 2, 6))
    for du in range(-(blk // 2), blk - blk // 2):
        for dv in range(-(blk // 2), blk - blk // 2):
            uu, vv = u + du, v + dv
            ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            key, zz, ll = vv[ok] * W + uu[ok], z[ok], L[ok]
            order = np.lexsort((-zz, key))
            k, first = np.unique(key[order], return_index=True)
            pick = order[first]
            nearer = zz[pick] > best[k]
            best[k[nearer]] = zz[pick][nearer]
            lab.flat[k[nearer]] = ll[pick][nearer]
    return lab


def score(rendered: np.ndarray, photo: np.ndarray, colours: Optional[list] = None) -> float:
    """The rendered/photographed overlap of each colour, pooled over the photo's colours (a colour counts by its
    area), with the silhouette's overlap weighted PHOTO_SILHOUETTE."""
    sil = float(((rendered > 0) & (photo > 0)).sum() / max(((rendered > 0) | (photo > 0)).sum(), 1))
    colours = colours if colours is not None else [c for c in np.unique(photo) if c > 0]
    inter = union = 0
    for c in colours:
        b = photo == c
        if b.sum() < PHOTO.photo_min_pixels:
            continue
        a = rendered == c
        inter, union = inter + (a & b).sum(), union + (a | b).sum()
    if not union:
        return sil
    return (1 - PHOTO.photo_silhouette) * float(inter / union) + PHOTO.photo_silhouette * sil


def look(X: np.ndarray, L: np.ndarray, cam: np.ndarray, photo: np.ndarray, colours: Optional[list] = None,
         spacing: float = 0.0) -> float:
    """``score`` of the samples drawn by ``cam``, times the share of them inside the frame: a camera that crops
    part of the model away (to hide a part placed far off) describes only what it kept."""
    H, W = photo.shape
    Y = X @ (_rot(*cam[:3]) @ UPS[int(cam[6]) if len(cam) > 6 else 0]).T
    s = float(np.exp(cam[3]))
    u, v = s * Y[:, 0] + cam[4], -s * Y[:, 2] + cam[5]
    framed = float(np.mean((u >= -0.5) & (u < W - 0.5) & (v >= -0.5) & (v < H - 0.5))) if len(X) else 0.0
    return score(render(X, L, cam, photo.shape, spacing), photo, colours) * framed


def fit_camera(photo: np.ndarray, X: np.ndarray, L: np.ndarray, ups: Optional[list] = None,
               spacing: float = 0.0) -> tuple[np.ndarray, float]:
    """The camera under which the samples look most like the photo's labels, and its score. ``ups``: the model
    axes (indices into UPS) tried as up; PHOTO_UPS by default."""
    obj = photo > 0
    ys, xs = np.nonzero(obj)
    if len(ys) < PHOTO.photo_min_pixels:
        return np.zeros(7), 0.0
    colours = _colours(photo)
    step = max(1, len(X) // 4000)
    sub = X[::step], L[::step]
    gap = spacing * np.sqrt(step)                   # the subsample's spacing
    cands = []
    for up, turn, tilt in ((u, t, e) for u in (PHOTO.photo_ups if ups is None else ups)
                           for t in np.arange(0, 360, PHOTO.photo_turn_step) for e in PHOTO.photo_tilts):
        Y = sub[0] @ (_rot(turn, tilt, 0) @ UPS[up]).T
        h, w = float(np.ptp(Y[:, 2])), float(np.ptp(Y[:, 0]))
        s = min((ys.max() - ys.min() + 1) / max(h, 1e-6), (xs.max() - xs.min() + 1) / max(w, 1e-6))
        cx = (xs.min() + xs.max()) / 2 - s * (Y[:, 0].min() + Y[:, 0].max()) / 2
        cy = (ys.min() + ys.max()) / 2 + s * (Y[:, 2].min() + Y[:, 2].max()) / 2
        cam = np.array([turn, tilt, 0.0, np.log(s), cx, cy, up])
        cands.append((look(*sub, cam, photo, colours, gap), cam))
    cands.sort(key=lambda c: -c[0])
    best_cam, best = cands[0][1], cands[0][0]
    for _, cam in cands[:PHOTO.photo_refine]:
        cam, sc = refine_camera(photo, *sub, cam, gap)
        if sc > best:
            best, best_cam = sc, cam
    return best_cam, float(look(X, L, best_cam, photo, colours, spacing))


def _colours(photo: np.ndarray) -> list:
    return [c for c in np.unique(photo) if c > 0 and (photo == c).sum() >= PHOTO.photo_min_pixels]


def refine_camera(photo: np.ndarray, X: np.ndarray, L: np.ndarray, cam: np.ndarray, spacing: float,
                  maxiter: int = 300) -> tuple[np.ndarray, float]:
    """``cam`` moved (turn, tilt, roll, scale, shift; its up axis kept) to where the samples best match the
    photo's labels, and that score."""
    colours, up = _colours(photo), cam[6]
    simplex = np.vstack([cam[:6]] + [cam[:6] + d * e for d, e in zip([8, 6, 4, 0.06, 6, 6], np.eye(6))])
    r = optimize.minimize(lambda c: -look(X, L, np.r_[c, up], photo, colours, spacing),
                          cam[:6], method="Nelder-Mead", options={"initial_simplex": simplex, "maxiter": maxiter,
                                                                  "xatol": 0.2, "fatol": 1e-3})
    start = look(X, L, cam, photo, colours, spacing)
    return (np.r_[r.x, up], float(-r.fun)) if -r.fun > start else (np.asarray(cam, float), float(start))


def coloured_samples(meshes: dict, colours: dict, palette: list, n: int = None,
                     seed: int = 0, cutters: Optional[dict] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Surface samples of posed parts (``meshes``: key -> Mesh) by area, each labelled with its part's filament
    colour (``colours``: key -> RGB) as a 1-based index into ``palette``; also each sample's part key index.
    ``cutters``: key -> posed negative volumes of that part; the part is sampled as printed (``boundary_samples``:
    its faces outside them, their walls inside it)."""
    n = PHOTO.photo_samples if n is None else n
    from .graph import boundary_samples
    from .rigid import area_samples
    keys = list(meshes)
    areas = np.array([max(float(meshes[k].area), 1e-9) for k in keys])
    counts = np.maximum(20, np.round(n * areas / areas.sum()).astype(int))
    X, L, P = [], [], []
    for i, (k, c) in enumerate(zip(keys, counts)):
        if cutters and cutters.get(k):               # the printed boundary: faces outside, cutter walls inside
            # (any prefix is a fair subsample: the part keeps its share of the budget, walls included)
            pts = boundary_samples(meshes[k], cutters[k], int(c), seed=seed + i)[0][:int(c)]
            if not len(pts):
                continue
        else:
            pts = area_samples(meshes[k], int(c), seed=seed + i)
        idx = 1 + int(np.argmin([np.abs(colours[k] - p).sum() for p in palette]))
        X.append(pts)
        L.append(np.full(len(pts), idx))
        P.append(np.full(len(pts), i))
    return np.vstack(X), np.concatenate(L), np.concatenate(P)


PAINT_ATTR = re.compile(rb"\bpaint_color\s*=")    # any XML spacing around the '='


def painted(path: str) -> bool:
    """Whether the project paints colours on faces (Bambu's per-triangle ``paint_color``): a part's filament is then
    not its one colour, and the photos cannot be compared colour for colour."""
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.lower().endswith(".model"):
                with z.open(name) as f:
                    tail = b""
                    while chunk := f.read(1 << 24):
                        if PAINT_ATTR.search(tail + chunk):
                            return True
                        tail = chunk[-256:]
    return False


def judge(path: str, meshes: dict, colours: dict, alternatives: Optional[list] = None,
          pictures: Optional[list] = None, cutters: Optional[dict] = None) -> dict:
    """How well the posed parts (``meshes``, key -> Mesh in the assembled frame, Z up; ``colours``, key -> RGB)
    match the project's photos. ``alternatives``: other poses of some parts, each a dict key -> 4x4 applied on top
    of ``meshes`` (None: not comparable, scored as None); each is compared photo by photo with the chosen result
    over the views either of them fits, both refined from the same cameras. Returns per photo the chosen result's
    score and camera, which photos it fits as usable views (PHOTO_MIN_SCORE) and its mean over those; per
    alternative the views compared, its scores and the chosen result's on them."""
    pics = model_pictures(path) if pictures is None else pictures
    palette = []                                     # colours a photo cannot tell apart are one
    for c in colours.values():
        if not any(_colour_gap(c, p) < PHOTO.photo_same_colour for p in palette):
            palette.append(c)
    X, L, P = coloured_samples(meshes, colours, palette, cutters=cutters)
    spacing = float(np.sqrt(sum(float(m.area) for m in meshes.values()) / len(X)))
    keys = list(meshes)
    out = {"photos": [], "palette": ["#%02X%02X%02X" % tuple(int(round(v * 255)) for v in p) for p in palette]}
    views, usable = [], []                           # every plain view; those the chosen result fits
    for name, img in pics:
        obj = model_mask(img)
        if not plain_view(obj):
            out["photos"].append({"photo": name, "score": None, "usable": False,
                                  "reason": "the model is not told from the background"})
            continue
        lab = classify(img, obj, palette)
        f = int(np.ceil(max(lab.shape) / PHOTO.photo_fit_size))
        lab = lab[f // 2::f, f // 2::f]
        cam, sc = fit_camera(lab, X, L, spacing=spacing)
        row = {"photo": name, "score": round(sc, 3), "usable": sc >= PHOTO.photo_min_score,
               "camera": [round(float(v), 3) for v in cam]}
        out["photos"].append(row)
        views.append((name, lab, cam, sc))
        if row["usable"]:
            usable.append(sc)
    out["usable"] = len(usable)
    out["score"] = round(float(np.mean(usable)), 3) if usable else None
    if alternatives:
        # a view counts for an alternative when either arrangement fits it (a wrong chosen tree must not discard
        # the very photos that contradict it); both are refined from every camera fitted on that view, on the
        # same samples with the same budget, and each keeps its best
        out["alternatives"] = []
        for alt in alternatives:
            if alt is None:                          # not the same parts: not one picture against the other
                out["alternatives"].append(None)
                continue
            Xa = X.copy()
            for k, M in alt.items():
                if k in keys:
                    sel = P == keys.index(k)
                    M = np.asarray(M, float)
                    Xa[sel] = Xa[sel] @ M[:3, :3].T + M[:3, 3]
            names, mine, theirs = [], [], []
            for name, lab, cam, sc in views:
                cams = [cam]
                if sc < PHOTO.photo_min_score:             # the chosen result does not fit it: does the alternative?
                    alt_cam, alt_sc = fit_camera(lab, Xa, L, spacing=spacing)
                    if alt_sc < PHOTO.photo_min_score:
                        continue
                    cams.append(alt_cam)
                a = max(refine_camera(lab, Xa, L, c, spacing, maxiter=PHOTO.photo_alt_refine)[1] for c in cams)
                b = max(refine_camera(lab, X, L, c, spacing, maxiter=PHOTO.photo_alt_refine)[1] for c in cams)
                names.append(name)
                theirs.append(a)
                mine.append(b)
            out["alternatives"].append({
                "usable": len(names), "photos": names,
                # both means over the same views, after the same refine (the headline ``score`` is the first fit's)
                "score": round(float(np.mean(theirs)), 3) if theirs else None,
                "chosen_score": round(float(np.mean(mine)), 3) if mine else None,
                "per_photo": [round(float(v), 3) for v in theirs],
                "chosen_per_photo": [round(float(v), 3) for v in mine]})
    return out
