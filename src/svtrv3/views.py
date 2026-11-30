"""The nine input views -- CPU (numpy/OpenCV) reference implementation.

This file is the definition the shipped checkpoint was trained on; the GPU
port in ``views_gpu.py`` is tested against it.  Do not change the arithmetic
here without retraining: every constant (CLAHE tiles, percentile bands, floors,
kernel sizes) is baked into the weights.

Views are computed on the *padded canvas* produced by ``transforms.fit_pad``,
so the percentile statistics include the edge padding.  Training and serving
both do this; serving must keep doing it.

A 1x1 convolution in the stem can already produce grayscale, the green
channel, or any other *linear* mix of R/G/B.  Feeding those in as extra
channels therefore adds nothing the network could not already derive -- it
just re-derives them.  Every view here is **nonlinear or non-local**, which is
exactly the part gradient descent cannot synthesise from RGB:

    V1 luma             the control, so the fusion can always fall back to
                        what the previous model saw
    V2 CLAHE(luma)      non-local: a neighbourhood histogram.  Aimed at
                        viewing-angle washout, which left a digit group below
                        the readability floor in 72.5% of augmented samples
                        before it was fixed, and does the same in the field
    V3 specular-free    I - min_c(I), the dichromatic reflection model.  A
                        specular highlight is spectrally flat, so subtracting
                        the per-pixel channel minimum removes the cover's
                        reflection and leaves the body colour underneath.
                        Aimed at glare, measured driving 16% of pixels to
                        white and killing a digit group in 24.8% of samples
    V4 LAB a*           nonlinear (cube root), perceptually uniform.  Green
                        LED and backlit LCD panels clip in luma long before
                        they stop separating in chroma
    V5 ink map          signed local background difference.  Makes a
                        reflective display (dark strokes on light glass) and
                        an emissive one (light strokes on dark glass) look
                        identical to the backbone, which is the polarity split
                        `backlight_bloom` models
    V6 retinex (MSR)    log I - log blur(I) at three scales.  Under I = R * L
                        this subtracts the illumination field outright, which
                        is what a shadow edge or an off-axis flash actually is.
                        CLAHE equalises a histogram inside 4x8 tiles and leaves
                        seams; this is a smooth division and handles gradients
    V7 saturation       HSV S.  A specular highlight takes the *illuminant's*
                        colour and is therefore desaturated, while the panel is
                        not -- so this is a glare mask rather than another way
                        of looking at the glare
    V8 LAB b*           blue-yellow.  a* alone covers green and magenta panels
                        and misses amber, orange and cyan ones entirely, which
                        is a large part of this corpus
    V9 local contrast   (I - mu) / (sigma + eps) over a window.  Divides out
                        local *gain* as well as offset; `ink` removes only the
                        offset, so a crop that is washed out at one end and
                        normal at the other still arrives with two different
                        contrasts

Each returns float32 in [-1, 1], the same range the backbone was trained on.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence

import cv2
import numpy as np

VIEW_NAMES: tuple = (
    "luma",
    "clahe",
    "specular_free",
    "lab_a",
    "ink",
    "retinex",
    "saturation",
    "lab_b",
    "local_contrast",
)
NUM_VIEWS: int = len(VIEW_NAMES)

# One CLAHE object per thread.  `cv2.CLAHE` holds internal scratch buffers, so
# a single shared instance is safe across dataloader *processes* but not across
# threads -- and a serving layer that preprocesses on a thread pool would get
# silently corrupted tiles rather than an error.
_CLAHE_LOCAL = threading.local()


def _clahe_op():
    op = getattr(_CLAHE_LOCAL, "op", None)
    if op is None:
        op = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 8))
        _CLAHE_LOCAL.op = op
    return op


def _to_unit(x: np.ndarray) -> np.ndarray:
    """uint8 or float -> float32 in [-1, 1]."""
    return (x.astype(np.float32) / 127.5) - 1.0


def luma(rgb: np.ndarray) -> np.ndarray:
    return _to_unit(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))


def clahe(rgb: np.ndarray) -> np.ndarray:
    return _to_unit(_clahe_op().apply(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)))


def specular_free(rgb: np.ndarray) -> np.ndarray:
    """Dichromatic specular removal, then back to one channel.

    A specular reflection off polycarbonate is near-neutral, so it contributes
    roughly equally to R, G and B.  The per-pixel channel minimum is therefore
    a good estimate of it; subtracting it leaves the diffuse body colour, which
    is where the lit/unlit distinction lives.
    """
    f = rgb.astype(np.float32)
    spec = f.min(axis=2, keepdims=True)
    diffuse = f - spec
    g = diffuse.mean(axis=2)
    # Floored at 8 grey levels for the same reason the other views are: a dark
    # or flat crop would otherwise be divided by almost nothing.
    hi = max(float(np.percentile(g, 99)), 8.0)
    return np.clip(g / hi, 0.0, 1.0) * 2.0 - 1.0


def lab_a(rgb: np.ndarray) -> np.ndarray:
    """CIELAB a*: the green-magenta axis, where green panels keep separating.

    Rescaled by its own robust spread rather than the nominal 0..255 range.
    A green display occupies a narrow band of a*, so the raw channel arrives
    with roughly a tenth the standard deviation of the other views -- and a
    gate that compares views on equal footing would simply learn to ignore it.
    Centring on the median and dividing by the 1-99 percentile spread puts the
    chroma signal on the same scale as the rest without inventing any.
    """
    a = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 1].astype(np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    spread = max(float(hi - lo), 2.0)  # 2 LAB units: below this it is noise
    return np.clip((a - float(np.median(a))) / (spread * 0.5), -1.0, 1.0)


def _skew(x: np.ndarray) -> float:
    """Third standardised moment.  Cheaper than importing scipy for one line."""
    m = float(x.mean())
    c = x - m
    v = float((c * c).mean())
    if v < 1e-12:
        return 0.0
    return float((c**3).mean() / (v**1.5))


def ink(rgb: np.ndarray, ksize: int = 0) -> np.ndarray:
    """Signed distance from the local panel level, polarity-normalised.

    The local background is a median over a window wide enough to span a
    stroke but not a whole digit.  Subtracting it gives a signed map, and the
    sign is then chosen so strokes come out *positive* whether the display is
    reflective (dark digits on light glass) or emissive (light digits on dark
    glass).  That is the whole point of the view: the backbone should see one
    convention, not two.

    **The polarity is decided by the skew of the map, not by its extremes.**
    The previous rule compared ``max - median`` against ``median - min``, which
    lets two single pixels decide the sign of the entire image -- one specular
    dot at 255, or one dead pixel at 0.  Measured over 600 real crops it
    disagreed with a robust percentile version on 15 % of them, and neither was
    right: scored by whether the normalised map ends up positively skewed, as
    it must when strokes are a bright minority, min/max got 58 % and
    percentiles 52 %.

    Skew answers the question directly rather than by proxy.  Strokes occupy a
    minority of pixels, so the correct orientation is whichever one puts that
    minority on the positive tail -- and choosing it by the sign of the skew
    makes the result positively skewed **by construction**: 100 % of the same
    600 crops, mean skew 1.09 against 0.26.
    """
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if ksize <= 0:
        ksize = max(3, (min(g.shape[:2]) // 6) | 1)
    bg = cv2.medianBlur(g, min(ksize, 31))
    d = bg.astype(np.float32) - g.astype(np.float32)
    # 4 grey levels: a flat crop carries only sensor noise, and dividing it by
    # its own 99th percentile would stretch that noise to full scale.
    scale = max(float(np.percentile(np.abs(d), 99)), 4.0)
    out = np.clip(d / scale, -1.0, 1.0)
    # Decided on the *finished* map, not on `d`.  Clipping truncates the strong
    # stroke tail more than the background one, so a sign chosen beforehand can
    # be undone by the clip -- measured at 88.8% correct that way against
    # 100% here.
    return -out if _skew(out.ravel()) < 0.0 else out


def _robust_unit(x: np.ndarray, floor: float = 1.0) -> np.ndarray:
    """Centre on the 1-99 percentile band and map it to [-1, 1].

    Used by the views whose natural range depends on the image rather than on
    a fixed 0..255 scale.  A gate that compares views on equal footing would
    otherwise learn to ignore whichever one happens to arrive small.

    `floor` is a minimum spread **in the view's own units**, and it is what
    stops this from manufacturing signal.  An achromatic meter -- grey digits
    on grey glass, which is a large part of any real drop -- has a saturation
    channel that is zero everywhere but sensor noise.  Without a floor the
    1-99 band is then a couple of grey levels wide, the division blows that
    noise up to the full [-1, 1] range, and the gate is handed a view that
    looks informative and contains nothing.  With it, a flat channel stays
    flat and the gate can learn to ignore it.
    """
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    spread = max(float(hi - lo), float(floor))
    return np.clip((x - lo) / spread, 0.0, 1.0) * 2.0 - 1.0


def retinex(rgb: np.ndarray) -> np.ndarray:
    """Multi-scale retinex: the illumination field divided out.

    The image model is ``I = R * L``, so ``log I - log blur(I)`` estimates
    ``log R`` directly.  Three scales rather than one because single-scale
    retinex halos at the wrong scale and the right scale is not knowable per
    crop -- the standard fix, and it costs two more blurs.
    """
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) + 1.0
    h = float(rgb.shape[0])
    out = np.zeros_like(g)
    for sigma in (h / 10.0, h / 3.0, h * 1.2):
        out += np.log(g) - np.log(cv2.GaussianBlur(g, (0, 0), max(sigma, 2.0)) + 1e-3)
    # 0.15 log units: below this the crop is flat and there is nothing to
    # normalise, so amplifying it would only amplify sensor noise.
    return _robust_unit(out / 3.0, floor=0.15)


def saturation(rgb: np.ndarray) -> np.ndarray:
    """HSV S -- a glare mask, not another view of the glare.

    A specular reflection takes the illuminant's colour, which is close to
    neutral, so it arrives *desaturated* while the panel behind it does not.
    That makes S complementary to `specular_free` rather than a restatement of
    it: one removes the highlight, the other says where it was.
    """
    # 10 of 255: an achromatic display has no saturation signal at all, and
    # stretching its noise to full scale is worse than handing over a flat view.
    return _robust_unit(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1].astype(np.float32), floor=10.0
    )


def lab_b(rgb: np.ndarray) -> np.ndarray:
    """CIELAB b*: the blue-yellow axis.

    `lab_a` separates green and magenta panels and does nothing for amber,
    orange or cyan ones, which are a large part of this corpus.  Scaled by its
    own robust spread for the same reason a* is.
    """
    b = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 2].astype(np.float32)
    lo, hi = np.percentile(b, 1), np.percentile(b, 99)
    spread = max(float(hi - lo), 2.0)
    return np.clip((b - float(np.median(b))) / (spread * 0.5), -1.0, 1.0)


def local_contrast(rgb: np.ndarray, ksize: int = 0) -> np.ndarray:
    """(I - mu) / (sigma + eps) over a local window.

    Divides out local *gain* as well as local offset.  `ink` subtracts the
    background and leaves the contrast alone, so a crop that is washed out at
    one end and normal at the other still reaches the backbone with two
    different contrasts; this one does not.  The epsilon is in grey levels and
    stops flat regions from being amplified into noise.
    """
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if ksize <= 0:
        ksize = max(3, (min(g.shape[:2]) // 4) | 1)
    mu = cv2.blur(g, (ksize, ksize))
    var = np.maximum(cv2.blur(g * g, (ksize, ksize)) - mu * mu, 0.0)
    return np.clip((g - mu) / (np.sqrt(var) + 6.0), -1.0, 1.0)


_BUILDERS = {
    "luma": luma,
    "clahe": clahe,
    "specular_free": specular_free,
    "lab_a": lab_a,
    "ink": ink,
    "retinex": retinex,
    "saturation": saturation,
    "lab_b": lab_b,
    "local_contrast": local_contrast,
}


def build_views(rgb: np.ndarray, names: Sequence[str] = VIEW_NAMES) -> np.ndarray:
    """RGB canvas -> (V, H, W) float32 stack, one plane per view."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected an RGB canvas, got shape {rgb.shape}")
    planes: list[np.ndarray] = []
    for n in names:
        fn = _BUILDERS.get(n)
        if fn is None:
            raise ValueError(f"unknown view {n!r}; expected one of {VIEW_NAMES}")
        planes.append(fn(rgb))
    return np.ascontiguousarray(np.stack(planes, axis=0).astype(np.float32))
