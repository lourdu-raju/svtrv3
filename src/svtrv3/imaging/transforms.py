"""Preprocessing (MSR fit-pad) and augmentation tuned for digital meter displays.

Geometry is passed in explicitly rather than read from process-global state.
``fit_pad`` must stay identical between training and serving -- the views are
computed on its output, padding included.

The augmentation set here is derived from what the literature reports actually
breaks seven-segment recognition in the field, not from a generic image-classifier
recipe.  Documented failure modes for LCD/LED meter capture are: specular
reflection off the enclosure, contrast collapse at oblique viewing angles, low
*and* high contrast, segment bleeding, non-uniform illumination, lens blur,
camera auto-exposure swings, and day-versus-night capture.  Recognizers that
score well on clean crops (PARSeq among them) are reported to degrade
specifically under glare, so glare is modelled explicitly rather than
approximated by brightness jitter.

Meters are commonly sealed in a transparent enclosure and their LCDs have a
narrow vertical viewing cone, which makes two of these dominant in field
photos: a specular hotspot from the cover, and washed-out contrast when the
meter is photographed from below or above.

One thing deliberately *not* modelled: erasing a segment.  Removing the lower-left
segment of an 8 turns it into a 9 while the label still reads 8, which teaches
the model to hallucinate.  `segment_fade` attenuates a segment instead of
deleting it, so the model learns to read a faint-but-present stroke -- the real
failure -- without ever being trained against a wrong label.
"""

from __future__ import annotations

import random
from functools import partial
from typing import Any

import cv2
import numpy as np

_PAD_MODES = {
    "edge": cv2.BORDER_REPLICATE,
    "reflect": cv2.BORDER_REFLECT_101,
    "black": cv2.BORDER_CONSTANT,
}


def require_rgb(image: np.ndarray, where: str) -> np.ndarray:
    """Reject anything but a uint8 HxWx3 array, saying how to convert it.

    Greyscale and RGBA arrays are refused rather than converted: silently
    guessing the channel order (grey, BGRA, RGBA) would change readings without
    the caller knowing.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"{where}: expected a numpy RGB array, got {type(image).__name__}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"{where}: expected a 3-channel RGB image of shape (H, W, 3), got shape "
            f"{image.shape}. {_shape_hint(image)} This engine is RGB-only end to end."
        )
    if image.dtype != np.uint8:
        raise ValueError(
            f"{where}: expected a uint8 RGB image with values 0-255, got dtype {image.dtype}. "
            "Scale to 0-255 and convert with image.astype(np.uint8)."
        )
    if min(image.shape[:2]) < 1:
        raise ValueError(f"{where}: expected a non-empty uint8 RGB image, got shape {image.shape}")
    if image.shape[0] * image.shape[1] > 16_777_216:
        raise ValueError(f"{where}: crop exceeds the 16-megapixel budget")
    return image


def _shape_hint(image: np.ndarray) -> str:
    """The conversion a caller most likely needs for a wrongly shaped array."""
    if image.ndim == 2:
        return "Greyscale input: convert with cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)."
    if image.ndim == 3 and image.shape[2] == 4:
        return "Four channels: drop alpha with image[..., :3] (cv2.COLOR_BGRA2RGB for OpenCV)."
    if image.ndim == 4:
        return "A stacked batch: pass a list of crops, one array per crop."
    return "Pass one crop as height x width x 3."


# --------------------------------------------------------------- resize / pad


def fit_pad(
    image: np.ndarray, target_h: int = 64, target_w: int = 288, pad_mode: str = "edge", **_
) -> np.ndarray:
    """Aspect-preserving resize centred on a padded canvas.

    Unlike a plain stretch this keeps digit shapes and the decimal boundary
    undistorted.  `pad_mode` defaults to edge replication: a digital register is
    photographed against light LCD glass or a dark LED window, and a hard black
    border against light glass reads like an extra stroke.
    """
    require_rgb(image, "fit_pad")
    h, w = image.shape[:2]
    s = min(target_h / max(h, 1), target_w / max(w, 1))
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (nw, nh), interpolation=interp)

    top = (target_h - nh) // 2
    left = (target_w - nw) // 2
    return cv2.copyMakeBorder(
        resized,
        top,
        target_h - nh - top,
        left,
        target_w - nw - left,
        _PAD_MODES.get(pad_mode, cv2.BORDER_REPLICATE),
        value=0,
    )


# ------------------------------------------------- display-specific corruption


# Below this, `build_dataset_v1.py` grades a crop's digits unreadable and
# quarantines it.  The same number is the right floor for augmentation: an
# augmented sample the dataset builder would have thrown away is a sample whose
# label asserts digits the image no longer shows.
DEAD_RANGE: float = 30.0


def _band_range(image: np.ndarray, nx: int = 6) -> float:
    """Lowest robust dynamic range over nx horizontal bands (~one digit group).

    A global range statistic misses exactly the failure that matters: a glare
    hotspot can wipe out two digits while the untouched rest of the register
    keeps the global spread wide.  Scoring the *worst* band catches that.
    """
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    step = max(1, grey.shape[1] // nx)
    bands = (grey[:, i * step : (i + 1) * step] for i in range(nx))
    return min(float(np.percentile(b, 98) - np.percentile(b, 2)) for b in bands if b.size)


def keep_legible(
    original: np.ndarray, augmented: np.ndarray, floor: float = DEAD_RANGE
) -> np.ndarray:
    """Blend an augmentation back until every digit group is still readable.

    The rule this module states in its own docstring -- augmentation attenuates,
    it never erases, because a label asserting a digit the image no longer
    contains trains the model to hallucinate -- was enforced only by
    `segment_fade`, which can guarantee it by construction.  `glare` and
    `viewing_angle_washout` cannot: how much contrast they destroy depends on
    the image they are handed, and unchecked they can leave a digit group
    below `DEAD_RANGE`.

    A sample already below the floor before augmentation is passed through
    unchanged: that one is the dataset's problem, and clamping it here would
    silently disable the augmentation for the hardest inputs.
    """
    if _band_range(original) < floor:
        return augmented
    for alpha in (1.0, 0.6, 0.3):
        blended = (
            augmented
            if alpha == 1.0
            else cv2.addWeighted(augmented, alpha, original, 1.0 - alpha, 0.0)
        )
        if _band_range(blended) >= floor:
            return blended
    return original


def glare(image: np.ndarray, **_) -> np.ndarray:
    """Specular hotspot from the meter's transparent cover.

    A reflection is not "brighter pixels" -- it *saturates*, destroying the
    contrast between lit and unlit segments underneath it.  This draws a soft
    elliptical highlight that clips to white at the core, which is what a sun or
    flash reflection off polycarbonate actually does.
    """
    h, w = image.shape[:2]
    out = image.astype(np.float32)

    # Scale the hotspot to the headroom that actually exists above the panel,
    # rather than adding a fixed 90-200 regardless.  A bright LCD has little
    # room left before clipping, so a fixed addition saturates a whole digit
    # group to pure white.  Taking
    # the p90 as the panel level makes a dim display glare hard and a bright one
    # glare gently, which is also what a camera does.
    headroom = max(20.0, 255.0 - float(np.percentile(out, 90)))

    for _ in range(random.randint(1, 2)):
        cx, cy = random.uniform(0.1, 0.9) * w, random.uniform(0.1, 0.9) * h
        # Wide and shallow: cover reflections streak along the glass, they are
        # rarely circular.  The major axis is capped well under half the width
        # so one blob cannot span the whole register.
        ax = random.uniform(0.08, 0.26) * w
        ay = random.uniform(0.25, 0.90) * h
        ang = random.uniform(-25, 25)

        mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mask, (int(cx), int(cy)), (int(ax), int(ay)), ang, 0, 360, 1.0, -1)
        blur_k = max(3, (int(min(ax, ay)) // 2) * 2 + 1)
        mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)
        out += mask[..., None] * headroom * random.uniform(0.55, 1.0)

    return keep_legible(image, np.clip(out, 0, 255).astype(np.uint8))


def segment_fade(image: np.ndarray, **_) -> np.ndarray:
    """Attenuate a thin segment-shaped bar toward the local background.

    Simulates an aging LCD or a weak drive voltage, where a segment is present
    but faint.  It never erases: `alpha` stays below 1 so the stroke survives at
    reduced contrast and the label remains true.
    """
    h, w = image.shape[:2]
    out = image.astype(np.float32)

    for _ in range(random.randint(1, 3)):
        horizontal = random.random() < 0.5
        if horizontal:
            bh = max(2, int(h * random.uniform(0.05, 0.12)))
            bw = max(4, int(w * random.uniform(0.03, 0.07)))
        else:
            bh = max(4, int(h * random.uniform(0.20, 0.40)))
            bw = max(2, int(w * random.uniform(0.010, 0.025)))
        y0 = random.randint(0, max(0, h - bh))
        x0 = random.randint(0, max(0, w - bw))

        patch = out[y0 : y0 + bh, x0 : x0 + bw]
        # Fade toward the median of the surrounding area, not toward black --
        # an unlit LCD segment takes the panel's colour, it does not go dark.
        bg = float(np.median(out[max(0, y0 - bh) : y0 + 2 * bh, max(0, x0 - bw) : x0 + 2 * bw]))
        alpha = random.uniform(0.35, 0.75)
        out[y0 : y0 + bh, x0 : x0 + bw] = patch * alpha + bg * (1.0 - alpha)

    return np.clip(out, 0, 255).astype(np.uint8)


def backlight_bloom(image: np.ndarray, **_) -> np.ndarray:
    """Segment 'bleeding': strokes spread outward and thin gaps start to close.

    Polarity matters, and getting it wrong makes this a no-op.  An emissive
    display (LED, or an LCD with the backlight on at night) has strokes brighter
    than the panel, and light bleeds *out* of them.  A reflective LCD in daylight
    has dark strokes on light glass, and it is the dark stroke that spreads.
    The panel level is taken as the median; whichever tail lies further from it
    decides which way the bleed runs.
    """
    k = random.choice([5, 7, 9, 11])
    img = image.astype(np.float32)
    blurred = cv2.GaussianBlur(image, (k, k), 0).astype(np.float32)
    strength = random.uniform(0.35, 0.75)

    panel = float(np.median(img))
    emissive = (float(img.max()) - panel) > (panel - float(img.min()))
    if emissive:
        out = img + strength * np.maximum(blurred - img, 0)
    else:
        out = img - strength * np.maximum(img - blurred, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def viewing_angle_washout(image: np.ndarray, **_) -> np.ndarray:
    """Contrast collapse past the LCD's viewing cone.

    Beyond its vertical viewing cone a twisted-nematic LCD greys out and can
    partially invert.  Modelled as a strong contrast
    compression around a shifted midpoint, applied as a vertical gradient so one
    end of the register washes out more than the other -- which is what a photo
    taken from below looks like.
    """
    h, w = image.shape[:2]
    out = image.astype(np.float32)
    # An upper bound starting at 0.0 would allow a contrast multiplier of
    # exactly zero, which flattens that end of the gradient to a single grey
    # value and erases every digit in it while the label still lists them.  0.22
    # keeps the viewing-cone effect severe -- contrast still collapses to under
    # a quarter -- without reaching the degenerate case.
    lo, hi = random.uniform(0.35, 0.7), random.uniform(0.22, 0.45)
    ramp = np.linspace(lo, hi, h, dtype=np.float32)
    if random.random() < 0.5:
        ramp = ramp[::-1]
    contrast = ramp[:, None, None]
    mid = float(out.mean())
    out = (out - mid) * contrast + mid + random.uniform(-15, 15)
    return keep_legible(image, np.clip(out, 0, 255).astype(np.uint8))


def moire(image: np.ndarray, **_) -> np.ndarray:
    """Fine periodic interference from photographing a pixel/segment grid."""
    h, w = image.shape[:2]
    period = random.uniform(2.5, 6.0)
    ang = random.uniform(0, np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    phase = (xx * np.cos(ang) + yy * np.sin(ang)) * (2 * np.pi / period)
    pattern = np.sin(phase) * random.uniform(6, 18)
    return np.clip(image.astype(np.float32) + pattern[..., None], 0, 255).astype(np.uint8)


def detector_jitter(
    image: np.ndarray,
    grow_max: float = 0.10,
    shrink_max: float = 0.035,
    shift_max: float = 0.04,
    **_,
) -> np.ndarray:
    """Re-frame the crop as a slightly different detector box would have.

    Serving crops are a detector box whose edges move with the meter, the angle
    and the light, but training crops usually come from one detector at one
    threshold -- so without this the model never has to tolerate that variation
    and learns one framing rather than the register itself.

    Padding the box at serving time makes this worse, not better (it moves the
    input further from what the model trained on).  Covering the variation in
    training is what removes the dependence.

    Expansion replicates the border rather than inventing one, matching
    `fit_pad`'s `edge` default: a hard black frame against light LCD glass reads
    like an extra stroke.  Contraction is capped at roughly a third of the
    expansion on purpose -- cropping inward can cut a digit off while the label
    still lists it, which is the hallucination this module refuses to teach.
    """
    h, w = image.shape[:2]
    gx = random.uniform(-shrink_max, grow_max)
    gy = random.uniform(-shrink_max, grow_max)
    dx = random.uniform(-shift_max, shift_max) * w
    dy = random.uniform(-shift_max, shift_max) * h

    x1 = int(round(-gx * w + dx))
    y1 = int(round(-gy * h + dy))
    x2 = int(round(w + gx * w + dx))
    y2 = int(round(h + gy * h + dy))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return image

    # A negative coordinate means "expand past the original edge", which is a
    # border to add rather than a slice to take.
    pad_l, pad_t = max(0, -x1), max(0, -y1)
    pad_r, pad_b = max(0, x2 - w), max(0, y2 - h)
    if pad_l or pad_t or pad_r or pad_b:
        image = cv2.copyMakeBorder(image, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        x1 += pad_l
        x2 += pad_l
        y1 += pad_t
        y2 += pad_t

    out = image[max(0, y1) : y2, max(0, x1) : x2]
    return out if out.size else image


def _safe(make):
    """Albumentations renames arguments between majors; skip an op rather than
    crashing the whole pipeline on a version we did not pin."""
    try:
        return make()
    except Exception:
        return None


# ------------------------------------------------------------------ pipelines


def build_transforms(
    img_h: int,
    img_w: int,
    training: bool = True,
    aug_level: str = "digital",
    pad_mode: str = "edge",
    crop_jitter: float = 0.0,
):
    """Build the 3-channel pipeline.  Never flips: digit orientation is fixed."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    ops = []
    # Before fit_pad, because it re-frames the *raw* crop; afterwards the crop
    # has already been resized onto the canvas and the framing is fixed.
    if training and aug_level != "none" and crop_jitter > 0:
        jitter = _safe(
            lambda: A.Lambda(
                image=partial(
                    detector_jitter,
                    grow_max=crop_jitter,
                    shrink_max=crop_jitter / 3.0,
                    shift_max=crop_jitter * 0.4,
                ),
                name="detector_jitter",
                p=0.5,
            )
        )
        if jitter is not None:
            ops.append(jitter)

    ops.append(
        A.Lambda(
            image=partial(fit_pad, target_h=img_h, target_w=img_w, pad_mode=pad_mode),
            name="fit_pad",
        )
    )

    if training and aug_level != "none":
        # Display-specific corruptions first, on the un-normalized image.  Only
        # one display effect per sample: stacking glare on top of washout on top
        # of bloom produces images no camera would ever produce, and the model
        # wastes capacity on them.
        display = [
            _safe(lambda: A.Lambda(image=glare, name="glare", p=1.0)),
            _safe(lambda: A.Lambda(image=viewing_angle_washout, name="washout", p=1.0)),
            _safe(lambda: A.Lambda(image=backlight_bloom, name="bloom", p=1.0)),
            _safe(lambda: A.Lambda(image=segment_fade, name="segment_fade", p=1.0)),
            _safe(lambda: A.Lambda(image=moire, name="moire", p=1.0)),
        ]
        display = [d for d in display if d is not None]
        if display:
            ops.append(A.OneOf(display, p=0.65))

        # Geometry: a meter is photographed roughly square-on by a person
        # standing in front of it, so these stay modest.  Large rotations would
        # teach invariances the deployment never needs.  Replicated borders keep
        # geometric transforms from inventing black strokes around light LCDs.
        candidates = [
            lambda: A.Affine(
                scale=(0.92, 1.08),
                rotate=(-4, 4),
                shear=(-3, 3),
                translate_percent=(-0.03, 0.03),
                border_mode=cv2.BORDER_REPLICATE,
                p=0.4,
            ),
            lambda: A.Perspective(
                scale=(0.02, 0.05), keep_size=True, border_mode=cv2.BORDER_REPLICATE, p=0.25
            ),
            # Auto-exposure swing + day/night: this range is intentionally wider
            # than the analog engine's, which used +/-0.15.
            lambda: A.RandomBrightnessContrast(brightness_limit=0.35, contrast_limit=0.35, p=0.6),
            lambda: A.RandomGamma(gamma_limit=(65, 145), p=0.3),
            lambda: A.OneOf(
                [
                    A.MotionBlur(blur_limit=(3, 7)),
                    A.GaussianBlur(blur_limit=(3, 7)),
                    A.Defocus(radius=(1, 3)),
                ],
                p=0.3,
            ),
            _gauss_noise,
            lambda: A.ImageCompression(quality_range=(45, 92), p=0.25),
        ]
        if aug_level == "light":
            candidates = candidates[:4]
        ops.extend([t for t in (_safe(c) for c in candidates) if t is not None])

    ops.extend([A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)), ToTensorV2()])
    return A.Compose(ops)


def _gauss_noise():
    """Version-safe GaussNoise: albumentations >= 2.0 renamed ``var_limit``
    (absolute pixel range) to ``std_range`` (fraction of 255)."""
    import albumentations as A

    major = int(A.__version__.split(".")[0]) if getattr(A, "__version__", "2") != "unknown" else 2
    if major >= 2:
        return A.GaussNoise(std_range=(0.02, 0.10), p=0.25)
    return A.GaussNoise(var_limit=(5.0, 25.0), p=0.25)


def build_augmenter(
    bin_info: dict[str, Any],
    aug_level: str = "digital",
    pad_mode: str = "edge",
    crop_jitter: float = 0.0,
):
    """Training pipeline for one canvas: jitter -> fit_pad -> augment, uint8 out.

    `build_transforms` minus its Normalize/ToTensor tail: the views are computed
    *after* augmentation and do their own scaling, so normalising here would
    quietly halve the dynamic range they see.
    """
    import albumentations as A

    full = build_transforms(
        int(bin_info["height"]),
        int(bin_info["width"]),
        training=True,
        aug_level=aug_level,
        pad_mode=pad_mode,
        crop_jitter=crop_jitter,
    )
    return A.Compose(
        [t for t in full.transforms if type(t).__name__ not in ("Normalize", "ToTensorV2")]
    )


class PairedAugmenter:
    """Share spatial transforms, then corrupt only the input copy.

    The target is an ink map of the geometrically aligned original, not of a
    separately transformed image. Existing real-world glare is not ground-truth
    clean ink; this objective only supervises removal of added corruptions.
    """

    def __init__(self, info: dict[str, Any], aug_level: str, pad_mode: str, crop_jitter: float):
        import albumentations as A

        self.info, self.pad_mode = info, pad_mode
        self.crop_jitter = crop_jitter if aug_level != "none" else 0.0
        pipeline = build_augmenter(info, aug_level, pad_mode, crop_jitter=0.0)
        geometry = [t for t in pipeline.transforms if isinstance(t, (A.Affine, A.Perspective))]
        self.geometry = A.Compose(geometry)
        self.corruption = A.Compose([t for t in pipeline.transforms if t not in geometry])

    def set_random_seed(self, seed: int) -> None:
        for pipeline in (self.geometry, self.corruption):
            if hasattr(pipeline, "set_random_seed"):
                pipeline.set_random_seed(seed)

    def __call__(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
        import random

        if self.crop_jitter and random.random() < 0.5:
            image = detector_jitter(
                image,
                grow_max=self.crop_jitter,
                shrink_max=self.crop_jitter / 3.0,
                shift_max=self.crop_jitter * 0.4,
            )
        source_shape = image.shape[:2]
        canvas = fit_pad(image, int(self.info["height"]), int(self.info["width"]), self.pad_mode)
        clean = self.geometry(image=canvas)["image"]
        corrupt = self.corruption(image=clean.copy())["image"]
        return corrupt, clean, source_shape
