"""Put the model's edit back into the original photo so only the changed area differs.

Editing models redraw the whole picture at about 1 megapixel, so even areas the instruction did not
touch (your face, the background) come back slightly different and lower resolution. This module
finds what actually changed, matches the edit's colours and film grain to the original, and blends
only that area into the full-resolution original. Everything else stays pixel-identical.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

# Colour difference (0-255 scale, after a light blur) above which a pixel counts as edited.
# Re-rendered but unchanged areas typically differ by under 8; real edits by 30 or more.
CHANGE_THRESHOLD = 18.0
# Above this share of the picture, treat the edit as global (e.g. "make it night") and keep it whole.
GLOBAL_EDIT_FRACTION = 0.5


@dataclass
class Composite:
    image: Image.Image
    changed: float  # share of the photo that changed, 0..1
    mode: str  # "composited": only changed area blended in; "full": whole edit kept; "unchanged"
    area: Image.Image | None = None  # "L" mask, size of the photo: where the edit was blended in


def _rgb(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32)


def _gray(a: np.ndarray) -> np.ndarray:
    return a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Translate an HxWxC array, repeating edge pixels into the gap."""
    h, w = a.shape[:2]
    pad = ((abs(dy), abs(dy)), (abs(dx), abs(dx))) + ((0, 0),) * (a.ndim - 2)
    p = np.pad(a, pad, mode="edge")
    y0, x0 = abs(dy) - dy, abs(dx) - dx
    return p[y0 : y0 + h, x0 : x0 + w]


def estimate_shift(ref: np.ndarray, moved: np.ndarray, max_shift: int) -> tuple[int, int]:
    """(dy, dx) such that _shift(moved, dy, dx) lines up with ref (phase correlation)."""
    a, b = _gray(ref), _gray(moved)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    fa = np.fft.rfft2((a - a.mean()) * win)
    fb = np.fft.rfft2((b - b.mean()) * win)
    cross = fa * np.conj(fb)
    cross /= np.abs(cross) + 1e-6
    corr = np.fft.irfft2(cross, s=a.shape)
    dy, dx = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = dy - a.shape[0] if dy > a.shape[0] // 2 else dy
    dx = dx - a.shape[1] if dx > a.shape[1] // 2 else dx
    if abs(dy) > max_shift or abs(dx) > max_shift:
        return 0, 0
    return int(dy), int(dx)


def _blur(a: np.ndarray, radius: float) -> np.ndarray:
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return np.asarray(img.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)


def _gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    """Small-radius Gaussian blur over the first two axes, in float (no 8-bit rounding)."""
    r = max(1, int(3 * sigma + 0.5))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype(np.float32)
    k /= k.sum()
    out = a.astype(np.float32)
    for axis in (0, 1):
        pad = [(r, r) if i == axis else (0, 0) for i in range(out.ndim)]
        p = np.pad(out, pad, mode="reflect")
        acc = np.zeros_like(out)
        for i, w in enumerate(k):
            acc += w * np.take(p, np.arange(i, i + out.shape[axis]), axis=axis)
        out = acc
    return out


def _soft(mask: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian-blur a 0..1 mask."""
    img = Image.fromarray(np.clip(mask * 255, 0, 255).astype(np.uint8), "L")
    return np.asarray(img.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255.0


def change_mask(ref: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels the edit really changed, cleaned of speckles and pinholes."""
    scale = min(ref.shape[:2])
    diff = np.sqrt(((_blur(ref, 1.5) - _blur(out, 1.5)) ** 2).mean(axis=2))
    raw = (diff > CHANGE_THRESHOLD).astype(np.float32)
    # Blur-and-threshold removes isolated specks (re-rendered texture) and fills small holes.
    return _soft(raw, max(2.0, scale * 0.006)) > 0.35


def match_colors(out: np.ndarray, ref: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Per-channel gain/offset so the edit's untouched area matches the original's colours."""
    if where.sum() < 2000:
        return out
    o, r = out[where], ref[where]
    mo, so = o.mean(0), o.std(0) + 1e-3
    mr, sr = r.mean(0), r.std(0) + 1e-3
    gain = sr / so
    if np.any(np.abs(mo - mr) > 25) or np.any(gain < 0.75) or np.any(gain > 1.33):
        return out  # too different to be a rendering drift; leave it alone
    return np.clip((out - mo) * gain + mr, 0, 255)


def _noise_level(gray: np.ndarray, where: np.ndarray, block: int = 16) -> float | None:
    """Grain strength: spread of the fine detail in the flattest blocks inside `where`.

    Flat areas (skin, walls, sky) hold almost nothing but sensor noise, so the quietest blocks
    measure the grain without being fooled by texture or edges.
    """
    hp = gray - _gauss(gray, 1.0)
    h, w = (gray.shape[0] // block) * block, (gray.shape[1] // block) * block
    if h == 0 or w == 0:
        return None
    hb = hp[:h, :w].reshape(h // block, block, w // block, block)
    inside = where[:h, :w].reshape(h // block, block, w // block, block).all(axis=(1, 3))
    if inside.sum() < 24:
        return None
    return float(np.percentile(hb.std(axis=(1, 3))[inside], 15))


def match_grain(edited: np.ndarray, edited_area: np.ndarray, target: float | None, seed: int = 0) -> np.ndarray:
    """Add grain to `edited` (RGB float) until its `edited_area` is as noisy as `target`.

    Generated pixels are unnaturally clean; next to a real photo's grain they look pasted on and
    plastic. `target` is the photo's grain as measured by _noise_level.
    """
    have = _noise_level(_gray(edited), edited_area)
    if target is None or have is None or target <= have + 0.3:
        return edited
    need = min(float(np.sqrt(target**2 - have**2)), 14.0)
    rng = np.random.default_rng(seed)
    h, w = edited.shape[:2]
    # Mostly brightness grain with a little colour, slightly soft like a real sensor after processing.
    noise = rng.standard_normal((h, w, 1), np.float32) + 0.35 * rng.standard_normal((h, w, 3), np.float32)
    noise = _gauss(noise, 0.5)
    unit = _noise_level(_gray(noise), np.ones((h, w), bool))
    if not unit:
        return edited
    return np.clip(edited + noise * (need / unit), 0, 255)


def grow_mask(mask: Image.Image, fraction: float) -> Image.Image:
    """Grow a white-on-black "L" mask by `fraction` of the photo's shorter side."""
    m = np.asarray(mask.convert("L"), np.float32) / 255.0
    radius = max(1.0, fraction * min(mask.size))
    grown = _soft((m > 0.5).astype(np.float32), radius) > 0.05
    return Image.fromarray((grown * 255).astype(np.uint8), "L")


def composite(
    original: Image.Image,
    edited: Image.Image,
    box: tuple[int, int, int, int] | None = None,
    allowed: Image.Image | None = None,
    keep_untouched: bool = True,
    grain: bool = True,
) -> Composite:
    """Blend `edited` (the model's output for `box` of `original`) back into `original`.

    allowed: optional "L" mask the size of `original`; only white areas may change.
    grain: add film grain to the edited area to match the photo around it.
    """
    original = original.convert("RGB")
    W, H = original.size
    box = box or (0, 0, W, H)
    region = original.crop(box)
    rw, rh = region.size
    ew, eh = edited.size

    if not keep_untouched and allowed is None:
        return Composite(edited.convert("RGB").resize((W, H), Image.LANCZOS) if box == (0, 0, W, H)
                         else _paste_full(original, edited, box), 1.0, "full")

    # Compare at the model's resolution.
    ref = _rgb(region.resize((ew, eh), Image.LANCZOS))
    out = _rgb(edited)
    dy, dx = estimate_shift(ref, out, max_shift=max(2, int(0.03 * min(ew, eh))))
    if dy or dx:
        out = _shift(out, dy, dx)

    paint = None
    if allowed is not None:
        a = allowed.convert("L").crop(box).resize((ew, eh), Image.BILINEAR)
        paint = np.asarray(a, dtype=np.float32) / 255.0

    first = change_mask(ref, out)
    if paint is None and first.mean() > GLOBAL_EDIT_FRACTION:
        # A global change (lighting, style, background swap...): keep the model's whole picture.
        return Composite(edited.convert("RGB").resize((W, H), Image.LANCZOS) if box == (0, 0, W, H)
                         else _paste_full(original, edited, box), float(first.mean()), "full")

    scale = min(ew, eh)
    untouched = _soft(first.astype(np.float32), scale * 0.02) < 0.05
    if paint is not None:
        untouched &= paint < 0.5
    out = match_colors(out, ref, untouched)

    changed = change_mask(ref, out).astype(np.float32)
    # Grow the mask a little so edges, hems and contact shadows come along, then feather it.
    grown = _soft(changed, scale * 0.012) > 0.08
    mask = _soft(grown.astype(np.float32), scale * 0.008)
    if paint is not None:
        mask *= _soft((paint > 0.5).astype(np.float32), scale * 0.006)

    changed_share = float((mask > 0.5).mean()) * (rw * rh) / (W * H)
    if mask.max() < 0.02:
        return Composite(original.copy(), 0.0, "unchanged")

    # Bring the edit and the mask up to the original's resolution and blend.
    up = Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8)).resize((rw, rh), Image.LANCZOS)
    factor = rw / ew
    if factor > 1.4:
        # Upscaled pixels look soft next to the untouched original; restore a little crispness.
        up = up.filter(ImageFilter.UnsharpMask(radius=min(3.0, 0.7 * factor), percent=45, threshold=2))
    m = Image.fromarray((mask * 255).astype(np.uint8), "L").resize((rw, rh), Image.BILINEAR)
    m_full = np.asarray(m, dtype=np.float32) / 255.0
    region_arr, up_arr = _rgb(region), _rgb(up)
    bb = m.point(lambda v: 255 if v > 2 else 0).getbbox()
    if grain and bb:
        x0, y0, x1, y1 = bb
        target = _noise_level(_gray(region_arr), m_full < 0.01)
        up_arr[y0:y1, x0:x1] = match_grain(up_arr[y0:y1, x0:x1], m_full[y0:y1, x0:x1] > 0.9, target)
    m_arr = m_full[..., None]
    blended = region_arr * (1 - m_arr) + up_arr * m_arr
    result = original.copy()
    result.paste(Image.fromarray(np.clip(blended + 0.5, 0, 255).astype(np.uint8)), box[:2])
    area = Image.new("L", (W, H), 0)
    area.paste(m, box[:2])
    return Composite(result, changed_share, "composited", area)


def _paste_full(original: Image.Image, edited: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    result = original.copy()
    result.paste(edited.convert("RGB").resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS), box[:2])
    return result


def crop_box_for(mask: Image.Image, pad: float = 0.35, min_side: float = 0.35) -> tuple[int, int, int, int] | None:
    """Region around the painted area, with context, to edit at higher resolution."""
    W, H = mask.size
    bbox = mask.convert("L").point(lambda v: 255 if v > 127 else 0).getbbox()
    if not bbox:
        return None
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    # Pad for context, and never crop tighter than min_side of the photo so the model sees enough.
    w2 = max(w * (1 + 2 * pad), W * min_side)
    h2 = max(h * (1 + 2 * pad), H * min_side)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(max(0, min(cx - w2 / 2, W - w2)))
    top = int(max(0, min(cy - h2 / 2, H - h2)))
    right = int(min(W, left + w2))
    bottom = int(min(H, top + h2))
    return left, top, right, bottom
