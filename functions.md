# Enhancement Methods — Code and Location Reference

This document explains **every enhancement method used in the project**, shows its exact code, and
gives its position (file + line numbers) in the repository. It is a companion to
[`README.md`](README.md), [`how_to_run.md`](how_to_run.md) and the final report.

All ten methods live in **`lp_enhance/methods.py`**. Each one

- takes a **2-D `uint8` grayscale image** (the project's BT.601 grayscale of the blurred LPBlur crop),
- returns a **`uint8` grayscale image of the same shape**,
- accepts its hyperparameters as **keyword arguments** (so tuning, evaluation, OCR, figures and the
  GUI can call every method the same way),
- is **deterministic** and does **not mutate** the input.

The frozen, validation-selected parameter values are stored in
[`configs/tuned_params.json`](configs/tuned_params.json) and are the defaults used by the pipeline
and by the GUI (`runner.py`).

> **Line numbers** refer to the delivered version of each file. Use the links such as
> [`lp_enhance/methods.py#L91-L94`](lp_enhance/methods.py#L91-L94) (GitHub-style) or search for the
> function name if your editor does not follow line anchors.

**Contents:** [1. Method map](#1-method-map) · [2. Shared building blocks](#2-shared-building-blocks) ·
[3. The ten methods](#3-the-ten-methods) · [4. Wiring into the project](#4-how-the-methods-are-wired-into-the-project) ·
[5. Tuning search spaces](#5-tuning-search-spaces-lp_enhancetuningpy) · [6. Complete line index](#6-complete-line-index) ·
[7. Adding a method](#7-adding-or-changing-a-method) · [8. Parameter reference](#8-parameter-quick-reference) ·
[9. See also](#9-see-also)

---

## 1. Method map

| # | Method (display name) | Registry key | Function | Lines in `methods.py` | Family |
| --- | --- | --- | --- | --- | --- |
| 1 | Histogram Eq. (HE) | `hist_eq` | `hist_eq_method` | 91–94 | point / global contrast |
| 2 | CLAHE | `clahe` | `clahe_method` | 100–115 | point / local contrast |
| 3 | Gamma correction | `gamma` | `gamma_method` | 124–136 | point / tone curve |
| 4 | Unsharp masking | `unsharp` | `unsharp_method` | 142–168 | spatial sharpening |
| 5 | Wiener deconvolution | `wiener` | `wiener_method` | 225–288 | frequency-domain restoration |
| 6 | Gaussian filtering | `gaussian` | `gaussian_method` | 294–308 | spatial smoothing |
| 7 | Median filtering | `median` | `median_method` | 311–317 | spatial, non-linear |
| 8 | Multi-scale Retinex | `msr` | `msr_method` | 323–365 | illumination normalisation |
| 9 | CLAHE + Unsharp | `clahe_unsharp` | `clahe_unsharp_method` | 371–383 | hybrid (composition) |
| 10 | **Proposed hybrid (GD-USM)** | `proposed` | `proposed_method` | 389–410 | hybrid (denoise → sharpen) |

Two additional **pseudo-methods** exist only in the dispatcher: `blur` (the blurred input baseline)
and `sharp` (the sharp reference / oracle). Both simply return a `uint8` copy of the input; see
`apply_method` at lines 458–476.

### Held-out test results (n = 180, frozen parameters)

From [`outputs/metrics_summary.csv`](outputs/metrics_summary.csv); higher SSIM/PSNR is better, lower
MSE/MAE is better. `blur` is the unprocessed baseline.

| Method | SSIM | PSNR (dB) | MSE | MAE | Mean runtime (ms) |
| --- | --- | --- | --- | --- | --- |
| `blur` (baseline) | 0.7564 | 25.367 | 433.82 | 13.479 | 0.00 |
| `hist_eq` | 0.4155 | 10.225 | 8082.10 | 69.742 | 0.06 |
| `clahe` | 0.7544 | 24.890 | 434.64 | 13.499 | 0.23 |
| `gamma` | 0.7568 | 24.999 | 435.14 | 13.661 | 0.08 |
| `unsharp` | 0.7564 | 25.367 | 433.82 | 13.479 | 0.38 |
| `wiener` | 0.7571 | 24.532 | 484.15 | 14.722 | 3.93 |
| `gaussian` | 0.7619 | 25.439 | 434.23 | 13.488 | 0.34 |
| `median` | 0.7605 | 25.424 | 434.60 | 13.488 | 1.63 |
| `msr` | 0.7066 | 24.425 | 517.10 | 15.668 | 30.55 |
| `clahe_unsharp` | 0.7544 | 24.890 | 434.64 | 13.499 | 0.69 |
| **`proposed`** | **0.7622** | **25.444** | **433.27** | **13.470** | **0.59** |

Validation scores (420 tune pairs) and the tuned parameters are listed in §8.

---

## 2. Shared building blocks

### 2.1 Method metadata — lines 28–72

`METHOD_LABELS`, `METHOD_ORDER` and `SHORT_LABELS` define the human-readable names, the display
order in every table/figure, and the compact labels used in dense panels.

```python
# lp_enhance/methods.py, lines 28–41
METHOD_LABELS: dict[str, str] = {
    "blur": "Blurred input (baseline)",
    "sharp": "Sharp reference (oracle)",
    "hist_eq": "Histogram Eq. (HE)",
    "clahe": "CLAHE",
    "gamma": "Gamma correction",
    "unsharp": "Unsharp masking",
    "wiener": "Wiener deconvolution",
    "gaussian": "Gaussian filtering",
    "median": "Median filtering",
    "msr": "Multi-scale Retinex",
    "clahe_unsharp": "CLAHE + Unsharp",
    "proposed": "Proposed hybrid (GD-USM)",
}
```

`METHOD_ORDER` (lines 44–56) is:

```python
["blur", "hist_eq", "clahe", "gamma", "unsharp", "wiener",
 "gaussian", "median", "msr", "clahe_unsharp", "proposed"]
```

`SHORT_LABELS` (lines 59–72) maps the same keys to short names (`HE`, `CLAHE`, `Gamma`, `Unsharp`,
`Wiener`, `Gaussian`, `Median`, `MSR`, `CLAHE+USM`, `Proposed`).

### 2.2 Input / output guards — lines 75–85

Every method funnels its input through `_check_gray` and its float output through `_to_uint8`, so
the public contract (2-D, `uint8`, same shape, range 0–255) is enforced in one place.

```python
# lp_enhance/methods.py, lines 75–85
def _check_gray(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return arr


def _to_uint8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)
```

`_check_gray` also means the GUI can feed a float image and still get a valid `uint8` result.

### 2.3 Linear-motion PSF — lines 174–222

`motion_psf` is the kernel used by the Wiener method. It approximates the continuous integral of a
camera moving along a straight segment: the segment is sampled at sub-pixel resolution and each
sample is splatted bilinearly onto the pixel grid. The result is normalised to sum 1 and is
centrally symmetric (a 180° rotation leaves it unchanged).

```python
# lp_enhance/methods.py, lines 174–222
def motion_psf(length: float, angle_deg: float = 0.0) -> np.ndarray:
    """Create a normalised, anti-aliased linear-motion point-spread function.

    The kernel approximates the continuous integral of a camera moving along
    a straight line segment of ``length`` pixels.  The segment is sampled at
    sub-pixel resolution and each sample is splatted bilinearly on the pixel
    grid, giving smooth, fractional-pixel kernels that are symmetric under a
    180-degree rotation.

    Parameters
    ----------
    length:
        Motion length in pixels along the blur direction.  Values <= 1 return
        a 1 x 1 delta kernel (no motion).
    angle_deg:
        Motion direction in the image plane (degrees, 0 = horizontal,
        positive values rotate clockwise because the y-axis points down).
        Because the PSF is centrally symmetric, +a and -a are mirror images.
    """

    length = float(length)
    angle_deg = float(angle_deg)
    if length <= 1.0:
        return np.ones((1, 1), dtype=np.float32)

    theta = math.radians(angle_deg)
    half_x = 0.5 * length * math.cos(theta)
    half_y = 0.5 * length * math.sin(theta)
    radius = int(math.ceil(max(abs(half_x), abs(half_y)))) + 1
    size = 2 * radius + 1
    center = float(radius)

    kernel = np.zeros((size, size), dtype=np.float64)
    n_samples = max(64, int(math.ceil(length * 64)))
    offsets = np.linspace(-1.0, 1.0, n_samples)
    xs = center + offsets * half_x
    ys = center + offsets * half_y
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    fx = xs - x0
    fy = ys - y0
    weights = 1.0 / n_samples
    for dy, wy in ((0, 1.0 - fy), (1, fy)):
        for dx, wx in ((0, 1.0 - fx), (1, fx)):
            np.add.at(kernel, (y0 + dy, x0 + dx), weights * wy * wx)
    total = float(kernel.sum())
    if total <= 0:
        return np.ones((1, 1), dtype=np.float32)
    return (kernel / total).astype(np.float32)
```

Properties verified by `tests/test_methods.py::test_motion_psf_properties` (lines 122–137): `float32`,
odd square shape, non-negative, sums to 1, centrally symmetric, and `length <= 1` gives a 1×1 delta.

### 2.4 Registry, defaults and dispatcher — lines 414–476

```python
# lp_enhance/methods.py, lines 414–425
METHOD_REGISTRY: dict[str, Callable[..., np.ndarray]] = {
    "hist_eq": hist_eq_method,
    "clahe": clahe_method,
    "gamma": gamma_method,
    "unsharp": unsharp_method,
    "wiener": wiener_method,
    "gaussian": gaussian_method,
    "median": median_method,
    "msr": msr_method,
    "clahe_unsharp": clahe_unsharp_method,
    "proposed": proposed_method,
}
```

```python
# lp_enhance/methods.py, lines 458–476
def apply_method(name: str, image: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Apply a registered enhancement method to one grayscale image.

    Parameters omitted from ``params`` fall back to :data:`DEFAULT_PARAMS`.
    Identity methods ``"blur"`` and ``"sharp"`` simply return a uint8 copy.
    """

    img = _check_gray(image)
    if name in {"blur", "sharp"}:
        return img.copy()
    if name not in METHOD_REGISTRY:
        raise KeyError(f"Unknown method '{name}'. Available: {sorted(METHOD_REGISTRY)}")
    merged = dict(DEFAULT_PARAMS[name])
    if params:
        unknown = set(params) - set(merged)
        if unknown:
            raise ValueError(f"Unknown parameter(s) for {name}: {sorted(unknown)}")
        merged.update(params)
    return _check_gray(METHOD_REGISTRY[name](img, **merged))
```

`DEFAULT_PARAMS` (lines 428–455) is the fallback table used when a method is called without tuned
parameters. It is also what the GUI's **Library defaults** button restores. Values are listed in §8.

---

## 3. The ten methods

### 3.1 Global histogram equalisation (HE) — `hist_eq_method`

**Location:** [`lp_enhance/methods.py`, lines 91–94](lp_enhance/methods.py#L91-L94) ·
**Registry key:** `hist_eq` · **Tuned parameters:** none

**What it does.** Remaps intensities so that the output histogram is (approximately) uniform. It is
a single global tone curve computed from the whole image, with no spatial component.

**Formula.** For input intensity `r` and cumulative histogram `cdf`, the output is
`s = round(255 · cdf(r) / N)` (OpenCV's `equalizeHist` implementation).

```python
# lp_enhance/methods.py, lines 91–94
def hist_eq_method(image: np.ndarray, **_: Any) -> np.ndarray:
    """Global histogram equalisation (OpenCV ``equalizeHist``)."""

    return cv2.equalizeHist(_check_gray(image))
```

**Parameters.** None.

**Strengths.** One line of code, no parameters, very fast (≈0.06 ms), and it makes dark plates look
much brighter and more contrasty — visually the most dramatic method.

**Limitations.** The global curve also stretches noise and destroys the original tonal relationship
to the sharp reference. On LPBlur it produces the worst fidelity by a wide margin (SSIM 0.416,
PSNR 10.2 dB, MSE 8082), so it is included as a deliberate *contrast-vs-fidelity* contrast case.

**Used by.** Registry (line 415); tuning grid `[{}]` in `lp_enhance/tuning.py` line 47; evaluation
`apply_method` at `lp_enhance/evaluation.py` line 124; OCR at `lp_enhance/ocr.py` line 413; GUI has no parameters
(`runner.py` line 185); tested in `tests/test_methods.py` lines 73–82.

---

### 3.2 Contrast Limited Adaptive Histogram Equalisation (CLAHE) — `clahe_method`

**Location:** [`lp_enhance/methods.py`, lines 100–115](lp_enhance/methods.py#L100-L115) ·
**Registry key:** `clahe` · **Tuned:** `clip_limit = 0.5`, `tile_size = 8` (library defaults 2.0 / 8)

**What it does.** Divides the image into an `N × N` grid of contextual tiles, equalises each tile's
histogram after clipping the histogram peaks at `clip_limit`, and bilinearly interpolates between
tiles. This raises *local* contrast without the extreme global remapping of HE.

**Formula.** Within each tile, histogram bins above `clip_limit · (tile_pixels / n_bins)` are
clipped and the excess is redistributed; the tile CDF then gives a local tone map, interpolated
across tile borders.

```python
# lp_enhance/methods.py, lines 100–115
def clahe_method(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: int = 8,
    **_: Any,
) -> np.ndarray:
    """CLAHE with a square contextual tile grid and a contrast clip limit."""

    clip_limit = float(clip_limit)
    tile_size = int(tile_size)
    if clip_limit <= 0:
        raise ValueError("clip_limit must be positive")
    if tile_size < 1:
        raise ValueError("tile_size must be >= 1")
    engine = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    return engine.apply(_check_gray(image))
```

**Parameters.**

| Name | Type | Library default | Tuned (validation) | Role |
| --- | --- | --- | --- | --- |
| `clip_limit` | float > 0 | 2.0 | **0.5** | contrast ceiling per tile; lower = gentler |
| `tile_size` | int ≥ 1 | 8 | **8** | grid is `tile_size × tile_size` tiles |

**Strengths.** Much gentler than HE, adapts to uneven illumination, cheap (≈0.23 ms), and improves
local readability of low-contrast plates.

**Limitations.** Still a tone remap, so it can amplify JPEG noise and slightly reduce PSNR/SSIM
against the sharp reference (SSIM 0.7544, PSNR 24.89 dB). Tuning selected a very conservative
`clip_limit = 0.5`.

**Used by.** Registry (line 416); tuning grid in `lp_enhance/tuning.py` line 48 (18 configurations); second-stage
hybrid search `HYBRID_TOP_K["clahe"] = 3` (`lp_enhance/tuning.py` lines 79–84); evaluation line 124; OCR line
413; GUI sliders `runner.py` lines 186–189; tested in `tests/test_methods.py` lines 73–82.

---

### 3.3 Gamma correction — `gamma_method`

**Location:** [`lp_enhance/methods.py`, lines 121–136](lp_enhance/methods.py#L121-L136) ·
**Registry key:** `gamma` · **Tuned:** `gamma = 0.95` (library default 1.0)

**What it does.** Applies the power-law tone curve `s = 255 · (r / 255)^γ`. With `γ < 1` the curve
lifts dark values (useful for low-light plates); with `γ > 1` it darkens them. Because the mapping
depends only on intensity, it is implemented as a 256-entry lookup table (LUT) and has no spatial
effect.

**Formula.** `s = 255 · (r / 255)^γ`, quantised to `uint8`.

```python
# lp_enhance/methods.py, lines 121–136
_GAMMA_LUT_X = np.arange(256, dtype=np.float64) / 255.0


def gamma_method(image: np.ndarray, gamma: float = 1.0, **_: Any) -> np.ndarray:
    """Power-law intensity transform ``s = 255 * (r / 255) ** gamma``.

    ``gamma < 1`` brightens dark regions (useful for low-light plates) while
    ``gamma > 1`` darkens them.  The transform is applied through a 256-entry
    lookup table and therefore has no spatial effect.
    """

    gamma = float(gamma)
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    lut = _to_uint8((_GAMMA_LUT_X**gamma) * 255.0)
    return cv2.LUT(_check_gray(image), lut)
```

**Parameters.**

| Name | Type | Library default | Tuned (validation) | Role |
| --- | --- | --- | --- | --- |
| `gamma` | float > 0 | 1.0 | **0.95** | `< 1` brightens, `> 1` darkens, `1` is identity |

**Strengths.** Extremely cheap (≈0.08 ms), parameter has a clear physical meaning, and it is the
only point operation that keeps SSIM close to the baseline (0.7568) while brightening dark plates.

**Limitations.** A global curve cannot separate plate from background; aggressive values clip
highlights and wash out characters (e.g. `γ = 0.7` drops SSIM to ≈0.79 on a sample plate). Tuning
chose a very mild 0.95.

**Used by.** Registry (line 417); tuning grid `lp_enhance/tuning.py` line 49 (7 values); evaluation line 124;
OCR line 413; GUI slider `runner.py` lines 190–192; tested in `tests/test_methods.py` lines 64–70
(direction and identity checks).

---

### 3.4 Unsharp masking (USM) — `unsharp_method`

**Location:** [`lp_enhance/methods.py`, lines 142–168](lp_enhance/methods.py#L142-L168) ·
**Registry key:** `unsharp` · **Tuned:** `amount = 0.1`, `sigma = 0.5`, `threshold = 0.0`
(library defaults 1.0 / 1.5 / 0.0)

**What it does.** Adds a scaled high-pass residual back to the image: the difference between the
image and its Gaussian-blurred version is the detail layer. A threshold suppresses differences
smaller than a grey-level margin, which avoids amplifying sensor/JPEG noise.

**Formula.** `out = I + λ · (I − G_σ * I)`, with the residual zeroed where `|I − G_σ * I| < t`.

```python
# lp_enhance/methods.py, lines 142–168
def unsharp_method(
    image: np.ndarray,
    amount: float = 1.0,
    sigma: float = 1.5,
    threshold: float = 0.0,
    **_: Any,
) -> np.ndarray:
    """Unsharp masking: ``out = I + amount * (I - G_sigma * I)``.

    ``threshold`` suppresses sharpening of very small differences (noise).
    The Gaussian blur uses reflect-101 borders.
    """

    amount = float(amount)
    sigma = float(sigma)
    threshold = float(threshold)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    img = _check_gray(image)
    img_f = img.astype(np.float32)
    blurred = cv2.GaussianBlur(
        img_f, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101
    )
    detail = img_f - blurred
    if threshold > 0:
        detail = np.where(np.abs(detail) >= threshold, detail, 0.0)
    return _to_uint8(img_f + amount * detail)
```

**Parameters.**

| Name | Type | Library default | Tuned (validation) | Role |
| --- | --- | --- | --- | --- |
| `amount` | float ≥ 0 | 1.0 | **0.1** | strength λ of the detail layer; 0 = identity |
| `sigma` | float > 0 | 1.5 | **0.5** | Gaussian radius defining "detail" |
| `threshold` | float ≥ 0 | 0.0 | **0.0** | dead-zone for tiny residuals |

**Strengths.** Simple, local, preserves overall brightness, and at `amount = 0` it is exactly the
identity (used as a test). It is the sharpening stage reused by both hybrids.

**Limitations.** On LPBlur the tuned strength is so small (λ = 0.1, σ = 0.5) that the method is
practically an identity operation (SSIM/PSNR/MSE equal to the blurred baseline). Stronger settings
amplify blur halos and noise without recovering characters.

**Used by.** Registry (line 418); tuning grid `lp_enhance/tuning.py` lines 50–54 (35 configurations);
second-stage hybrid search (`HYBRID_USM_GRID`, lines 80–84); called inside `proposed_method`
(line 408) and `clahe_unsharp_method` (line 383); evaluation line 124; OCR line 413; GUI sliders
`runner.py` lines 193–197; tested in `tests/test_methods.py` lines 85–92 and 169–173.

---

### 3.5 Wiener deconvolution with a motion PSF — `wiener_method`

**Location:** [`lp_enhance/methods.py`, lines 225–288](lp_enhance/methods.py#L225-L288) ·
**Registry key:** `wiener` · **Tuned:** `length = 31.0`, `angle = 7.5`, `k = 0.1`
(library defaults 5.0 / 0.0 / 0.05); `pad = 24` is fixed internally

**What it does.** Models the blurred plate as `g = h * f + n`, where `h` is a linear-motion PSF
(built by `motion_psf`, §2.3) and `n` is white Gaussian noise, then applies the regularised inverse
filter in the frequency domain. The image is mirror-padded by 24 px before the FFT to reduce
circular-convolution wraparound, and cropped back afterwards.

**Formula.** With `H` the PSF transfer function and `K` the noise-to-signal power ratio:

```
W(u, v) = conj(H(u, v)) / (|H(u, v)|² + K)
F_hat   = G · W
```

```python
# lp_enhance/methods.py, lines 225–288
def wiener_method(
    image: np.ndarray,
    length: float = 5.0,
    angle: float = 0.0,
    k: float = 0.05,
    pad: int = 24,
    **_: Any,
) -> np.ndarray:
    """Frequency-domain Wiener deconvolution with a linear-motion PSF.

    The model is ``g = h * f + n`` with white Gaussian noise and a
    noise-to-signal power ratio ``k``.  The regularised inverse filter is::

        W(u, v) = conj(H(u, v)) / (|H(u, v)|^2 + k)

    The image is mirror-padded (``BORDER_REFLECT_101``) before the FFT to
    reduce circular-convolution wraparound, then cropped back to its original
    size.
    """

    length = float(length)
    angle = float(angle)
    k = float(k)
    pad = int(pad)
    if k <= 0:
        raise ValueError("k must be positive")
    if pad < 0:
        raise ValueError("pad must be non-negative")

    img = _check_gray(image).astype(np.float32)
    if pad > 0:
        padded = cv2.copyMakeBorder(
            img, pad, pad, pad, pad, borderType=cv2.BORDER_REFLECT_101
        )
    else:
        padded = img

    psf = motion_psf(length, angle)
    if psf.shape == (1, 1):
        return img.astype(np.uint8)

    kh, kw = psf.shape
    kernel_full = np.zeros(padded.shape, dtype=np.float32)
    kernel_full[:kh, :kw] = psf
    kernel_full = np.roll(kernel_full, shift=(-(kh // 2), -(kw // 2)), axis=(0, 1))

    # OpenCV's float32 DFT is used for speed; channels are (real, imag).
    h_fft = cv2.dft(kernel_full, flags=cv2.DFT_COMPLEX_OUTPUT)
    g_fft = cv2.dft(padded, flags=cv2.DFT_COMPLEX_OUTPUT)
    hr, hi = h_fft[..., 0], h_fft[..., 1]
    gr, gi = g_fft[..., 0], g_fft[..., 1]
    denominator = hr * hr + hi * hi + k

    # W = conj(H) / (|H|^2 + k), then multiply G * W in complex arithmetic.
    wr, wi = hr / denominator, -hi / denominator
    product = np.empty_like(g_fft)
    product[..., 0] = gr * wr - gi * wi
    product[..., 1] = gr * wi + gi * wr
    restored = cv2.idft(
        product, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT
    )
    if pad > 0:
        restored = restored[pad:-pad, pad:-pad]
    return _to_uint8(restored)
```

**Parameters.**

| Name | Type | Library default | Tuned (validation) | Role |
| --- | --- | --- | --- | --- |
| `length` | float ≥ 0 | 5.0 | **31.0** | motion length in px; `≤ 1` = delta (identity) |
| `angle` | float (degrees) | 0.0 | **7.5** | motion direction (0 = horizontal, y-axis down) |
| `k` | float > 0 | 0.05 | **0.1** | regularisation; larger = smoother, less ringing |
| `pad` | int ≥ 0 | 24 | 24 (fixed) | mirror padding before the FFT; not exposed to tuning/GUI |

**Strengths.** The only method with a physical blur model, and the only method that produced *any*
OCR detections in the probe (3/36 normal-light plates, partial fragments). Per-image SSIM winner on
47/180 test plates.

**Limitations.** Blind deconvolution with a guessed PSF: the true motion varies per plate, so a
single `(length, angle, k)` cannot invert every image. It amplifies noise and introduces ringing,
losing PSNR (24.53 dB) and MSE (484.15) relative to the baseline despite slightly higher SSIM. The
160-point Wiener grid dominates tuning time.

**Used by.** Registry (line 419); tuning grid `lp_enhance/tuning.py` lines 57–61 (8 lengths × 5 angles × 4 K =
160); a dedicated fast FFT-mask tuner `_tune_wiener` / `_wiener_frequency_masks`
(`lp_enhance/tuning.py` lines 242–315); evaluation line 124; OCR line 413; GUI sliders `runner.py` lines
198–202; tested in `tests/test_methods.py` lines 122–166 (PSF properties, NumPy reference
equivalence, identity and validation cases).

---

### 3.6 Gaussian filtering — `gaussian_method`

**Location:** [`lp_enhance/methods.py`, lines 294–308](lp_enhance/methods.py#L294-L308) ·
**Registry key:** `gaussian` · **Tuned:** `sigma = 2.3` (library default 0.8)

**What it does.** Isotropic Gaussian low-pass convolution. It suppresses grain, JPEG artifacts and
small spurious details; the kernel radius is derived from `sigma` and the borders use
`BORDER_REFLECT_101`.

**Formula.** `out = G_σ * I`, where `G_σ` is a normalised 2-D Gaussian.

```python
# lp_enhance/methods.py, lines 294–308
def gaussian_method(image: np.ndarray, sigma: float = 0.8, **_: Any) -> np.ndarray:
    """Isotropic Gaussian low-pass filtering (denoising baseline)."""

    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return _to_uint8(
        cv2.GaussianBlur(
            _check_gray(image).astype(np.float32),
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT_101,
        )
    )
```

**Parameters.**

| Name | Type | Library default | Tuned (validation) | Role |
| --- | --- | --- | --- | --- |
| `sigma` | float > 0 | 0.8 | **2.3** | smoothing radius |

**Strengths.** A strong, very cheap denoising baseline (≈0.34 ms): SSIM 0.7619, PSNR 25.44 dB — it
accounts for almost all of the proposed hybrid's gain. It also reduces the "halo" texture that
sharpening would otherwise amplify.

**Limitations.** It cannot restore motion blur; it only removes high-frequency noise at the cost of
fine detail. Tuned `σ = 2.3` is strong enough that characters become softer, even though pixel
fidelity to the sharp reference improves.

**Used by.** Registry (line 420); tuning grid `lp_enhance/tuning.py` line 62 (10 values); second-stage hybrid
search `HYBRID_TOP_K["gaussian"] = 3`; first stage of `proposed_method` (line 407); evaluation line
124; OCR line 413; GUI slider `runner.py` lines 203–205; tested in `tests/test_methods.py` lines
95–100.

---

### 3.7 Median filtering — `median_method`

**Location:** [`lp_enhance/methods.py`, lines 311–317](lp_enhance/methods.py#L311-L317) ·
**Registry key:** `median` · **Tuned:** `ksize = 9` (library default 3)

**What it does.** Replaces every pixel with the median of its `k × k` neighbourhood. Being
order-based rather than average-based, it removes impulsive (salt-and-pepper) noise while keeping
strong edges much better than a linear blur of the same size.

**Formula.** `out(x, y) = median{ I(x + i, y + j) : |i|, |j| ≤ (k − 1) / 2 }`.

```python
# lp_enhance/methods.py, lines 311–317
def median_method(image: np.ndarray, ksize: int = 3, **_: Any) -> np.ndarray:
    """Non-linear median filter with an odd square kernel (3 or 5)."""

    ksize = int(ksize)
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError("ksize must be an odd integer >= 3")
    return cv2.medianBlur(_check_gray(image), ksize)
```

> The docstring mentions "3 or 5" from an earlier draft; the implementation accepts **any odd
> `ksize ≥ 3`**. The GUI exposes 3, 5, 7, 9, 11, 13 and 15.

**Parameters.**

| Name | Type | Library default | Tuned (validation) | Role |
| --- | --- | --- | --- | --- |
| `ksize` | odd int ≥ 3 | 3 | **9** | kernel width/height |

**Strengths.** Edge-preserving denoising; second-best single method on SSIM (0.7605) and PSNR
(25.42 dB); removes isolated noisy pixels that Gaussian filtering only spreads.

**Limitations.** At `k = 9` it is slower than Gaussian (≈1.63 ms) and can erase thin character
strokes or small punctuation; it also cannot invert motion blur.

**Used by.** Registry (line 421); tuning grid `lp_enhance/tuning.py` line 63 (3, 5, 7, 9); evaluation line 124;
OCR line 413; GUI combobox `runner.py` lines 206–217; tested in `tests/test_methods.py` lines
103–110.

---

### 3.8 Multi-scale Retinex (MSR) — `msr_method`

**Location:** [`lp_enhance/methods.py`, lines 323–365](lp_enhance/methods.py#L323-L365) ·
**Registry key:** `msr` · **Tuned:** `sigma_small = 30`, `sigma_mid = 100`, `sigma_large = 250`,
`std_scale = 1.0` (library defaults 15 / 60 / 180 / 1.0)

**What it does.** Estimates illumination at three Gaussian scales and subtracts it in the log
domain, which normalises uneven lighting and reveals detail in dark regions. Because raw Retinex
output has arbitrary brightness, the result is affinely rescaled to the input's mean and
`std_scale ×` its global standard deviation before clipping — this keeps the comparison fair and
prevents an arbitrary tone remap from dominating the metrics.

**Formula.** For scales `σ ∈ {σ_s, σ_m, σ_l}`:

```
R = (1/3) Σ_σ [ log(1 + I) − log(1 + G_σ * I) ]
out = (R − mean(R)) / std(R) · std(I) · std_scale + mean(I)
```

```python
# lp_enhance/methods.py, lines 323–365
def msr_method(
    image: np.ndarray,
    sigma_small: float = 15.0,
    sigma_mid: float = 60.0,
    sigma_large: float = 180.0,
    std_scale: float = 1.0,
    **_: Any,
) -> np.ndarray:
    """Multi-scale Retinex (MSR) with moment-matched output scaling.

    The reflectance estimate is the average of single-scale Retinex outputs
    ``log(1 + I) - log(1 + G_sigma * I)``.  Raw Retinex output has arbitrary
    brightness, so before clipping it is affinely mapped to have the same
    mean and ``std_scale`` times the global standard deviation as the input
    image.  This preserves global brightness/contrast and prevents the
    evaluation from being dominated by an arbitrary tone remapping.
    """

    sigmas = [float(sigma_small), float(sigma_mid), float(sigma_large)]
    if any(s <= 0 for s in sigmas):
        raise ValueError("Retinex sigmas must be positive")
    std_scale = float(std_scale)
    if std_scale <= 0:
        raise ValueError("std_scale must be positive")

    source = _check_gray(image).astype(np.float32)
    source_mean, source_std = float(source.mean()), float(source.std())
    img = source + 1.0
    log_img = np.log(img)
    reflectance = np.zeros_like(img)
    for sigma in sigmas:
        blurred = cv2.GaussianBlur(
            img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101
        )
        reflectance += log_img - np.log(blurred)
    reflectance /= len(sigmas)

    std = float(reflectance.std())
    if std < 1e-8:
        return _to_uint8(np.full_like(source, source_mean))
    output = (reflectance - float(reflectance.mean())) / std
    output = output * (source_std * std_scale) + source_mean
    return _to_uint8(output)
```

**Parameters.**

| Name | Type | Library default | Tuned (validation) | Role |
| --- | --- | --- | --- | --- |
| `sigma_small` | float > 0 | 15 | **30** | fine illumination scale |
| `sigma_mid` | float > 0 | 60 | **100** | mid illumination scale |
| `sigma_large` | float > 0 | 180 | **250** | coarse illumination scale |
| `std_scale` | float > 0 | 1.0 | **1.0** | contrast multiplier after moment matching |

**Strengths.** Genuinely illumination-invariant, so it can brighten dark plates and flatten
shadows; the moment matching keeps the output in a sensible brightness range.

**Limitations.** Halo artefacts around strong edges, a characteristic "flat" Retinex look, and tone
distortion relative to the sharp reference: SSIM 0.7066 and PSNR 24.42 dB, worse than the baseline.
It is also the slowest method (≈30.55 ms) because it runs three Gaussian blurs plus logs.

**Used by.** Registry (line 422); tuning grid `lp_enhance/tuning.py` lines 64–73 (3 scale triples × 2 std
scales); evaluation line 124; OCR line 413; GUI sliders `runner.py` lines 218–223; tested in
`tests/test_methods.py` lines 113–119.

---

### 3.9 CLAHE + Unsharp (hybrid baseline) — `clahe_unsharp_method`

**Location:** [`lp_enhance/methods.py`, lines 371–383](lp_enhance/methods.py#L371-L383) ·
**Registry key:** `clahe_unsharp` · **Tuned:** `clip_limit = 0.5`, `tile_size = 8`,
`amount = 0.1`, `sigma = 0.5`, `threshold = 0.0` (library defaults 2.0 / 8 / 1.0 / 1.5 / 0.0)

**What it does.** A two-stage composition: first raise local contrast with CLAHE, then sharpen the
result with unsharp masking. It tests whether "contrast then sharpen" beats either stage alone.

**Formula.** `out = USM(CLAHE(I))`.

```python
# lp_enhance/methods.py, lines 371–383
def clahe_unsharp_method(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: int = 8,
    amount: float = 1.0,
    sigma: float = 1.5,
    threshold: float = 0.0,
    **_: Any,
) -> np.ndarray:
    """Local contrast enhancement (CLAHE) followed by edge sharpening (USM)."""

    local = clahe_method(image, clip_limit=clip_limit, tile_size=tile_size)
    return unsharp_method(local, amount=amount, sigma=sigma, threshold=threshold)
```

**Parameters.** Same as CLAHE plus USM (five parameters).

| Name | Type | Library default | Tuned (validation) | Role |
| --- | --- | --- | --- | --- |
| `clip_limit` | float > 0 | 2.0 | **0.5** | CLAHE contrast ceiling |
| `tile_size` | int ≥ 1 | 8 | **8** | CLAHE tile grid |
| `amount` | float ≥ 0 | 1.0 | **0.1** | USM strength |
| `sigma` | float > 0 | 1.5 | **0.5** | USM detail radius |
| `threshold` | float ≥ 0 | 0.0 | **0.0** | USM dead-zone |

**Strengths.** Reuses the two building blocks exactly, so there is no duplicated code; can be
tuned jointly.

**Limitations.** With the tuned values, the USM stage is nearly an identity and the result is
numerically almost identical to plain CLAHE (SSIM 0.7544, PSNR 24.890, MSE 434.64 for both). It
inherits CLAHE's fidelity loss without gaining readability.

**Used by.** Registry (line 423); second-stage hybrid tuning `tune_hybrids`
(`lp_enhance/tuning.py` lines 338–448; grids at lines 76–97); evaluation line 124; OCR line 413; GUI sliders `runner.py` lines 224–230; composition
tested indirectly via `tests/test_methods.py` (method contract parametrisation, lines 37–55).

---

### 3.10 Proposed GD-USM hybrid — `proposed_method`

**Location:** [`lp_enhance/methods.py`, lines 389–410](lp_enhance/methods.py#L389-L410) ·
**Registry key:** `proposed` · **Tuned:** `sigma = 2.3`, `amount = 0.25`,
`sigma_usm = 2.0`, `threshold = 0.0` (library defaults 2.0 / 0.25 / 2.0 / 0.0)

**What it does.** **G**aussian **D**enoise then **U**nsharp **M**ask ("GD-USM"):

1. **Stage 1 — denoise.** Gaussian filtering with `sigma` suppresses JPEG noise, grain and small
   spurious details that a sharpener would otherwise amplify.
2. **Stage 2 — restore edges.** Unsharp masking with `amount` and `sigma_usm` re-emphasises the
   character-stroke edges attenuated by the smoothing.

Both stages are tuned **jointly** on the 420 validation pairs, and the composition is exactly the
two public functions — no hidden implementation.

**Formula.** `out = USM(G_σ * I; λ, σ_usm, t)`.

```python
# lp_enhance/methods.py, lines 389–410
def proposed_method(
    image: np.ndarray,
    sigma: float = 2.0,
    amount: float = 0.25,
    sigma_usm: float = 2.0,
    threshold: float = 0.0,
    **_: Any,
) -> np.ndarray:
    """Proposed denoise-then-sharpen hybrid (GD-USM).

    Stage 1: Gaussian pre-filtering with ``sigma`` suppresses JPEG/noise and
    small spurious details that would otherwise be amplified.
    Stage 2: Unsharp masking with ``amount`` and ``sigma_usm`` restores the
    character-stroke edges attenuated by the denoising stage.

    The two stages are tuned jointly on the validation split.
    """

    denoised = gaussian_method(image, sigma=sigma)
    return unsharp_method(
        denoised, amount=amount, sigma=sigma_usm, threshold=threshold
    )
```

**Parameters.**

| Name | Type | Library default | Tuned (validation) | Role |
| --- | --- | --- | --- | --- |
| `sigma` | float > 0 | 2.0 | **2.3** | Stage-1 Gaussian denoise radius |
| `amount` | float ≥ 0 | 0.25 | **0.25** | Stage-2 USM strength |
| `sigma_usm` | float > 0 | 2.0 | **2.0** | Stage-2 USM detail radius |
| `threshold` | float ≥ 0 | 0.0 | **0.0** | Stage-2 USM dead-zone |

**Strengths.** Best held-out SSIM (0.7622) and PSNR (25.444 dB), lowest MSE (433.27) and MAE
(13.470); wins per-image SSIM on 43/180 plates; very cheap (≈0.59 ms). Its behaviour is easy to
explain: mild denoising supplies almost all the gain, and the gentle sharpening adds a small extra
margin over Gaussian alone (ΔSSIM +0.0003 on validation).

**Limitations.** The improvement over the blurred baseline is small (+0.0059 SSIM, +0.076 dB PSNR);
it does **not** make plates machine-readable (0/36 exact OCR matches in the probe). It is not a
deblurring method: it suppresses noise but cannot recover characters destroyed by motion blur.

**Used by.** Registry (line 424); second-stage joint tuning `tune_hybrids` (Gaussian→USM stage at
`lp_enhance/tuning.py` lines 391–448; grids at lines 76–97); evaluation line 124; OCR line 413; visualization examples/figures at `lp_enhance/visualization.py`
lines 543, 679, 878; the GUI opens on this method (`runner.py` lines 98–105, 120–130, 231–236);
equivalence to `USM(Gaussian(...))` is asserted in `tests/test_methods.py` lines 169–173.

---

## 4. How the methods are wired into the project

```
configs/tuned_params.json
        │  (frozen validation parameters)
        ▼
lp_enhance/methods.py::apply_method(name, image, params)
        │
        ├── lp_enhance/tuning.py        grid search on the 420 validation pairs
        │     SINGLE_GRIDS (lines 46–74), HYBRID_USM_GRID (lines 80–84)
        │     score_method_config (line 145) → apply_method (line 157)
        │     `tune_hybrids` (lines 338–448)
        │
        ├── lp_enhance/evaluation.py    test-set evaluation
        │     evaluate_records (line 77) → apply_method (line 124)
        │
        ├── lp_enhance/ocr.py           OCR readability probe
        │     apply_method (line 413)
        │
        ├── lp_enhance/visualization.py figures and 10 example panels
        │     apply_method (lines 543, 679, 878)
        │
        ├── runner.py                   interactive Tkinter GUI
        │     PARAM_SPECS (line 183), _apply_now (line 994)
        │
        └── tests/test_methods.py       contract, edge cases, reference equivalence
```

**Tuning.** `lp_enhance/tuning.py` builds candidate dictionaries for each method (`SINGLE_GRIDS`), scores each
candidate on the **tune** split only, ranks by mean SSIM (tie-break mean PSNR, then mean MSE), and
writes the winners to `configs/tuned_params.json`. The two hybrids are tuned in a second stage by
recombining the top-3 CLAHE or Gaussian configurations with a compact USM grid
(`HYBRID_TOP_K`, lines 79–84).

**Evaluation.** `lp_enhance/evaluation.py` loads the frozen parameters (`_method_params`, lines 62–71) and
applies every method to the 180 held-out test pairs, recording MSE, PSNR, MAE, SSIM and runtime
per image.

**OCR.** `lp_enhance/ocr.py` re-applies the methods to the 36 hand-transcribed plates to measure character
readability (coverage, exact match, CER), with a frozen CLAHE front-end.

**Visualisation.** `lp_enhance/visualization.py` re-applies the methods for the overview figures, the local
SSIM maps and the ten comparison panels.

**GUI.** `runner.py` imports `apply_method`, `METHOD_LABELS` and `DEFAULT_PARAMS`, then wraps them
with Tkinter parameter controls. Its defaults come from `configs/tuned_params.json`, so the GUI
starts from exactly the parameters used in the report.

---

## 5. Tuning search spaces (`lp_enhance/tuning.py`)

| Method | Grid | Configurations | Lines |
| --- | --- | --- | --- |
| `hist_eq` | none | 1 | 47 |
| `clahe` | `clip_limit ∈ {0.5, 0.75, 1, 1.5, 2, 3}`, `tile_size ∈ {4, 8, 16}` | 18 | 48 |
| `gamma` | `γ ∈ {0.8, 0.85, 0.9, 0.95, 1.05, 1.1, 1.2}` | 7 | 49 |
| `unsharp` | `amount ∈ {0.1 … 1.5}`, `sigma ∈ {0.5 … 2.0}`, `threshold = 0` | 35 | 50–54 |
| `wiener` | `length ∈ {2, 5, 11, 15, 21, 25, 31, 37}`, `angle ∈ {−15, −7.5, 0, 7.5, 15}`, `k ∈ {0.003, 0.03, 0.1, 0.3}` | 160 | 57–61 |
| `gaussian` | `sigma ∈ {0.5, 0.8, 1, 1.2, 1.5, 1.8, 2, 2.3, 2.6, 3}` | 10 | 62 |
| `median` | `ksize ∈ {3, 5, 7, 9}` | 4 | 63 |
| `msr` | 3 scale triples × `std_scale ∈ {1, 1.15}` | 6 | 64–73 |
| `clahe_unsharp` | top-3 CLAHE × USM `amount ∈ {0.1, 0.25, 0.5, 0.75, 1}`, `sigma ∈ {0.5, 0.8, 1.5, 2}` | 60 | 76–97 |
| `proposed` | top-3 Gaussian × same USM grid | 60 | 76–97 |

Total: **361 single-method candidates** (the number recorded in
`configs/tuned_params.json`) plus the hybrid recombination stage.

---

## 6. Complete line index

| Symbol | File | Lines |
| --- | --- | --- |
| `METHOD_LABELS` | `lp_enhance/methods.py` | 28–41 |
| `METHOD_ORDER` | `lp_enhance/methods.py` | 44–56 |
| `SHORT_LABELS` | `lp_enhance/methods.py` | 59–72 |
| `_check_gray` | `lp_enhance/methods.py` | 75–81 |
| `_to_uint8` | `lp_enhance/methods.py` | 84–85 |
| `hist_eq_method` | `lp_enhance/methods.py` | 91–94 |
| `clahe_method` | `lp_enhance/methods.py` | 100–115 |
| `_GAMMA_LUT_X` | `lp_enhance/methods.py` | 121 |
| `gamma_method` | `lp_enhance/methods.py` | 124–136 |
| `unsharp_method` | `lp_enhance/methods.py` | 142–168 |
| `motion_psf` | `lp_enhance/methods.py` | 174–222 |
| `wiener_method` | `lp_enhance/methods.py` | 225–288 |
| `gaussian_method` | `lp_enhance/methods.py` | 294–308 |
| `median_method` | `lp_enhance/methods.py` | 311–317 |
| `msr_method` | `lp_enhance/methods.py` | 323–365 |
| `clahe_unsharp_method` | `lp_enhance/methods.py` | 371–383 |
| `proposed_method` | `lp_enhance/methods.py` | 389–410 |
| `METHOD_REGISTRY` | `lp_enhance/methods.py` | 414–425 |
| `DEFAULT_PARAMS` | `lp_enhance/methods.py` | 428–455 |
| `apply_method` | `lp_enhance/methods.py` | 458–476 |
| `SINGLE_GRIDS`, `HYBRID_USM_GRID` | `lp_enhance/tuning.py` | 46–84 |
| `score_method_config` | `lp_enhance/tuning.py` | 145–161 |
| `_wiener_frequency_masks`, `_tune_wiener` | `lp_enhance/tuning.py` | 242–315 |
| `tune_hybrids` (CLAHE+USM and proposed stage 2) | `lp_enhance/tuning.py` | 338–448 |
| `_method_params`, `evaluate_records` | `lp_enhance/evaluation.py` | 62–124 |
| `apply_method` calls (OCR) | `lp_enhance/ocr.py` | 413 |
| `apply_method` calls (figures) | `lp_enhance/visualization.py` | 543, 679, 878 |
| `PARAM_SPECS`, `_apply_now` | `runner.py` | 183–237, 994 |
| Method tests | `tests/test_methods.py` | 31–186 |

---

## 7. Adding or changing a method

Because everything is table-driven, a new method needs five small additions:

1. **Implement** `new_method(image, **params)` in `lp_enhance/methods.py`, using `_check_gray` on
   the input and `_to_uint8` on the output.
2. **Register** it in `METHOD_REGISTRY` (lines 414–425) and add defaults to `DEFAULT_PARAMS`
   (lines 428–455).
3. **Label and order** it in `METHOD_LABELS` (lines 28–41), `METHOD_ORDER` (lines 44–56) and
   `SHORT_LABELS` (lines 59–72).
4. **Tune** it by adding a grid to `SINGLE_GRIDS` in `lp_enhance/tuning.py` (or a second-stage
   grid for hybrids).
5. **Expose** it in the GUI by adding `METHOD_INFO` and `PARAM_SPECS` entries in `runner.py`, and
   add a test in `tests/test_methods.py` (the parametrised contract tests cover shape/dtype/
   determinism automatically).

Then re-run `python -m lp_enhance tune` (or `all`) so `configs/tuned_params.json` and every table,
figure, the report and the deck describe the new method.

---

## 8. Parameter quick reference

### 8.1 Library defaults vs frozen tuned values

| Method | Parameter | Library default | Tuned (validation) |
| --- | --- | --- | --- |
| `hist_eq` | — | — | — |
| `clahe` | `clip_limit` | 2.0 | **0.5** |
| | `tile_size` | 8 | **8** |
| `gamma` | `gamma` | 1.0 | **0.95** |
| `unsharp` | `amount` | 1.0 | **0.1** |
| | `sigma` | 1.5 | **0.5** |
| | `threshold` | 0.0 | **0.0** |
| `wiener` | `length` | 5.0 | **31.0** |
| | `angle` | 0.0 | **7.5** |
| | `k` | 0.05 | **0.1** |
| `gaussian` | `sigma` | 0.8 | **2.3** |
| `median` | `ksize` | 3 | **9** |
| `msr` | `sigma_small` | 15.0 | **30.0** |
| | `sigma_mid` | 60.0 | **100.0** |
| | `sigma_large` | 180.0 | **250.0** |
| | `std_scale` | 1.0 | **1.0** |
| `clahe_unsharp` | `clip_limit` | 2.0 | **0.5** |
| | `tile_size` | 8 | **8** |
| | `amount` | 1.0 | **0.1** |
| | `sigma` | 1.5 | **0.5** |
| | `threshold` | 0.0 | **0.0** |
| `proposed` | `sigma` | 2.0 | **2.3** |
| | `amount` | 0.25 | **0.25** |
| | `sigma_usm` | 2.0 | **2.0** |
| | `threshold` | 0.0 | **0.0** |

### 8.2 Validation scores of the frozen configurations (420 tune pairs)

| Method | Val SSIM | Val PSNR (dB) |
| --- | --- | --- |
| `blur` (baseline) | 0.7741 | 26.383 |
| `hist_eq` | 0.3973 | 9.693 |
| `clahe` | 0.7711 | 25.775 |
| `gamma` | 0.7744 | 25.942 |
| `unsharp` | 0.7741 | 26.383 |
| `wiener` | 0.7715 | 25.429 |
| `gaussian` | 0.7802 | 26.483 |
| `median` | 0.7787 | 26.463 |
| `msr` | 0.7266 | 25.413 |
| `clahe_unsharp` | 0.7711 | 25.775 |
| `proposed` | **0.7804** | **26.487** |

Source: [`configs/tuned_params.json`](configs/tuned_params.json). The test split was never used for
selection (`"test_split_used_for_tuning": false`).

---

## 9. See also

- [`README.md` §4.2](README.md#42-enhancement-methods) — method descriptions and design rationale.
- [`README.md` §5](README.md#5-results) — full result tables, confidence intervals and winners.
- [`docs/Final_Report.pdf`](docs/Final_Report.pdf) — methodology and discussion chapters.
- [`how_to_run.md`](how_to_run.md) — how to run the pipeline, the GUI and the tests.
- [`runner.py`](runner.py) — interactive GUI front end for all methods in this document.
