"""L3 -- radiance -> an instrument image.

This is the only stage that knows about a camera. It applies a Gaussian PSF, a
single global exposure (white point), a Reinhard tone curve and sRGB encoding.
The same transform is applied to the L2 render and to the ABI reference so the
comparison is like-for-like.

It also computes the comparison metrics (Pearson r, RMSE, bias, scale-resolved
high-pass correlation, radial power spectrum) and writes the PNGs the report
and the chat view use.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from common import ensure_dir, parse_time, read_abi_c02, save_json

WHITE = 1.00
PSF_SIGMA_PX = 0.6
PSF_SIGMA_PX_NIGHT = 0.6


def _percentiles(R, valid):
    v = R[valid]
    if v.size == 0:
        return 0.0, 1.0
    pos = v[np.isfinite(v) & (v > 0)]
    lo = float(np.percentile(pos, 2)) if pos.size > 10 else 0.0
    return lo, float(np.percentile(v, 99.5))


def instrument(R, white=WHITE, psf=PSF_SIGMA_PX, stretch="reinhard",
               black=0.0, gamma=2.2, soft=0.03, shoulder=None,
               knee=None, knee_frac=0.55):
    """Physical reflectance -> display image, one global exposure.

    `stretch` is the detector/display response:
      * reinhard -- legacy daytime curve, compresses the top end;
      * asinh    -- what night imagers use: linear near the sky, logarithmic
                    in the bright clouds, so thin and thick cloud keep
                    simultaneous contrast;
      * log      -- log10 quicklook, close to the VIIRS DNB products;
      * loglinear-- log below `knee`, linear above it: keeps the thin-cloud
                    decades and the saturated thick-cloud range at the same
                    time (see the branch comment);
      * linear   -- plain window stretch.
    `black`/`white` are reflectance values; if either is None the 0.5/99.5
    percentiles of the valid field are used (auto exposure).  `shoulder` is
    an optional soft knee in display units (0-1): above it the curve rolls
    off exponentially instead of hitting 255, so a bright cloud core keeps a
    few codes of separation instead of becoming a flat white plateau.  The
    L1/L2 physics is untouched: this is the only stage that chooses a
    response.
    """
    R = np.asarray(R, np.float32)
    valid = np.isfinite(R)
    filled = np.where(valid, R, 0.0)
    if psf and psf > 0:
        filled = gaussian_filter(filled, psf)
    if white is None or black is None:
        b, w = _percentiles(filled, valid)
        black = b if black is None else black
        white = w if white is None else white
    white = max(float(white), float(black) + 1e-6)
    x = np.clip((filled - float(black)) / (white - float(black)), 0.0, 1.0)
    if stretch == "reinhard":
        x = x / (1.0 + x)
    elif stretch == "asinh":
        x = np.arcsinh(x / soft) / np.arcsinh(1.0 / soft)
    elif stretch == "log":
        # Log-ratio response, the way night imagers show a two-decade
        # radiance range: black point maps to 0, white point to 1, and the
        # geometric middle keeps its contrast instead of being crushed.
        hi = max(float(white), 1e-9)
        lo = max(float(black), hi * 1e-3, 1e-9)
        hi = max(hi, lo * 1.001)
        x = np.clip(np.log10(np.maximum(filled, lo * 0.5) / lo) /
                    np.log10(hi / lo), 0.0, 1.0)
    elif stretch == "loglinear":
        # Hybrid response for a cloud field whose bright end is physically
        # saturated.  Single scattering makes cloud reflectance collapse onto
        # R_inf once tau is past ~5, so a pure log curve has two decades of
        # thin-cloud contrast but only a handful of display codes left above
        # R ~ 0.6 -- a thick cloud deck turns into a flat white sheet no
        # matter where the white point sits.  Below `knee` the response stays
        # log (thin cloud, twilight, surface); above it the response is
        # LINEAR in reflectance up to `white`, so the saturated range keeps
        # its full dynamic range instead of being crushed into the top few
        # codes.  `knee_frac` is the fraction of the display range spent on
        # the log part.
        hi = max(float(white), 1e-6)
        lo = max(float(black), hi * 1e-3, 1e-9)
        kn = float(knee) if knee is not None else 0.35 * hi
        kn = float(np.clip(kn, lo * 2.0, hi * 0.999))
        f = float(np.clip(knee_frac, 0.05, 0.95))
        lk = np.log10(kn / lo)
        x = np.where(filled < kn,
                     f * np.log10(np.maximum(filled, lo * 0.5) / lo) / lk,
                     f + (1.0 - f) * np.clip((filled - kn) / (hi - kn), 0.0, 1.0))
        x = np.clip(x, 0.0, 1.0)
    elif stretch == "linear":
        pass
    else:
        raise ValueError(f"unknown stretch {stretch!r}")
    if shoulder is not None:
        k = float(shoulder)
        if 0.0 < k < 1.0:
            over = x > k
            x = np.where(over, k + (1.0 - k) * (1.0 - np.exp(-(x - k) / (1.0 - k))), x)
    x = np.power(np.clip(x, 0.0, 1.0), 1.0 / gamma)
    out = np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out[~valid] = 0
    return out


def _highpass(field, sigma):
    filled = np.where(np.isfinite(field), field, 0.0)
    return field - gaussian_filter(filled, sigma)


def _corr(a, b, mask):
    aa = np.asarray(a)[mask]; bb = np.asarray(b)[mask]
    if aa.size < 100 or np.std(aa) < 1e-9 or np.std(bb) < 1e-9:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def _radial_psd(field, dx_km, n=512):
    """Radial power spectrum of the central n x n crop."""
    h, w = field.shape
    y0 = max(0, h // 2 - n // 2); x0 = max(0, w // 2 - n // 2)
    crop = field[y0:y0 + n, x0:x0 + n]
    crop = np.where(np.isfinite(crop), crop, np.nanmean(crop))
    crop = crop - crop.mean()
    win = np.outer(np.hanning(crop.shape[0]), np.hanning(crop.shape[1]))
    f = np.fft.fftshift(np.fft.fft2(crop * win))
    p = np.abs(f) ** 2
    ky = np.fft.fftshift(np.fft.fftfreq(crop.shape[0], d=dx_km))
    kx = np.fft.fftshift(np.fft.fftfreq(crop.shape[1], d=dx_km))
    KX, KY = np.meshgrid(kx, ky)
    kr = np.sqrt(KX ** 2 + KY ** 2)
    bins = np.linspace(0, kr.max(), 64)
    idx = np.digitize(kr.ravel(), bins)
    prof = np.array([p.ravel()[idx == i].mean() if np.any(idx == i) else np.nan
                     for i in range(1, len(bins))])
    kc = 0.5 * (bins[1:] + bins[:-1])
    good = np.isfinite(prof) & (kc > 0)
    return kc[good], prof[good]


def run_l3(cfg, log=print):
    out = ensure_dir(cfg["out"])
    data_dir = Path(cfg.get("data_dir") or
                    (Path(cfg["out"]).parent / "data"))
    l2 = np.load(data_dir / "l2_radiance.npz")
    l1 = np.load(data_dir / "l1_field.npz")
    R = l2["R_nadir"].astype(np.float32)
    R_obl = l2["R_oblique"].astype(np.float32)
    lat = l1["lat"]; lon = l1["lon"]
    time = parse_time(cfg.get("ref_time") or cfg["time"])
    dx_km = float(np.abs(lon[-1] - lon[0]) / max(len(lon) - 1, 1) * 111.32 *
                  np.cos(np.radians(np.mean(lat))))

    stretch = cfg.get("stretch", "reinhard")
    black = cfg.get("black")
    white = cfg.get("white")
    if stretch in ("asinh", "log"):
        if black is None or white is None:
            _b, _w = _percentiles(R, np.isfinite(R))
            black = _b if black is None else black
            white = _w if white is None else white
    else:
        # daytime path keeps the fixed physical exposure
        black = 0.0 if black is None else black
        white = WHITE if white is None else white
    psf = float(cfg.get("psf", PSF_SIGMA_PX))
    shoulder = cfg.get("shoulder")
    shoulder = None if shoulder is None else float(shoulder)
    img = instrument(R, white=white, psf=psf, stretch=stretch, black=black,
                     shoulder=shoulder)
    img_obl = instrument(R_obl, white=white, psf=psf, stretch=stretch,
                         black=black, shoulder=shoulder)
    abi = None
    if cfg.get("abi_c02") and Path(cfg["abi_c02"]).exists():
        try:
            abi, valid_abi = read_abi_c02(cfg["abi_c02"], lat, lon, time, log=log)
        except Exception as exc:
            log(f"L3: ABI reference failed: {exc}")
            abi = None

    metrics = {
        "white_point": (WHITE if white is None else float(white)),
        "black_point": (0.0 if black is None else float(black)),
        "stretch": stretch,
        "shoulder": shoulder,
        "psf_sigma_px": psf,
        "grid": list(R.shape),
        "dx_km_approx": dx_km,
        "R_p50": float(np.nanpercentile(R, 50)),
        "R_p95": float(np.nanpercentile(R, 95)),
    }
    if abi is not None:
        valid = np.isfinite(R) & np.isfinite(abi)
        metrics.update({
            "abi_valid_frac": float(np.isfinite(abi).mean()),
            "corr": _corr(R, abi, valid),
            "rmse": float(np.sqrt(np.mean((R[valid] - abi[valid]) ** 2))),
            "bias": float(np.mean(R[valid] - abi[valid])),
        })
        for scale in (3.0, 6.0, 12.0, 24.0):
            sig = scale / dx_km
            metrics[f"hp_corr_{scale:g}km"] = _corr(_highpass(R, sig),
                                                     _highpass(abi, sig), valid)
        metrics["hp_corr_note"] = "Gaussian high-pass; same sigma on both fields"

    save_json(out / "l3_metrics.json", metrics)
    _plots(cfg, R, R_obl, abi, img, img_obl, lat, lon, dx_km, metrics)
    log(f"L3: metrics {metrics.get('corr', 'n/a')}")
    return metrics


def _plots(cfg, R, R_obl, abi, img, img_obl, lat, lon, dx_km, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(cfg["out"])
    extent = [cfg["lon0"], cfg["lon1"], cfg["lat0"], cfg["lat1"]]
    fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)
    ax.imshow(img, origin="upper", extent=extent, cmap="gray", vmin=0, vmax=255,
              aspect="auto")
    ax.set_title("L3 instrument image -- L2 nadir, PSF + exposure + tonemap")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    fig.savefig(out / "l3_nadir.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)
    ax.imshow(img_obl, origin="upper", extent=extent, cmap="gray", vmin=0, vmax=255,
              aspect="auto")
    ax.set_title("L3 instrument image -- view zenith 45 deg (3-D parallax)")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    fig.savefig(out / "l3_oblique.png", dpi=150); plt.close(fig)

    if abi is not None:
        fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), constrained_layout=True)
        im0 = axes[0].imshow(img, origin="upper", extent=extent, cmap="gray",
                             vmin=0, vmax=255, aspect="auto")
        axes[0].set_title("L3 render")
        im1 = axes[1].imshow(instrument(
                                 abi, white=metrics["white_point"],
                                 black=metrics["black_point"],
                                 stretch=metrics["stretch"],
                                 psf=metrics["psf_sigma_px"]),
                             origin="upper", extent=extent,
                             cmap="gray", vmin=0, vmax=255, aspect="auto")
        axes[1].set_title("ABI C02 0.5 km reference")
        diff = np.where(np.isfinite(abi), R - abi, np.nan)
        im2 = axes[2].imshow(diff, origin="upper", extent=extent, cmap="RdBu_r",
                             vmin=-0.35, vmax=0.35, aspect="auto")
        axes[2].set_title(f"render - ABI  (r={metrics.get('corr', float('nan')):.2f})")
        for ax in axes:
            ax.set_xlabel("longitude")
        axes[0].set_ylabel("latitude")
        fig.colorbar(im2, ax=axes, shrink=0.8, label="reflectance difference")
        fig.savefig(out / "l3_compare_abi.png", dpi=150); plt.close(fig)

        kc1, p1 = _radial_psd(R, dx_km)
        kc2, p2 = _radial_psd(abi, dx_km)
        fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
        ax.loglog(kc1, p1, label="L3 render")
        ax.loglog(kc2, p2, label="ABI C02 reference")
        for wl in (3, 6, 12, 24):
            ax.axvline(1.0 / wl, color="0.7", lw=0.6, ls=":")
            ax.text(1.0 / wl, ax.get_ylim()[1], f"{wl} km", rotation=90,
                    va="top", ha="right", fontsize=6, color="0.4")
        ax.set_xlabel("spatial frequency (1/km)"); ax.set_ylabel("power")
        ax.set_title("Radial power spectrum (central 512 px)")
        ax.legend(); ax.grid(True, which="both", alpha=0.2)
        fig.savefig(out / "l3_psd.png", dpi=150); plt.close(fig)

        # red/cyan anaglyph of nadir vs oblique; parallax shows the 3-D field
        fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)
        rgb = np.zeros((*img.shape, 3), np.uint8)
        rgb[..., 0] = img
        rgb[..., 1] = img_obl
        rgb[..., 2] = img_obl
        ax.imshow(rgb, origin="upper", extent=extent, aspect="auto")
        ax.set_title("red = nadir, cyan = view 45 deg (parallax anaglyph)")
        ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
        fig.savefig(out / "l3_anaglyph.png", dpi=150); plt.close(fig)
