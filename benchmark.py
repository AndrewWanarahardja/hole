"""
Quantitative Evaluation & Ablation Benchmark
============================================
Menghasilkan gambar perbandingan dan tabel metrik Markdown untuk Technical Report:
  1. Hybrid (Early Bypass + LUT) vs Pure Numerical Integration (speedup, MAE, PSNR)
  2. Bruneton Mipmap AA ON vs OFF (+ zoom crop dekat photon sphere)
  3. Relativistic Effects (Doppler + Redshift) ON vs OFF
  4. HDR Bloom ON vs OFF
  5. Diagnostic View Modes 2x2 grid (shaded, deflection, lod, fate)
  6. Resolution Scaling Benchmark (render time & effective FPS)

Output disimpan ke folder `eval_outputs/`.
"""

import argparse
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw

from lensing3d import (
    SKYBOX_PRESETS,
    build_deflection_lut,
    build_skybox_mipmaps,
    orbital_camera_position,
    planet_from_orbit,
    render_scene_3d,
)


def _label(img: Image.Image, text: str) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w = max(80, len(text) * 7 + 12)
    draw.rectangle([6, 6, 6 + w, 26], fill=(10, 12, 18))
    draw.text((12, 10), text, fill=(240, 244, 252))
    return out


def _hstack(images: list[Image.Image]) -> Image.Image:
    w = sum(im.width for im in images)
    h = max(im.height for im in images)
    canvas = Image.new("RGB", (w, h))
    x = 0
    for im in images:
        canvas.paste(im, (x, 0))
        x += im.width
    return canvas


def _psnr_mae(ref: Image.Image, test: Image.Image) -> tuple[float, float]:
    a = np.asarray(ref, dtype=np.float32)
    b = np.asarray(test, dtype=np.float32)
    diff = np.abs(a - b)
    mae = float(np.mean(diff))
    mse = float(np.mean(diff * diff))
    psnr = float("inf") if mse < 1e-8 else 20.0 * np.log10(255.0 / np.sqrt(mse))
    return psnr, mae


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantitative Evaluation & Ablation Benchmark")
    parser.add_argument(
        "--bg",
        type=str,
        default="multi-coloured skybox.png",
        help="Skybox image path or preset (dark | multi | starfield | porygon)",
    )
    args = parser.parse_args()
    bg_path = SKYBOX_PRESETS.get(args.bg.lower(), args.bg)

    out_dir = Path("eval_outputs")
    out_dir.mkdir(exist_ok=True)

    t0 = time.perf_counter()
    sky = build_skybox_mipmaps(Image.open(bg_path))
    lut = build_deflection_lut(u_steps=64, angle_steps=192)
    prep_ms = (time.perf_counter() - t0) * 1000.0
    print(f"# Benchmark Results\n\n- Prep (Mipmaps + LUT): **{prep_ms:.1f} ms**\n")

    cam = orbital_camera_position(14.5, 0.0, 12.0)
    planet = planet_from_orbit(158.0)

    # Warm-up kecil agar cold-start overhead tidak memengaruhi pengukuran waktu
    render_scene_3d(sky, lut, 64, 36, cam, fov_deg=52.0, rs=1.0, planet=planet, bloom=False)

    # 1. Hybrid (Early Bypass + LUT) vs Pure Numerical Integration (bloom=False for clean geodesic error)
    t1 = time.perf_counter()
    img_hybrid = render_scene_3d(
        sky, lut, 480, 270, cam, fov_deg=52.0, rs=1.0, planet=planet,
        show_disk=True, use_lut_aa=True, max_steps=140, bloom=False, use_hybrid_lut=True,
    )
    t_hybrid = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    img_full = render_scene_3d(
        sky, lut, 480, 270, cam, fov_deg=52.0, rs=1.0, planet=planet,
        show_disk=True, use_lut_aa=True, max_steps=260, bloom=False, use_hybrid_lut=False,
    )
    t_full = (time.perf_counter() - t2) * 1000.0

    psnr, mae = _psnr_mae(img_full, img_hybrid)
    speedup = t_full / max(t_hybrid, 1e-3)
    err_arr = np.clip(
        np.abs(np.asarray(img_full, dtype=np.float32) - np.asarray(img_hybrid, dtype=np.float32)) * 8.0,
        0.0,
        255.0,
    ).astype(np.uint8)
    img_err = Image.fromarray(err_arr, mode="RGB")
    _hstack([
        _label(img_full, f"Full Numerical ({t_full:.0f} ms)"),
        _label(img_hybrid, f"Hybrid LUT ({t_hybrid:.0f} ms)"),
        _label(img_err, f"Error x8 (PSNR {psnr:.1f} dB)"),
    ]).save(out_dir / "cmp_hybrid_vs_full.png")

    print("## 1. Hybrid (Early Bypass + LUT) vs Pure Numerical (480x270)")
    print("| Method | Render Time (ms) | Speedup | MAE (0-255) | PSNR (dB) |")
    print("|---|---:|---:|---:|---:|")
    print(f"| Pure Numerical (max_steps=260) | {t_full:.1f} | 1.00x | 0.00 | inf |")
    print(f"| Hybrid Bypass+LUT (max_steps=140) | {t_hybrid:.1f} | {speedup:.2f}x | {mae:.2f} | {psnr:.2f} |\n")

    # 2. Bruneton Mipmap AA ON vs OFF (+ zoom crop around photon sphere)
    aa_on = render_scene_3d(
        sky, lut, 640, 360, cam, fov_deg=52.0, rs=1.0, planet=planet,
        show_disk=True, use_lut_aa=True, max_steps=140, bloom=True,
    )
    aa_off = render_scene_3d(
        sky, lut, 640, 360, cam, fov_deg=52.0, rs=1.0, planet=planet,
        show_disk=True, use_lut_aa=False, max_steps=140, bloom=True,
    )
    crop_box = (220, 80, 420, 280)
    crop_on = aa_on.crop(crop_box).resize((360, 360), Image.Resampling.NEAREST)
    crop_off = aa_off.crop(crop_box).resize((360, 360), Image.Resampling.NEAREST)
    _hstack([
        _label(aa_off, "AA OFF"),
        _label(aa_on, "AA ON (Mipmap)"),
        _label(crop_off, "Zoom: AA OFF"),
        _label(crop_on, "Zoom: AA ON"),
    ]).save(out_dir / "cmp_aa.png")

    # 3. Relativistic Effects ON vs OFF
    rel_on = aa_on
    rel_off = render_scene_3d(
        sky, lut, 640, 360, cam, fov_deg=52.0, rs=1.0, planet=planet,
        show_disk=True, use_lut_aa=True, max_steps=140, bloom=True, relativistic=False,
    )
    _hstack([
        _label(rel_off, "Relativistic OFF (Symmetric)"),
        _label(rel_on, "Relativistic ON (Doppler + Redshift)"),
    ]).save(out_dir / "cmp_relativistic.png")

    # 4. HDR Bloom ON vs OFF
    bloom_off = render_scene_3d(
        sky, lut, 640, 360, cam, fov_deg=52.0, rs=1.0, planet=planet,
        show_disk=True, use_lut_aa=True, max_steps=140, bloom=False,
    )
    _hstack([
        _label(bloom_off, "HDR Bloom OFF"),
        _label(aa_on, "HDR Bloom ON"),
    ]).save(out_dir / "cmp_bloom.png")

    # 5. Diagnostic View Modes 2x2 Grid
    modes = ["shaded", "deflection", "lod", "fate"]
    tiles = []
    for m in modes:
        tile = render_scene_3d(
            sky, lut, 480, 270, cam, fov_deg=52.0, rs=1.0, planet=planet,
            show_disk=True, use_lut_aa=True, max_steps=140, view_mode=m,
        )
        tiles.append(_label(tile, f"View: {m}"))
    top = _hstack([tiles[0], tiles[1]])
    bot = _hstack([tiles[2], tiles[3]])
    grid = Image.new("RGB", (top.width, top.height + bot.height))
    grid.paste(top, (0, 0))
    grid.paste(bot, (0, top.height))
    grid.save(out_dir / "diagnostic_modes.png")

    # 6. Resolution Scaling Benchmark
    print("## 2. Resolution Scaling (Hybrid LUT + Bloom)")
    print("| Resolution | Pixels | Render Time (ms) | Effective FPS |")
    print("|---|---:|---:|---:|")
    for w, h in [(320, 180), (640, 360), (800, 450), (1280, 720)]:
        ts = time.perf_counter()
        render_scene_3d(
            sky, lut, w, h, cam, fov_deg=52.0, rs=1.0, planet=planet,
            show_disk=True, use_lut_aa=True, max_steps=140, bloom=True,
        )
        ms = (time.perf_counter() - ts) * 1000.0
        fps = 1000.0 / max(ms, 1e-3)
        print(f"| {w}x{h} | {w * h:,} | {ms:.1f} | {fps:.2f} |")

    print(f"\nSaved all comparison images to `{out_dir}/`.")


if __name__ == "__main__":
    main()
