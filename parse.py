"""
CLI Renderer untuk 3D Black Hole Gravitational Lensing
======================================================
Contoh penggunaan:
  python parse.py --bg dark --out render_dark.png
  python parse.py --bg multi --out render_multi.png
  python parse.py --bg "multi-coloured skybox.png" --planet-angle 175 --pitch 8 --out lensed_planet.png
  python parse.py --bg "dark space skybox.png" --rs 1.4 --distance 13 --no-disk --out pure_lensing.png
"""

import argparse
from pathlib import Path
import time
from PIL import Image

from lensing3d import (
    SKYBOX_PRESETS,
    build_deflection_lut,
    build_skybox_mipmaps,
    orbital_camera_position,
    planet_from_orbit,
    render_scene_3d,
)


def valid_rs(value: str) -> float:
    """Memvalidasi Schwarzschild radius (rs) dalam rentang aman [0.2, 3.0]."""
    val = float(value)
    if val < 0.2 or val > 3.0:
        raise argparse.ArgumentTypeError("rs must be between 0.2 and 3.0")
    return val


def valid_distance(value: str) -> float:
    """Memvalidasi jarak kamera dari pusat black hole [5.0, 50.0]."""
    val = float(value)
    if val < 5.0 or val > 50.0:
        raise argparse.ArgumentTypeError("distance must be between 5.0 and 50.0")
    return val


def parse_arguments() -> argparse.Namespace:
    """Mendefinisikan dan mem-parsing argumen CLI untuk rendering 3D yang reproducible."""
    parser = argparse.ArgumentParser(
        description="3D Black Hole Gravitational Lensing Renderer (Bruneton + Groller)"
    )
    parser.add_argument(
        "--bg",
        type=str,
        default="dark space skybox.png",
        help="Background skybox image path or preset (dark | multi | starfield | porygon)",
    )
    parser.add_argument(
        "--tile-scale",
        type=float,
        default=None,
        help="Override skybox UV tiling scale (default: auto 1.0 for 2:1 equirectangular, 2.0 otherwise)",
    )
    parser.add_argument("--out", type=str, default="output_3d.png", help="Output image path")
    parser.add_argument("--width", type=int, default=800, help="Output width in pixels")
    parser.add_argument("--height", type=int, default=450, help="Output height in pixels")
    parser.add_argument("--rs", type=valid_rs, default=1.0, help="Schwarzschild radius (proportional to mass)")
    parser.add_argument("--distance", type=valid_distance, default=15.0, help="Camera distance from black hole")
    parser.add_argument("--yaw", type=float, default=0.0, help="Camera horizontal orbit angle (degrees)")
    parser.add_argument("--pitch", type=float, default=14.0, help="Camera vertical elevation angle (degrees)")
    parser.add_argument("--fov", type=float, default=52.0, help="Vertical field of view (degrees)")
    parser.add_argument("--planet-angle", type=float, default=158.0, help="3D sphere planet orbit angle (degrees)")
    parser.add_argument("--planet-radius", type=float, default=1.5, help="3D sphere planet radius")
    parser.add_argument("--no-planet", action="store_true", help="Hide the 3D sphere planet")
    parser.add_argument("--no-disk", action="store_true", help="Hide the accretion disk")
    parser.add_argument("--no-aa", action="store_true", help="Disable Bruneton mipmap anti-aliasing")
    parser.add_argument("--no-bloom", action="store_true", help="Disable HDR bloom")
    parser.add_argument("--no-relativistic", action="store_true", help="Disable Doppler beaming and gravitational redshift")
    parser.add_argument("--no-bypass", action="store_true", help="Disable hybrid early bypass and Bruneton LUT (pure numerical)")
    parser.add_argument(
        "--view",
        type=str,
        choices=["shaded", "deflection", "lod", "fate"],
        default="shaded",
        help="Render view mode",
    )
    parser.add_argument("--spin-time", type=float, default=0.0, help="Accretion disk spiral phase (radians)")
    parser.add_argument("--animate", type=int, default=0, help="If > 0, render N frames and save as animated GIF")
    parser.add_argument("--fps", type=int, default=20, help="Playback FPS for animated GIF")
    return parser.parse_args()


def main() -> None:
    """Menjalankan pipeline rendering 3D dari CLI dan menyimpan hasilnya ke file gambar/GIF."""
    args = parse_arguments()

    bg_path = SKYBOX_PRESETS.get(args.bg.lower(), args.bg)

    t0 = time.perf_counter()
    sky_img = Image.open(bg_path).convert("RGB")
    sky_mipmaps = build_skybox_mipmaps(sky_img)
    lut = build_deflection_lut(u_steps=64, angle_steps=192)
    t_prep = (time.perf_counter() - t0) * 1000.0

    cam_pos = orbital_camera_position(args.distance, args.yaw, args.pitch)
    use_hybrid = not args.no_bypass
    steps = 260 if args.no_bypass else 140

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.animate > 0:
        frames: list[Image.Image] = []
        n = args.animate
        t_anim = time.perf_counter()
        for i in range(n):
            frac = i / max(n - 1, 1)
            angle = args.planet_angle - 24.0 + 48.0 * frac
            spin = args.spin_time + 2.0 * 3.14159265 * frac
            planet = None if args.no_planet else planet_from_orbit(angle, radius=args.planet_radius)
            frame = render_scene_3d(
                skybox_mipmaps=sky_mipmaps,
                lut=lut,
                width=args.width,
                height=args.height,
                cam_pos=cam_pos,
                fov_deg=args.fov,
                rs=args.rs,
                planet=planet,
                show_disk=not args.no_disk,
                use_lut_aa=not args.no_aa,
                max_steps=steps,
                disk_spin_time=spin,
                bloom=not args.no_bloom,
                relativistic=not args.no_relativistic,
                use_hybrid_lut=use_hybrid,
                view_mode=args.view,
                sky_tile_scale=args.tile_scale,
            )
            frames.append(frame)
            print(f"Frame {i + 1}/{n} (planet={angle:.1f} deg)")

        duration_ms = max(20, int(1000 / max(args.fps, 1)))
        frames[0].save(
            args.out,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
        )
        t_total = (time.perf_counter() - t_anim) * 1000.0
        print(f"Prep/LUT: {t_prep:.1f} ms | Animation ({n} frames, {args.width}x{args.height}): {t_total:.1f} ms")
        print(f"GIF saved to {args.out}")
        return

    planet = None if args.no_planet else planet_from_orbit(args.planet_angle, radius=args.planet_radius)

    t1 = time.perf_counter()
    result = render_scene_3d(
        skybox_mipmaps=sky_mipmaps,
        lut=lut,
        width=args.width,
        height=args.height,
        cam_pos=cam_pos,
        fov_deg=args.fov,
        rs=args.rs,
        planet=planet,
        show_disk=not args.no_disk,
        use_lut_aa=not args.no_aa,
        max_steps=steps,
        disk_spin_time=args.spin_time,
        bloom=not args.no_bloom,
        relativistic=not args.no_relativistic,
        use_hybrid_lut=use_hybrid,
        view_mode=args.view,
        sky_tile_scale=args.tile_scale,
    )
    t_render = (time.perf_counter() - t1) * 1000.0

    result.save(args.out)
    print(f"Prep/LUT: {t_prep:.1f} ms | Render ({args.width}x{args.height}): {t_render:.1f} ms")
    print(f"Image saved to {args.out}")


if __name__ == "__main__":
    main()
