"""
Interactive 3D Black Hole Gravitational Lensing Viewer (Pygame)
===============================================================
Kontrol:
  - Klik & geser di viewport : Orbit kamera 3D mengelilingi black hole
  - Scroll mouse             : Zoom jarak kamera
  - Panel kanan              : Slider Rs (Massa), Jarak Kamera, Sudut Orbit Planet,
                               serta tombol ganti skybox & toggle Disk / Planet / LUT AA.
"""

import time
import numpy as np
from PIL import Image
import pygame

from lensing3d import (
    build_deflection_lut,
    build_skybox_mipmaps,
    orbital_camera_position,
    planet_from_orbit,
    render_scene_3d,
)


def convert_to_surface(image: Image.Image, target_size: tuple[int, int] | None = None) -> pygame.Surface:
    """Mengonversi PIL Image RGB menjadi Pygame Surface, opsional di-scale dengan smoothscale."""
    surf = pygame.image.frombytes(image.tobytes(), image.size, image.mode)
    if target_size is not None and image.size != target_size:
        surf = pygame.transform.smoothscale(surf, target_size)
    return surf


def draw_slider(
    screen: pygame.Surface,
    font: pygame.font.Font,
    x: int,
    y: int,
    slider_width: int,
    label: str,
    value: float,
    min_value: float,
    max_value: float,
    fmt: str = ".2f",
) -> None:
    """Menggambar slider linier beserta label nilai saat ini pada panel kontrol."""
    text = font.render(f"{label}: {format(value, fmt)}", True, (235, 240, 250))
    screen.blit(text, (x, y - 26))

    pygame.draw.line(screen, (110, 120, 140), (x, y), (x + slider_width, y), 4)

    ratio = np.clip((value - min_value) / max(max_value - min_value, 1e-6), 0.0, 1.0)
    handle_x = int(x + ratio * slider_width)
    pygame.draw.line(screen, (95, 175, 255), (x, y), (handle_x, y), 4)
    pygame.draw.circle(screen, (130, 200, 255), (handle_x, y), 8)


def slider_value_linear(
    mouse_x: int, x: int, slider_width: int, min_value: float, max_value: float
) -> float:
    """Mengonversi posisi kursor X menjadi nilai slider linier di rentang [min_value, max_value]."""
    ratio = float(np.clip((mouse_x - x) / max(slider_width, 1), 0.0, 1.0))
    return min_value + ratio * (max_value - min_value)


def draw_button(
    screen: pygame.Surface,
    font: pygame.font.Font,
    rect: pygame.Rect,
    text: str,
    active: bool = False,
) -> None:
    """Menggambar tombol interaktif dengan highlight warna bila berstatus aktif."""
    bg = (55, 105, 155) if active else (55, 62, 78)
    border = (140, 200, 255) if active else (150, 160, 180)
    pygame.draw.rect(screen, bg, rect, border_radius=5)
    pygame.draw.rect(screen, border, rect, 2, border_radius=5)

    label = font.render(text, True, (245, 248, 255))
    screen.blit(label, label.get_rect(center=rect.center))


def main() -> None:
    """Entry point aplikasi interaktif 3D Black Hole Gravitational Lensing."""
    # Dimensi viewport 3D dan resolusi preview cepat saat drag / animasi
    view_w, view_h = 720, 480
    preview_w, preview_h = 200, 134
    panel_width = 260

    skyboxes = [
        ("Dark Space", "dark space skybox.png"),
        ("Multi-Colour", "multi-coloured skybox.png"),
        ("Starfield", "starfield_loop_2.jpg"),
        ("Porygon", "porygon.jpg"),
    ]
    sky_mipmaps: list[list[np.ndarray] | None] = [None] * len(skyboxes)
    bg_index = 0
    sky_mipmaps[bg_index] = build_skybox_mipmaps(Image.open(skyboxes[bg_index][1]))

    # Prekomputasi LUT pembelokan Bruneton sekali saja saat startup
    print("Precomputing Schwarzschild deflection LUT...")
    t0 = time.perf_counter()
    lut = build_deflection_lut(u_steps=64, angle_steps=192)
    print(f"LUT ready in {(time.perf_counter() - t0) * 1000:.1f} ms")

    pygame.init()
    screen = pygame.display.set_mode((view_w + panel_width, view_h))
    pygame.display.set_caption("3D Black Hole Gravitational Lensing (Bruneton + Groller)")
    font = pygame.font.SysFont(None, 22)
    small_font = pygame.font.SysFont(None, 18)

    # Parameter scene 3D
    rs = 1.0
    min_rs, max_rs = 0.4, 2.2

    cam_dist = 15.0
    min_dist, max_dist = 7.5, 30.0
    cam_yaw = 0.0
    cam_pitch = 14.0

    planet_orbit = 158.0
    min_orbit, max_orbit = 0.0, 360.0

    show_disk = True
    show_planet = True
    use_lut_aa = True
    bloom = True
    relativistic = True
    animating = False
    disk_spin = 0.0
    view_modes = ["shaded", "deflection", "lod", "fate"]
    view_idx = 0

    presets = [
        ("P1: Gargantua", 14.5, 0.0, 12.0, 158.0),
        ("P2: Ring", 15.0, 0.0, 2.0, 180.0),
        ("P3: Top", 18.0, 0.0, 72.0, 140.0),
    ]

    # Layout panel kontrol kanan
    sx = view_w + 25
    sw = panel_width - 50
    slider_y_rs = 42
    slider_y_dist = 92
    slider_y_planet = 142

    bh = 28
    gap = 6
    by = 170
    btn_next = pygame.Rect(sx, by + (bh + gap) * 0, sw, bh)
    btn_disk = pygame.Rect(sx, by + (bh + gap) * 1, sw, bh)
    btn_planet = pygame.Rect(sx, by + (bh + gap) * 2, sw, bh)
    btn_aa = pygame.Rect(sx, by + (bh + gap) * 3, sw, bh)
    btn_bloom = pygame.Rect(sx, by + (bh + gap) * 4, sw, bh)
    btn_rel = pygame.Rect(sx, by + (bh + gap) * 5, sw, bh)
    btn_view = pygame.Rect(sx, by + (bh + gap) * 6, sw, bh)
    btn_anim = pygame.Rect(sx, by + (bh + gap) * 7, sw, bh)

    pw = (sw - 8) // 3
    preset_y = by + (bh + gap) * 8 + 2
    btn_p1 = pygame.Rect(sx, preset_y, pw, 26)
    btn_p2 = pygame.Rect(sx + pw + 4, preset_y, pw, 26)
    btn_p3 = pygame.Rect(sx + (pw + 4) * 2, preset_y, sw - (pw + 4) * 2, 26)
    preset_btns = [btn_p1, btn_p2, btn_p3]

    active_slider = None
    orbiting = False
    last_mouse = (0, 0)
    needs_render = True
    render_preview = False
    last_render_ms = 0.0
    surface = pygame.Surface((view_w, view_h))

    clock = pygame.time.Clock()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    animating = not animating
                    needs_render, render_preview = True, animating
                elif event.key == pygame.K_v:
                    view_idx = (view_idx + 1) % len(view_modes)
                    needs_render, render_preview = True, animating
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    p_idx = event.key - pygame.K_1
                    _, cam_dist, cam_yaw, cam_pitch, planet_orbit = presets[p_idx]
                    needs_render, render_preview = True, animating

            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                if event.button == 1:
                    if sx <= mx <= sx + sw and abs(my - slider_y_rs) <= 15:
                        active_slider = "rs"
                        rs = slider_value_linear(mx, sx, sw, min_rs, max_rs)
                        needs_render, render_preview = True, True
                    elif sx <= mx <= sx + sw and abs(my - slider_y_dist) <= 15:
                        active_slider = "dist"
                        cam_dist = slider_value_linear(mx, sx, sw, min_dist, max_dist)
                        needs_render, render_preview = True, True
                    elif sx <= mx <= sx + sw and abs(my - slider_y_planet) <= 15:
                        active_slider = "planet"
                        planet_orbit = slider_value_linear(mx, sx, sw, min_orbit, max_orbit)
                        needs_render, render_preview = True, True
                    elif btn_next.collidepoint(mx, my):
                        bg_index = (bg_index + 1) % len(skyboxes)
                        if sky_mipmaps[bg_index] is None:
                            sky_mipmaps[bg_index] = build_skybox_mipmaps(Image.open(skyboxes[bg_index][1]))
                        needs_render, render_preview = True, False
                    elif btn_disk.collidepoint(mx, my):
                        show_disk = not show_disk
                        needs_render, render_preview = True, False
                    elif btn_planet.collidepoint(mx, my):
                        show_planet = not show_planet
                        needs_render, render_preview = True, False
                    elif btn_aa.collidepoint(mx, my):
                        use_lut_aa = not use_lut_aa
                        needs_render, render_preview = True, False
                    elif btn_bloom.collidepoint(mx, my):
                        bloom = not bloom
                        needs_render, render_preview = True, False
                    elif btn_rel.collidepoint(mx, my):
                        relativistic = not relativistic
                        needs_render, render_preview = True, False
                    elif btn_view.collidepoint(mx, my):
                        view_idx = (view_idx + 1) % len(view_modes)
                        needs_render, render_preview = True, False
                    elif btn_anim.collidepoint(mx, my):
                        animating = not animating
                        needs_render, render_preview = True, animating
                    elif btn_p1.collidepoint(mx, my):
                        _, cam_dist, cam_yaw, cam_pitch, planet_orbit = presets[0]
                        needs_render, render_preview = True, animating
                    elif btn_p2.collidepoint(mx, my):
                        _, cam_dist, cam_yaw, cam_pitch, planet_orbit = presets[1]
                        needs_render, render_preview = True, animating
                    elif btn_p3.collidepoint(mx, my):
                        _, cam_dist, cam_yaw, cam_pitch, planet_orbit = presets[2]
                        needs_render, render_preview = True, animating
                    elif mx < view_w:
                        orbiting = True
                        last_mouse = (mx, my)

            elif event.type == pygame.MOUSEWHEEL:
                cam_dist = float(np.clip(cam_dist - event.y * 1.2, min_dist, max_dist))
                needs_render, render_preview = True, False

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1 and (active_slider is not None or orbiting):
                    active_slider = None
                    orbiting = False
                    # Render ulang full-resolution saat pengguna melepas drag/slider
                    needs_render, render_preview = True, False

            elif event.type == pygame.MOUSEMOTION:
                mx, my = event.pos
                if active_slider == "rs":
                    rs = slider_value_linear(mx, sx, sw, min_rs, max_rs)
                    needs_render, render_preview = True, True
                elif active_slider == "dist":
                    cam_dist = slider_value_linear(mx, sx, sw, min_dist, max_dist)
                    needs_render, render_preview = True, True
                elif active_slider == "planet":
                    planet_orbit = slider_value_linear(mx, sx, sw, min_orbit, max_orbit)
                    needs_render, render_preview = True, True
                elif orbiting:
                    dx = mx - last_mouse[0]
                    dy = my - last_mouse[1]
                    last_mouse = (mx, my)
                    cam_yaw = (cam_yaw - dx * 0.45) % 360.0
                    cam_pitch = float(np.clip(cam_pitch + dy * 0.35, -80.0, 80.0))
                    needs_render, render_preview = True, True

        if animating:
            disk_spin += 0.14
            planet_orbit = (planet_orbit + 1.8) % 360.0
            needs_render = True
            render_preview = True

        if needs_render:
            rw, rh = (preview_w, preview_h) if render_preview else (view_w, view_h)
            steps = 80 if render_preview else 125
            cam_pos = orbital_camera_position(cam_dist, cam_yaw, cam_pitch)
            planet = planet_from_orbit(planet_orbit) if show_planet else None

            t_start = time.perf_counter()
            img = render_scene_3d(
                skybox_mipmaps=sky_mipmaps[bg_index],
                lut=lut,
                width=rw,
                height=rh,
                cam_pos=cam_pos,
                fov_deg=52.0,
                rs=rs,
                planet=planet,
                show_disk=show_disk,
                use_lut_aa=use_lut_aa,
                max_steps=steps,
                disk_spin_time=disk_spin,
                bloom=bloom,
                relativistic=relativistic,
                view_mode=view_modes[view_idx],
            )
            last_render_ms = (time.perf_counter() - t_start) * 1000.0
            surface = convert_to_surface(img, target_size=(view_w, view_h))
            needs_render = False

        # Gambar viewport dan panel UI
        screen.blit(surface, (0, 0))
        screen.fill((20, 24, 34), (view_w, 0, panel_width, view_h))

        draw_slider(screen, font, sx, slider_y_rs, sw, "Radius Rs (Mass)", rs, min_rs, max_rs, ".2f")
        draw_slider(screen, font, sx, slider_y_dist, sw, "Cam Distance", cam_dist, min_dist, max_dist, ".1f")
        draw_slider(screen, font, sx, slider_y_planet, sw, "Planet Orbit (deg)", planet_orbit, min_orbit, max_orbit, ".0f")

        draw_button(screen, small_font, btn_next, f"Sky: {skyboxes[bg_index][0]}", active=False)
        draw_button(screen, small_font, btn_disk, f"Accretion Disk: {'ON' if show_disk else 'OFF'}", active=show_disk)
        draw_button(screen, small_font, btn_planet, f"3D Planet: {'ON' if show_planet else 'OFF'}", active=show_planet)
        draw_button(screen, small_font, btn_aa, f"Bruneton LUT AA: {'ON' if use_lut_aa else 'OFF'}", active=use_lut_aa)
        draw_button(screen, small_font, btn_bloom, f"HDR Bloom: {'ON' if bloom else 'OFF'}", active=bloom)
        draw_button(screen, small_font, btn_rel, f"Relativistic: {'ON' if relativistic else 'OFF'}", active=relativistic)
        draw_button(screen, small_font, btn_view, f"View: {view_modes[view_idx]}", active=(view_idx != 0))
        draw_button(screen, small_font, btn_anim, f"Animate: {'Pause' if animating else 'Play'}", active=animating)

        for btn, label in zip(preset_btns, ["P1", "P2", "P3"]):
            draw_button(screen, small_font, btn, label, active=False)

        info = small_font.render(
            f"{last_render_ms:.0f} ms | Drag: Orbit | Space: Anim | V: View | 1-3: Presets",
            True,
            (170, 185, 205),
        )
        screen.blit(info, (10, view_h - 24))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
