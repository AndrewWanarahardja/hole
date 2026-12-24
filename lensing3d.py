"""
3D Schwarzschild Gravitational Lensing Renderer
===============================================
Terinspirasi dari dua paper utama:
1. Eric Bruneton (2020) — "Real-time High-Quality Rendering of Non-Rotating Black Holes":
   - Precomputed 2D Deflection Lookup Table (LUT) yang invarian skala (u = rs / r, delta).
   - Mipmap skybox prefiltering untuk anti-aliasing di sekitar photon sphere.
   - Accretion disk fisik dengan gravitational redshift, relativistic Doppler beaming,
     konversi blackbody-ke-RGB, dan ACES filmic tone mapping.
2. Eduard Gröller (1995) — "Nonlinear Ray Tracing: Visualizing Strange Worlds":
   - Integrasi numerik sinar melengkung 3D (Velocity Verlet SoA) dengan adaptive step size.
   - Uji interseksi segmen piecewise-linear terhadap objek 3D (sphere planet & equatorial disk)
     sehingga menghasilkan primary dan secondary lensed images secara alami.
"""

from dataclasses import dataclass
import numpy as np
from PIL import Image


# Tabel konversi sRGB (uint8) -> Linear RGB (float32) sekali hitung untuk mempercepat mipmap
_SRGB_TO_LINEAR = (np.arange(256, dtype=np.float32) / 255.0) ** 2.2


# ---------------------------------------------------------------------------
# Struktur Data Scene & LUT
# ---------------------------------------------------------------------------

@dataclass
class DeflectionLUT:
    """Menyimpan tabel prekomputasi pembelokan cahaya (ala Bruneton)."""
    u_min: float
    u_max: float
    u_steps: int
    angle_steps: int
    deflection: np.ndarray  # Bentuk (u_steps, angle_steps): sudut belok sisa ke tak hingga (rad)


@dataclass
class Planet3D:
    """Representasi objek 3D standar berbentuk bola (planet) dalam ruang 3D."""
    center: np.ndarray      # Posisi 3D pusat planet (x, y, z)
    radius: float           # Radius bola planet
    spin_angle: float = 0.0 # Rotasi permukaan planet (rad)


def orbital_camera_position(distance: float, yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """
    Menghitung posisi 3D kamera dalam koordinat bola (distance, yaw, pitch)
    yang selalu mengarah ke black hole di titik pusat (0, 0, 0).
    """
    yaw = np.radians(yaw_deg)
    pitch = np.radians(np.clip(pitch_deg, -82.0, 82.0))
    cos_p = np.cos(pitch)
    return np.array(
        [
            distance * cos_p * np.sin(yaw),
            distance * np.sin(pitch),
            distance * cos_p * np.cos(yaw),
        ],
        dtype=np.float32,
    )


def planet_from_orbit(
    orbit_deg: float, orbit_radius: float = 10.5, height_offset: float = 1.4, radius: float = 1.5
) -> Planet3D:
    """
    Membuat objek Planet3D pada posisi orbit melingkar di sekitar black hole.
    Sudut 180 derajat menempatkan planet tepat di belakang black hole dari sudut pandang yaw = 0.
    """
    ang = np.radians(orbit_deg)
    center = np.array(
        [
            orbit_radius * np.sin(ang),
            height_offset * np.cos(ang * 0.5),
            orbit_radius * np.cos(ang),
        ],
        dtype=np.float32,
    )
    return Planet3D(center=center, radius=radius, spin_angle=ang * 0.8)


# ---------------------------------------------------------------------------
# 1. Prekomputasi & Tekstur (Inspirasi: Eric Bruneton 2020)
# ---------------------------------------------------------------------------

# Daftar preset skybox bawaan proyek (label UI, path file)
SKYBOX_PRESETS: dict[str, str] = {
    "dark": "dark space skybox.png",
    "multi": "multi-coloured skybox.png",
    "starfield": "starfield_loop_2.jpg",
    "porygon": "porygon.jpg",
}


def build_skybox_mipmaps(image: Image.Image, max_levels: int = 8) -> list[np.ndarray]:
    """
    Membangun piramida mipmap (linear RGB float32) dari gambar latar belakang equirectangular.
    Setiap level menurunkan resolusi 2x agar sampling di dekat photon sphere tidak aliasing.
    """
    rgb_img = image.convert("RGB")
    mipmaps: list[np.ndarray] = []

    current = rgb_img
    for _ in range(max_levels):
        # Lookup tabel sRGB -> Linear RGB O(1) per channel
        mipmaps.append(_SRGB_TO_LINEAR[np.asarray(current)])

        w, h = current.size
        if w <= 16 or h <= 16:
            break
        current = current.resize((max(1, w // 2), max(1, h // 2)), Image.Resampling.BILINEAR)

    return mipmaps


def infer_skybox_tile_scale(mipmaps: list[np.ndarray]) -> float:
    """
    Menentukan faktor tiling UV secara otomatis berdasarkan dimensi tekstur skybox:
      - 1.0 untuk panorama equirectangular 2:1 beresolusi tinggi (mis. 4096x2048) agar
        pemetaan bola 360x180 derajat mulus tanpa pengulangan atau lipatan di ekuator.
      - 2.0 untuk gambar latar kecil non-equirectangular lama agar tetap tajam di FOV sempit.
    """
    h, w, _ = mipmaps[0].shape
    aspect = w / max(h, 1)
    if w >= 1024 and abs(aspect - 2.0) < 0.05:
        return 1.0
    return 2.0


def build_deflection_lut(u_steps: int = 64, angle_steps: int = 192) -> DeflectionLUT:
    """
    Membuat Lookup Table (LUT) 2D terprekomputasi untuk pembelokan sinar di metrik Schwarzschild.
    Tabel bersifat scale-invariant karena diparameterisasi oleh:
      - u = rs / r  (invers jarak ternormalisasi terhadap Schwarzschild radius)
      - delta       (sudut awal sinar terhadap vektor radial keluar r_hat, dalam [0, pi])

    Menggunakan integrasi 2D SoA Velocity Verlet (1 evaluasi percepatan per langkah).
    """
    u_min = 0.002
    u_max = 0.50  # Hingga r = 2 * rs (cukup dekat dengan photon sphere 1.5 * rs)

    u_vals = np.linspace(u_min, u_max, u_steps, dtype=np.float32)
    delta_vals = np.linspace(0.0, np.pi, angle_steps, dtype=np.float32)

    uu, dd = np.meshgrid(u_vals, delta_vals, indexing="ij")
    u_flat = uu.ravel()
    d_flat = dd.ravel()

    # Integrasi 2D pada bidang orbital (z = 0) dengan rs = 1.0
    px = (1.0 / u_flat).astype(np.float32)
    py = np.zeros_like(px)

    # Kecepatan awal eksak pengamat statis Schwarzschild (v_r = cos(delta), v_t = sin(delta)/sqrt(1-u))
    inv_metric = 1.0 / np.sqrt(np.maximum(1.0 - u_flat, 1e-5))
    vx = np.cos(d_flat).astype(np.float32)
    vy = (np.sin(d_flat) * inv_metric).astype(np.float32)
    delta_ode = np.arctan2(vy, vx).astype(np.float32)

    # Momentum sudut spesifik h = |r x v| = r0 * v_t
    c_h2 = (-1.5 * (px * vy - py * vx) ** 2).astype(np.float32)

    r2 = px * px + py * py
    r = np.sqrt(r2)
    inv_r5 = c_h2 / np.maximum(r2 * r2 * r, 1e-12)
    ax = inv_r5 * px
    ay = inv_r5 * py

    # Sinar tepat menuju pusat (delta ~ pi) atau tepat menjauh (delta ~ 0) tidak membelok
    active_idx = np.nonzero((d_flat > 1e-4) & (d_flat < np.pi - 1e-4))[0]
    total_deflection = np.zeros(len(u_flat), dtype=np.float32)
    r_final = r.copy()

    px_a, py_a = px[active_idx], py[active_idx]
    vx_a, vy_a = vx[active_idx], vy[active_idx]
    ax_a, ay_a = ax[active_idx], ay[active_idx]
    c_h2_a = c_h2[active_idx]
    r_a = r[active_idx]

    r_far = 250.0
    max_steps = 300

    for _ in range(max_steps):
        if len(active_idx) == 0:
            break

        # Langkah adaptif: rapat dekat photon sphere, longgar saat jauh
        dt = np.clip(0.06 * np.maximum(r_a - 1.0, 0.06), 0.015, 8.0)
        half_dt = 0.5 * dt

        vx_old = vx_a.copy()
        vy_old = vy_a.copy()

        # Velocity Verlet (Kick-Drift-Kick)
        vx_a += ax_a * half_dt
        vy_a += ay_a * half_dt
        px_a += vx_a * dt
        py_a += vy_a * dt

        r2_a = px_a * px_a + py_a * py_a
        r_a = np.sqrt(r2_a)
        inv_r5_a = c_h2_a / np.maximum(r2_a * r2_a * r_a, 1e-12)
        ax_a = inv_r5_a * px_a
        ay_a = inv_r5_a * py_a

        vx_a += ax_a * half_dt
        vy_a += ay_a * half_dt

        # Akumulasi sudut belok inkremental (bebas branch-cut wrapping 2*pi)
        cross_v = vx_old * vy_a - vy_old * vx_a
        dot_v = vx_old * vx_a + vy_old * vy_a
        d_turn = np.arctan2(cross_v, dot_v)
        total_deflection[active_idx] += np.maximum(d_turn, 0.0)

        done = (r_a <= 1.02) | (r_a >= r_far)
        if np.any(done):
            r_final[active_idx[done]] = r_a[done]
            keep = ~done
            active_idx = active_idx[keep]
            px_a, py_a = px_a[keep], py_a[keep]
            vx_a, vy_a = vx_a[keep], vy_a[keep]
            ax_a, ay_a = ax_a[keep], ay_a[keep]
            c_h2_a = c_h2_a[keep]
            r_a = r_a[keep]

    if len(active_idx) > 0:
        r_final[active_idx] = r_a

    # Bersihkan sinar yang tertangkap horizon; tambahkan offset (delta_ode - delta)
    # agar sudut belok selaras dengan basis ortonormal pengamat statis lokal.
    captured = r_final <= 1.15
    deflection = np.where(
        captured | (d_flat <= 1e-4), 0.0, (delta_ode - d_flat) + total_deflection
    )
    deflection_2d = deflection.reshape(u_steps, angle_steps).astype(np.float32)

    return DeflectionLUT(
        u_min=u_min,
        u_max=u_max,
        u_steps=u_steps,
        angle_steps=angle_steps,
        deflection=deflection_2d,
    )


def lookup_deflection_lut(
    lut: DeflectionLUT, u: np.ndarray, delta: np.ndarray
) -> np.ndarray:
    """
    Melakukan interpolasi bilinear pada DeflectionLUT dalam waktu O(1) per sinar.
    Mengembalikan sudut belok sisa ke tak hingga (rad).
    """
    u_norm = (np.clip(u, lut.u_min, lut.u_max) - lut.u_min) / (lut.u_max - lut.u_min)
    d_norm = np.clip(delta, 0.0, np.pi) / np.pi

    fu = u_norm * (lut.u_steps - 1)
    fd = d_norm * (lut.angle_steps - 1)

    i0 = np.floor(fu).astype(np.int32)
    j0 = np.floor(fd).astype(np.int32)
    i1 = np.minimum(i0 + 1, lut.u_steps - 1)
    j1 = np.minimum(j0 + 1, lut.angle_steps - 1)

    wu = fu - i0
    wd = fd - j0

    table = lut.deflection
    return (
        table[i0, j0] * (1.0 - wu) * (1.0 - wd)
        + table[i0, j1] * (1.0 - wu) * wd
        + table[i1, j0] * wu * (1.0 - wd)
        + table[i1, j1] * wu * wd
    )


def _sample_equirect_level(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Helper bilinear sampling tekstur equirectangular (wrap horizontal, clamp vertikal)."""
    h, w, _ = tex.shape
    fx = (u % 1.0) * w
    fy = np.clip(v, 0.0, 1.0) * (h - 1)

    x0 = np.floor(fx).astype(np.int32) % w
    y0 = np.floor(fy).astype(np.int32)
    x1 = (x0 + 1) % w
    y1 = np.minimum(y0 + 1, h - 1)

    wx = (fx - np.floor(fx))[:, None]
    wy = (fy - y0)[:, None]

    top = tex[y0, x0] * (1.0 - wx) + tex[y0, x1] * wx
    bot = tex[y1, x0] * (1.0 - wx) + tex[y1, x1] * wx
    return top * (1.0 - wy) + bot * wy


def sample_skybox_mipmapped(
    mipmaps: list[np.ndarray],
    directions: np.ndarray,
    beam_stretch: np.ndarray,
    use_mipmaps: bool = True,
    tile_scale: float | None = None,
) -> np.ndarray:
    """
    Mengambil warna skybox 3D menggunakan pemetaan equirectangular + pemilihan mipmap (trilinear).
    Level mipmap ditentukan dari faktor pelebaran beam (beam_stretch) agar area dekat
    photon sphere halus dan bebas shimmering/aliasing.
    """
    if tile_scale is None:
        tile_scale = infer_skybox_tile_scale(mipmaps)

    dx = directions[:, 0]
    dy = np.clip(directions[:, 1], -1.0, 1.0)
    dz = directions[:, 2]

    u = np.arctan2(dz, dx) / (2.0 * np.pi) + 0.5
    v = np.arccos(dy) / np.pi

    if abs(tile_scale - 1.0) > 1e-6:
        # Tiling halus + pantulan vertikal (mirrored repeat) untuk latar kecil non-equirectangular
        u = u * tile_scale
        v_mod = np.mod(v * tile_scale, 2.0)
        v = np.where(v_mod > 1.0, 2.0 - v_mod, v_mod)

    if not use_mipmaps or len(mipmaps) <= 1:
        return _sample_equirect_level(mipmaps[0], u, v)

    max_lod = float(len(mipmaps) - 1)
    lod = np.clip(np.log2(np.maximum(1.0, beam_stretch)), 0.0, max_lod)

    lvl0 = np.floor(lod).astype(np.int32)
    lvl1 = np.minimum(lvl0 + 1, len(mipmaps) - 1)
    frac = (lod - lvl0).astype(np.float32)

    out = np.zeros((len(u), 3), dtype=np.float32)

    # Evaluasi hanya pada level mipmap yang benar-benar terpakai (skip lvl1 saat frac ~ 0)
    has_blend = frac > 1e-3
    for lvl in range(len(mipmaps)):
        m0 = lvl0 == lvl
        if np.any(m0):
            c0 = _sample_equirect_level(mipmaps[lvl], u[m0], v[m0])
            out[m0] += c0 * (1.0 - frac[m0])[:, None]

        m1 = has_blend & (lvl1 == lvl)
        if np.any(m1):
            c1 = _sample_equirect_level(mipmaps[lvl], u[m1], v[m1])
            out[m1] += c1 * frac[m1, None]

    return out


# ---------------------------------------------------------------------------
# 2. Nonlinear Ray Tracing 3D (Inspirasi: Eduard Gröller 1995)
# ---------------------------------------------------------------------------

def generate_camera_rays(
    width: int,
    height: int,
    cam_pos: np.ndarray,
    cam_target: np.ndarray,
    fov_deg: float,
    rs: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Membangun berkas sinar 3D dari kamera pinhole serta menerapkan koreksi kecepatan awal
    pengamat statis Schwarzschild agar parameter impak b = r0 * sin(delta) / sqrt(1 - rs/r0)
    cocok secara eksak dengan relativitas umum.

    Mengembalikan (pos0, vel0, h2, local_dirs) berbentuk (N, 3), (N, 3), (N,), (N, 3).
    """
    forward = cam_target - cam_pos
    forward = forward / np.linalg.norm(forward)

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(forward, world_up))) > 0.99:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)

    aspect = width / float(height)
    tan_half = np.tan(np.radians(fov_deg) * 0.5)

    # Koordinat layar ternormalisasi [-1, 1]
    xs = (np.linspace(0.5, width - 0.5, width, dtype=np.float32) / width * 2.0 - 1.0) * aspect * tan_half
    ys = (1.0 - np.linspace(0.5, height - 0.5, height, dtype=np.float32) / height * 2.0) * tan_half
    gx, gy = np.meshgrid(xs, ys)

    dirs = (
        forward[None, None, :]
        + gx[:, :, None] * right[None, None, :]
        + gy[:, :, None] * up[None, None, :]
    ).reshape(-1, 3)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    n_rays = dirs.shape[0]
    pos0 = np.broadcast_to(cam_pos.astype(np.float32), (n_rays, 3)).copy()

    # Koreksi metrik Schwarzschild pada posisi kamera r0
    r0 = float(np.linalg.norm(cam_pos))
    r_hat = cam_pos / max(r0, 1e-6)
    inv_metric = 1.0 / np.sqrt(max(1.0 - rs / max(r0, rs + 1e-4), 1e-4))

    d_dot_r = np.sum(dirs * r_hat[None, :], axis=1, keepdims=True)
    d_radial = d_dot_r * r_hat[None, :]
    d_tangential = dirs - d_radial

    vel0 = (d_radial + d_tangential * inv_metric).astype(np.float32)

    # Momentum sudut spesifik kuadrat h^2 = |r x v|^2 (konstan sepanjang geodesik!)
    cross = np.cross(pos0, vel0)
    h2 = np.sum(cross * cross, axis=1).astype(np.float32)

    return pos0, vel0, h2, dirs.astype(np.float32)


def intersect_segment_sphere(
    p0: np.ndarray, p1: np.ndarray, center: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Uji interseksi segmen garis [p0, p1] dengan objek 3D bola (sphere planet),
    sesuai konsep piecewise-linear curved ray intersection dari Gröller (1995).

    Mengembalikan (hit_mask, t_hit, hit_pos) untuk sinar yang menabrak permukaan bola.
    """
    seg = p1 - p0
    oc = p0 - center[None, :]

    a = np.sum(seg * seg, axis=1)
    b = 2.0 * np.sum(oc * seg, axis=1)
    c = np.sum(oc * oc, axis=1) - radius * radius

    disc = b * b - 4.0 * a * c
    valid = (disc >= 0.0) & (a > 1e-12)

    t_hit = np.full(len(p0), np.inf, dtype=np.float32)
    if np.any(valid):
        sqrt_d = np.sqrt(np.maximum(disc[valid], 0.0))
        denom = 2.0 * a[valid]
        t1 = (-b[valid] - sqrt_d) / denom
        t2 = (-b[valid] + sqrt_d) / denom

        # Pilih akar terkecil yang berada di dalam interval segmen [0, 1]
        t_cand = np.where((t1 >= 0.0) & (t1 <= 1.0), t1, np.where((t2 >= 0.0) & (t2 <= 1.0), t2, np.inf))
        t_hit[valid] = t_cand

    hit_mask = np.isfinite(t_hit)
    hit_pos = np.empty((int(np.sum(hit_mask)), 3), dtype=np.float32)
    if np.any(hit_mask):
        hit_pos = p0[hit_mask] + t_hit[hit_mask, None] * seg[hit_mask]

    return hit_mask, t_hit, hit_pos


def intersect_segment_disk(
    p0: np.ndarray, p1: np.ndarray, r_in: float, r_out: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Mendeteksi apakah segmen sinar melengkung [p0, p1] memotong bidang ekuator y = 0
    di dalam annulus piringan akresi (r_in <= r <= r_out).
    Mengembalikan (hit_mask, t_hit, hit_pos).
    """
    y0 = p0[:, 1]
    y1 = p1[:, 1]
    crossed = (y0 * y1) <= 0.0
    denom = y1 - y0
    crossed &= np.abs(denom) > 1e-9

    hit_mask = np.zeros(len(p0), dtype=bool)
    t_hit = np.full(len(p0), np.inf, dtype=np.float32)
    hit_pos = np.empty((0, 3), dtype=np.float32)

    if not np.any(crossed):
        return hit_mask, t_hit, hit_pos

    idx = np.nonzero(crossed)[0]
    t = -y0[idx] / denom[idx]
    in_seg = (t >= 0.0) & (t <= 1.0)
    idx = idx[in_seg]
    if len(idx) == 0:
        return hit_mask, t_hit, hit_pos

    t = t[in_seg]
    cand_pos = p0[idx] + t[:, None] * (p1[idx] - p0[idx])
    r = np.sqrt(cand_pos[:, 0] ** 2 + cand_pos[:, 2] ** 2)
    in_ring = (r >= r_in) & (r <= r_out)

    hit_idx = idx[in_ring]
    hit_mask[hit_idx] = True
    t_hit[hit_idx] = t[in_ring]
    hit_pos = cand_pos[in_ring]
    return hit_mask, t_hit, hit_pos


# ---------------------------------------------------------------------------
# 3. Shading Fisik: Planet 3D, Blackbody, Accretion Disk & Tone Mapping
# ---------------------------------------------------------------------------

def blackbody_to_rgb(temp_kelvin: np.ndarray) -> np.ndarray:
    """
    Mengonversi suhu benda hitam (Kelvin) menjadi warna linear RGB (inspirasi Bruneton 2020).
    Menggunakan aproksimasi lokus Planckian (Tanner Helland) lalu dilinearisasi.
    """
    t = np.clip(temp_kelvin, 1000.0, 40000.0) / 100.0

    r = np.where(t <= 66.0, 255.0, 329.698727446 * np.power(np.maximum(t - 60.0, 1e-4), -0.1332047592))
    g = np.where(
        t <= 66.0,
        99.4708025861 * np.log(np.maximum(t, 1e-4)) - 161.1195681661,
        288.1221695283 * np.power(np.maximum(t - 60.0, 1e-4), -0.0755148492),
    )
    b = np.where(
        t >= 66.0,
        255.0,
        np.where(t <= 19.0, 0.0, 138.5177312231 * np.log(np.maximum(t - 10.0, 1e-4)) - 305.0447927307),
    )

    srgb = np.clip(np.stack([r, g, b], axis=-1) / 255.0, 0.0, 1.0).astype(np.float32)
    return srgb ** 2.2


def shade_accretion_disk(
    hit_pos: np.ndarray,
    ray_dir: np.ndarray,
    rs: float,
    r_in: float,
    r_out: float,
    spin_time: float = 0.0,
    relativistic: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Menghitung emisi cahaya dan opasitas piringan akresi dengan efek relativistik:
      - Profil suhu radial T(r) ~ (r_in / r)^0.75 (Novikov-Thorne sederhana)
      - Kecepatan orbit Keplerian lokal v_loc = sqrt(rs / (2 * (r - rs)))
      - Faktor pergeseran frekuensi g (gravitational redshift + Doppler beaming):
            g = sqrt(1 - 1.5 * rs / r) / (1 + v_loc * (v_orb_hat . ray_dir_hat))
      - Warna benda hitam bergeser suhu T_obs = g * T_emit dan intensitas ~ g^3.2.
    """
    x = hit_pos[:, 0]
    z = hit_pos[:, 2]
    r = np.sqrt(x * x + z * z)
    phi = np.arctan2(z, x)

    # Arah orbit berlawanan jarum jam pada bidang XZ: (-z/r, 0, x/r)
    v_orb_hat = np.stack([-z / np.maximum(r, 1e-6), np.zeros_like(r), x / np.maximum(r, 1e-6)], axis=-1)

    d_norm = ray_dir / np.maximum(np.linalg.norm(ray_dir, axis=1, keepdims=True), 1e-6)
    cos_alpha = np.sum(v_orb_hat * d_norm, axis=1)

    # Kecepatan lokal pengamat statis & faktor redshift gabungan Schwarzschild
    if relativistic:
        v_loc = np.sqrt(np.clip(rs / (2.0 * np.maximum(r - rs, 0.1 * rs)), 0.0, 0.85))
        grav_factor = np.sqrt(np.clip(1.0 - 1.5 * rs / np.maximum(r, 1.51 * rs), 0.05, 1.0))
        g = grav_factor / np.maximum(1.0 + v_loc * cos_alpha, 0.2)
    else:
        g = np.ones_like(r)

    # Profil suhu radial dan pola filamen spiral plasma prosedural
    u_rad = np.clip((r - r_in) / max(r_out - r_in, 1e-5), 0.0, 1.0)
    t_emit = 7200.0 * np.power(r_in / np.maximum(r, r_in), 0.75)
    t_obs = g * t_emit

    # Pola cincin & spiral halus agar struktur gas piringan terlihat realistis
    spiral_phase = 3.0 * phi + 7.5 * np.log(np.maximum(r / r_in, 1.0)) - spin_time
    rings = 0.65 + 0.35 * np.sin(18.0 * u_rad + 0.8 * np.sin(spiral_phase))
    filaments = 0.75 + 0.25 * np.sin(spiral_phase) * np.cos(2.0 * phi - 5.0 * u_rad)

    # Peluruhan halus di tepi dalam (ISCO) dan tepi luar piringan
    edge_fade = np.sin(np.clip(u_rad, 0.0, 1.0) * np.pi) ** 0.65 * (1.0 - u_rad) ** 0.85

    color = blackbody_to_rgb(t_obs)
    beaming = np.power(np.clip(g, 0.25, 2.2), 3.2)
    intensity = 2.4 * beaming * rings * filaments * edge_fade

    emission = color * intensity[:, None]
    opacity = np.clip(0.82 * edge_fade * (0.6 + 0.4 * rings), 0.0, 0.92).astype(np.float32)
    return emission.astype(np.float32), opacity


def shade_planet(
    hit_pos: np.ndarray,
    ray_dir: np.ndarray,
    planet: Planet3D,
    rs: float,
    relativistic: bool = True,
) -> np.ndarray:
    """
    Melakukan shading 3D standar pada sphere planet:
      - Normal permukaan analitik n = (hit_pos - center) / radius
      - Tekstur permukaan planet prosedural (pita lintang + benua/awan bergelombang)
      - Pencahayaan Lambertian + Blinn-Phong specular dari sumber cahaya piringan akresi (origin)
      - Efek Fresnel rim atmosfer + gravitational redshift ringan sesuai jarak ke black hole.
    """
    n = (hit_pos - planet.center[None, :]) / max(planet.radius, 1e-6)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)

    view_dir = -ray_dir / np.maximum(np.linalg.norm(ray_dir, axis=1, keepdims=True), 1e-6)

    # Koordinat bola lokal untuk tekstur prosedural planet
    lon = np.arctan2(n[:, 2], n[:, 0]) + planet.spin_angle
    lat = np.arcsin(np.clip(n[:, 1], -1.0, 1.0))

    # Pola prosedural benua, samudra, dan pita awan
    land_noise = (
        np.sin(2.5 * lon + 1.2 * np.cos(3.0 * lat)) * np.cos(2.0 * lat - 0.5 * np.sin(2.0 * lon))
        + 0.45 * np.sin(6.0 * lon - 5.0 * lat)
        + 0.25 * np.cos(10.0 * lat + 4.0 * lon)
    )
    is_land = np.clip((land_noise - 0.05) * 3.5, 0.0, 1.0)[:, None]
    polar_ice = np.clip((np.abs(n[:, 1]) - 0.72) * 5.0, 0.0, 1.0)[:, None]
    clouds = np.clip(
        (np.sin(4.0 * lon + 3.0 * np.sin(4.0 * lat)) * np.cos(5.0 * lat) - 0.35) * 2.5,
        0.0,
        0.75,
    )[:, None]

    ocean_col = np.array([[0.04, 0.16, 0.42]], dtype=np.float32)
    land_col = np.array([[0.16, 0.34, 0.14]], dtype=np.float32)
    desert_col = np.array([[0.48, 0.36, 0.20]], dtype=np.float32)
    ice_col = np.array([[0.82, 0.88, 0.94]], dtype=np.float32)
    cloud_col = np.array([[0.90, 0.92, 0.95]], dtype=np.float32)

    equator_dry = np.exp(-((lat / 0.45) ** 2))[:, None]
    terrain = land_col * (1.0 - 0.55 * equator_dry) + desert_col * (0.55 * equator_dry)
    albedo = ocean_col * (1.0 - is_land) + terrain * is_land
    albedo = albedo * (1.0 - polar_ice) + ice_col * polar_ice
    albedo = albedo * (1.0 - clouds) + cloud_col * clouds

    # Sumber cahaya utama dari piringan akresi hangat di sekitar origin (0, 0, 0)
    to_light = -hit_pos
    light_dir = to_light / np.maximum(np.linalg.norm(to_light, axis=1, keepdims=True), 1e-6)
    diff = np.maximum(np.sum(n * light_dir, axis=1, keepdims=True), 0.0)

    # Kilau specular (terutama di area samudra)
    half_vec = light_dir + view_dir
    half_vec /= np.maximum(np.linalg.norm(half_vec, axis=1, keepdims=True), 1e-6)
    spec = np.power(np.maximum(np.sum(n * half_vec, axis=1, keepdims=True), 0.0), 28.0)
    ocean_mask = (1.0 - is_land) * (1.0 - clouds) * (1.0 - polar_ice)

    # Fresnel atmospheric rim glow
    ndotv = np.clip(np.sum(n * view_dir, axis=1, keepdims=True), 0.0, 1.0)
    fresnel = np.power(1.0 - ndotv, 3.2) * (0.25 + 0.75 * diff)
    atmo_col = np.array([[0.22, 0.55, 1.0]], dtype=np.float32)

    # Warna cahaya piringan hangat + cahaya ambient bintang dingin
    warm_light = np.array([[1.25, 1.02, 0.82]], dtype=np.float32)
    ambient_light = np.array([[0.09, 0.11, 0.16]], dtype=np.float32)

    lit = albedo * (ambient_light + warm_light * diff) + warm_light * spec * (0.35 * ocean_mask + 0.04)
    lit += atmo_col * fresnel * 0.65

    # Redshift gravitasi halus berdasarkan jarak permukaan planet ke black hole
    if relativistic:
        r_hit = np.linalg.norm(hit_pos, axis=1, keepdims=True)
        grav_shift = np.sqrt(np.clip(1.0 - rs / np.maximum(r_hit, 1.05 * rs), 0.25, 1.0))
        return (lit * grav_shift).astype(np.float32)
    return lit.astype(np.float32)


def _blur_1d_5tap(img: np.ndarray, axis: int) -> np.ndarray:
    """Separable 5-tap Gaussian blur cepat pada satu sumbu memakai padding tepi."""
    p = np.pad(img, ((2, 2), (0, 0), (0, 0)) if axis == 0 else ((0, 0), (2, 2), (0, 0)), mode="edge")
    if axis == 0:
        return (
            0.06136 * p[:-4]
            + 0.24477 * p[1:-3]
            + 0.38774 * p[2:-2]
            + 0.24477 * p[3:-1]
            + 0.06136 * p[4:]
        )
    return (
        0.06136 * p[:, :-4]
        + 0.24477 * p[:, 1:-3]
        + 0.38774 * p[:, 2:-2]
        + 0.24477 * p[:, 3:-1]
        + 0.06136 * p[:, 4:]
    )


def apply_bloom(hdr_img: np.ndarray, threshold: float = 0.75, strength: float = 0.60) -> np.ndarray:
    """
    Efek HDR bloom sederhana (bright-pass -> downsample 2x -> 2 pass separable Gaussian ->
    upsample 2x -> light 3-tap smooth -> additive blend) sebelum ACES tone mapping.
    """
    h, w, _ = hdr_img.shape
    bright = np.maximum(hdr_img - threshold, 0.0)

    # Edge-pad agar ukuran selalu genap sebelum downsample 2x2
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        bright = np.pad(bright, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    low = 0.25 * (bright[0::2, 0::2] + bright[0::2, 1::2] + bright[1::2, 0::2] + bright[1::2, 1::2])

    for _ in range(2):
        low = _blur_1d_5tap(low, axis=1)
        low = _blur_1d_5tap(low, axis=0)

    glow = np.repeat(np.repeat(low, 2, axis=0), 2, axis=1)[:h, :w]

    # 3-tap smoothing ringan untuk menghilangkan blok 2x2
    pg = np.pad(glow, ((0, 0), (1, 1), (0, 0)), mode="edge")
    glow = 0.25 * pg[:, :-2] + 0.5 * pg[:, 1:-1] + 0.25 * pg[:, 2:]
    pg = np.pad(glow, ((1, 1), (0, 0), (0, 0)), mode="edge")
    glow = 0.25 * pg[:-2] + 0.5 * pg[1:-1] + 0.25 * pg[2:]

    return hdr_img + strength * glow


def _colormap_inferno(t: np.ndarray) -> np.ndarray:
    """Memetakan nilai skalar [0, 1] ke warna RGB (uint8) mirip palet Inferno."""
    x = np.clip(t, 0.0, 1.0)
    xp = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    r = np.interp(x, xp, [5.0, 87.0, 187.0, 249.0, 252.0])
    g = np.interp(x, xp, [5.0, 15.0, 55.0, 142.0, 255.0])
    b = np.interp(x, xp, [12.0, 109.0, 84.0, 9.0, 164.0])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def tone_map_aces(hdr_rgb: np.ndarray) -> np.ndarray:
    """
    ACES Filmic Tone Mapping + koreksi gamma Linear -> sRGB (uint8).
    Menjaga bagian accretion disk yang terang oleh Doppler beaming agar tidak clipping kasar.
    """
    x = np.maximum(hdr_rgb, 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    srgb = np.power(mapped, 1.0 / 2.2)
    return np.clip(srgb * 255.0, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# 4. Pipeline Hybrid Renderer Utama (Gröller Velocity Verlet + Bruneton LUT)
# ---------------------------------------------------------------------------

def render_scene_3d(
    skybox_mipmaps: list[np.ndarray],
    lut: DeflectionLUT,
    width: int,
    height: int,
    cam_pos: np.ndarray,
    cam_target: np.ndarray | None = None,
    fov_deg: float = 55.0,
    rs: float = 1.0,
    planet: Planet3D | None = None,
    show_disk: bool = True,
    use_lut_aa: bool = True,
    max_steps: int = 120,
    disk_spin_time: float = 0.0,
    bloom: bool = True,
    relativistic: bool = True,
    use_hybrid_lut: bool = True,
    view_mode: str = "shaded",
    sky_tile_scale: float | None = None,
) -> Image.Image:
    """
    Merender scene 3D gravitational lensing secara hybrid:
      1. Menembakkan sinar 3D dari kamera dengan koreksi metrik Schwarzschild.
      2. Mengintegrasikan sinar melengkung secara aktif via Velocity Verlet SoA adaptif,
         menguji interseksi segmen terhadap event horizon, 3D sphere planet, dan accretion disk.
      3. Begitu sinar keluar dari bounding sphere interaksi lokal, sisa pembelokan ke tak hingga
         diselesaikan dalam O(1) memakai DeflectionLUT (Bruneton 2020), lalu skybox disampling
         dengan mipmap berbasis screen-space beam stretching.
      4. Hasil komposit HDR dipetakan dengan ACES tone mapping menjadi gambar PIL RGB.
    """
    if cam_target is None:
        cam_target = np.zeros(3, dtype=np.float32)

    cam_pos = np.asarray(cam_pos, dtype=np.float32)
    cam_target = np.asarray(cam_target, dtype=np.float32)

    pos, vel, h2, local_dirs = generate_camera_rays(width, height, cam_pos, cam_target, fov_deg, rs)
    n_rays = pos.shape[0]

    # Parameter piringan akresi: mulai dari ISCO (r_in = 3 * rs) hingga 7.5 * rs
    r_in = 3.0 * rs
    r_out = 7.5 * rs

    # Radius inti interaksi lokal (black hole + disk)
    r_core_esc = (r_out if show_disk else 2.5 * rs) + 0.5 * rs
    if not use_hybrid_lut:
        r_core_esc = max(r_core_esc, 100.0 * rs)
    planet_max_r = 0.0
    if planet is not None:
        p_cx, p_cy, p_cz = float(planet.center[0]), float(planet.center[1]), float(planet.center[2])
        p_rad = float(planet.radius)
        p_rad2 = p_rad * p_rad
        planet_max_r = float(np.linalg.norm(planet.center)) + p_rad + 0.5 * rs
        planet_dt_r2 = (p_rad + 6.5 * rs) ** 2

    # Buffer warna HDR terakumulasi & transmitansi (untuk lapisan piringan semi-transparan)
    accum_rgb = np.zeros((n_rays, 3), dtype=np.float32)
    transmittance = np.ones(n_rays, dtype=np.float32)

    # Status sinar: 0 = aktif, 1 = tertangkap horizon / hit planet, 2 = lolos ke skybox
    state = np.zeros(n_rays, dtype=np.uint8)
    # Diagnostic ray fate: 0=horizon, 1=early_bypass, 2=curved_escape, 3=disk, 4=planet
    fate = np.zeros(n_rays, dtype=np.uint8)
    final_dir = np.zeros((n_rays, 3), dtype=np.float32)

    # Uji dini (Step 0 — Bruneton O(1) fast-path):
    # Sinar di luar r_core_esc yang menjauh atau punya impact parameter besar langsung ke LUT,
    # kecuali bila sinar berpotensi melintas dekat bola planet 3D.
    r_init = np.linalg.norm(pos, axis=1)
    if use_hybrid_lut:
        rdotv_init = np.sum(pos * vel, axis=1)
        h2_bypass_thresh = (r_core_esc * r_core_esc) / max(1.0 - rs / r_core_esc, 0.1)
        early_esc = (r_init > r_core_esc) & ((rdotv_init > 0.0) | (h2 > h2_bypass_thresh))
        if planet is not None and np.any(early_esc):
            oc = cam_pos - planet.center
            proj = np.maximum(-np.sum(oc[None, :] * local_dirs, axis=1), 0.0)
            closest = oc[None, :] + proj[:, None] * local_dirs
            perp2 = np.sum(closest * closest, axis=1)
            early_esc &= perp2 > (p_rad + 2.5 * rs) ** 2

        if np.any(early_esc):
            state[early_esc] = 2
            fate[early_esc] = 1
    else:
        early_esc = np.zeros(n_rays, dtype=bool)

    # Ekstrak array 1D kontigu (Structure-of-Arrays) untuk sinar aktif
    active_idx = np.nonzero(~early_esc)[0].astype(np.int32)
    px = np.ascontiguousarray(pos[active_idx, 0])
    py = np.ascontiguousarray(pos[active_idx, 1])
    pz = np.ascontiguousarray(pos[active_idx, 2])
    vx = np.ascontiguousarray(vel[active_idx, 0])
    vy = np.ascontiguousarray(vel[active_idx, 1])
    vz = np.ascontiguousarray(vel[active_idx, 2])
    c_h2 = np.ascontiguousarray((-1.5 * rs * h2[active_idx]).astype(np.float32))

    r_cur = np.ascontiguousarray(r_init[active_idx])
    r2_cur = r_cur * r_cur
    inv_r5 = c_h2 / np.maximum(r2_cur * r2_cur * r_cur, 1e-12)
    ax = inv_r5 * px
    ay = inv_r5 * py
    az = inv_r5 * pz

    # Loop integrasi sinar melengkung (SoA Velocity Verlet)
    for _ in range(max_steps):
        n_act = len(active_idx)
        if n_act == 0:
            break

        # Adaptive step size: rapat dekat photon sphere, longgar di jarak jauh
        dt = np.where(
            r_cur < 3.5 * rs,
            np.clip(0.08 * np.maximum(r_cur - rs, 0.05 * rs), 0.025 * rs, 0.35 * rs),
            np.clip(0.22 * (r_cur - rs), 0.15 * rs, 2.2 * rs),
        )
        if planet is not None:
            dpx = px - p_cx
            dpy = py - p_cy
            dpz = pz - p_cz
            dp2 = dpx * dpx + dpy * dpy + dpz * dpz
            near_p = dp2 < planet_dt_r2
            if np.any(near_p):
                dist_p = np.sqrt(dp2[near_p]) - p_rad
                dt[near_p] = np.minimum(
                    dt[near_p], np.clip(0.38 * np.maximum(dist_p, 0.08 * p_rad), 0.05 * rs, 2.2 * rs)
                )

        half_dt = 0.5 * dt

        # Simpan kecepatan sebelum kick untuk arah shading
        vx_prev = vx.copy()
        vy_prev = vy.copy()
        vz_prev = vz.copy()

        # Velocity Verlet (Kick-Drift-Kick)
        vx += ax * half_dt
        vy += ay * half_dt
        vz += az * half_dt

        nx = px + vx * dt
        ny = py + vy * dt
        nz = pz + vz * dt

        r2_next = nx * nx + ny * ny + nz * nz
        r_next = np.sqrt(r2_next)
        inv_r5 = c_h2 / np.maximum(r2_next * r2_next * r_next, 1e-12)
        ax = inv_r5 * nx
        ay = inv_r5 * ny
        az = inv_r5 * nz

        vx += ax * half_dt
        vy += ay * half_dt
        vz += az * half_dt

        # 1) Uji interseksi bola planet hanya untuk sinar yang berada dekat bounding sphere segmen
        hit_planet_local = np.zeros(n_act, dtype=bool)
        t_planet = np.full(n_act, np.inf, dtype=np.float32)
        p_hit_pos = np.empty((0, 3), dtype=np.float32)
        if planet is not None:
            step_bound = dt * np.sqrt(vx * vx + vy * vy + vz * vz) + 0.1
            cand_mask = dp2 <= (p_rad + step_bound) ** 2
            if np.any(cand_mask):
                cand_idx = np.nonzero(cand_mask)[0]
                p0_c = np.stack([px[cand_idx], py[cand_idx], pz[cand_idx]], axis=-1)
                p1_c = np.stack([nx[cand_idx], ny[cand_idx], nz[cand_idx]], axis=-1)
                ch, ct, cpos = intersect_segment_sphere(p0_c, p1_c, planet.center, p_rad)
                if np.any(ch):
                    hit_planet_local[cand_idx[ch]] = True
                    t_planet[cand_idx[ch]] = ct[ch]
                    p_hit_pos = cpos

        # 2) Uji interseksi piringan akresi hanya untuk sinar yang memotong bidang y = 0
        if show_disk:
            crossed = (py * ny) <= 0.0
            if np.any(crossed):
                denom = ny[crossed] - py[crossed]
                valid_c = np.abs(denom) > 1e-9
                if np.any(valid_c):
                    c_idx = np.nonzero(crossed)[0][valid_c]
                    t_d = -py[c_idx] / denom[valid_c]
                    in_seg = (t_d >= 0.0) & (t_d <= 1.0) & (t_d < t_planet[c_idx])
                    if np.any(in_seg):
                        c_idx = c_idx[in_seg]
                        t_d = t_d[in_seg]
                        hx = px[c_idx] + t_d * (nx[c_idx] - px[c_idx])
                        hz = pz[c_idx] + t_d * (nz[c_idx] - pz[c_idx])
                        hr2 = hx * hx + hz * hz
                        in_ring = (hr2 >= r_in * r_in) & (hr2 <= r_out * r_out)
                        if np.any(in_ring):
                            d_idx = c_idx[in_ring]
                            g_idx = active_idx[d_idx]
                            d_pos = np.stack(
                                [hx[in_ring], np.zeros(int(np.sum(in_ring)), dtype=np.float32), hz[in_ring]],
                                axis=-1,
                            )
                            d_dir = np.stack([vx_prev[d_idx], vy_prev[d_idx], vz_prev[d_idx]], axis=-1)
                            emission, opacity = shade_accretion_disk(
                                d_pos,
                                d_dir,
                                rs,
                                r_in,
                                r_out,
                                spin_time=disk_spin_time,
                                relativistic=relativistic,
                            )
                            accum_rgb[g_idx] += transmittance[g_idx, None] * emission
                            transmittance[g_idx] *= (1.0 - opacity)
                            fate[g_idx] = 3

        # 3) Terapkan shading planet 3D (opaque -> hentikan sinar)
        if np.any(hit_planet_local):
            g_idx = active_idx[hit_planet_local]
            p_dir = np.stack(
                [vx_prev[hit_planet_local], vy_prev[hit_planet_local], vz_prev[hit_planet_local]],
                axis=-1,
            )
            planet_rgb = shade_planet(p_hit_pos, p_dir, planet, rs, relativistic=relativistic)
            accum_rgb[g_idx] += transmittance[g_idx, None] * planet_rgb
            transmittance[g_idx] = 0.0
            state[g_idx] = 1
            fate[g_idx] = 4

        # 4) Uji tangkapan event horizon, opasitas penuh, atau lolos keluar bounding sphere
        rdotv_next = nx * vx + ny * vy + nz * vz
        captured_local = (~hit_planet_local) & (r_next <= 1.03 * rs)
        opaque_local = (~hit_planet_local) & (~captured_local) & (transmittance[active_idx] < 0.015)

        escaped_local = (
            (~hit_planet_local)
            & (~captured_local)
            & (~opaque_local)
            & (r_next > r_core_esc)
            & (rdotv_next > 0.0)
        )
        if planet is not None and np.any(escaped_local):
            dp2_next = (nx - p_cx) ** 2 + (ny - p_cy) ** 2 + (nz - p_cz) ** 2
            away_from_planet = (
                (r_next > planet_max_r)
                | (
                    (dp2_next > p_rad2)
                    & (((nx - p_cx) * vx + (ny - p_cy) * vy + (nz - p_cz) * vz) > 0.0)
                )
            )
            escaped_local &= away_from_planet

        if np.any(captured_local | opaque_local):
            state[active_idx[captured_local | opaque_local]] = 1
        if np.any(escaped_local):
            esc_g = active_idx[escaped_local]
            pos[esc_g, 0] = nx[escaped_local]
            pos[esc_g, 1] = ny[escaped_local]
            pos[esc_g, 2] = nz[escaped_local]
            vel[esc_g, 0] = vx[escaped_local]
            vel[esc_g, 1] = vy[escaped_local]
            vel[esc_g, 2] = vz[escaped_local]
            state[esc_g] = 2
            fate[esc_g] = np.where(fate[esc_g] == 0, 2, fate[esc_g])

        still_active = ~(hit_planet_local | captured_local | opaque_local | escaped_local)
        if np.all(still_active):
            px, py, pz = nx, ny, nz
            r_cur = r_next
        else:
            active_idx = active_idx[still_active]
            px, py, pz = nx[still_active], ny[still_active], nz[still_active]
            vx, vy, vz = vx[still_active], vy[still_active], vz[still_active]
            ax, ay, az = ax[still_active], ay[still_active], az[still_active]
            c_h2 = c_h2[still_active]
            r_cur = r_next[still_active]

    # Sinar yang masih tersisa setelah max_steps (orbit sangat dekat photon sphere)
    if len(active_idx) > 0:
        pos[active_idx, 0] = px
        pos[active_idx, 1] = py
        pos[active_idx, 2] = pz
        vel[active_idx, 0] = vx
        vel[active_idx, 1] = vy
        vel[active_idx, 2] = vz
        rem_esc = r_cur > 1.5 * rs
        state[active_idx] = np.where(rem_esc, 2, 1)
        fate[active_idx] = np.where(rem_esc & (fate[active_idx] == 0), 2, fate[active_idx])

    # 5) Penyelesaian far-field O(1) dengan Bruneton DeflectionLUT untuk semua sinar yang lolos
    esc_mask = state == 2
    beam_stretch = np.zeros(0, dtype=np.float32)
    d_inf = np.zeros((0, 3), dtype=np.float32)
    if np.any(esc_mask):
        p_esc = pos[esc_mask]
        v_esc = vel[esc_mask]

        r_esc = np.linalg.norm(p_esc, axis=1)
        r_hat = p_esc / np.maximum(r_esc[:, None], 1e-6)

        # Konversi kecepatan ODE kembali ke arah ortonormal pengamat statis agar eksak dengan LUT
        u_esc = rs / np.maximum(r_esc, 1.05 * rs)
        metric_scale = np.sqrt(np.clip(1.0 - u_esc, 1e-4, 1.0))[:, None]
        v_rad = np.sum(v_esc * r_hat, axis=1, keepdims=True) * r_hat
        v_tan = (v_esc - v_rad) * metric_scale
        v_local = v_rad + v_tan
        v_hat = v_local / np.maximum(np.linalg.norm(v_local, axis=1, keepdims=True), 1e-6)

        if use_hybrid_lut:
            cos_d = np.clip(np.sum(v_hat * r_hat, axis=1), -1.0, 1.0)
            delta_esc = np.arccos(cos_d)

            # Vektor tangen di bidang orbital sinar
            tang = v_hat - cos_d[:, None] * r_hat
            tang_norm = np.linalg.norm(tang, axis=1, keepdims=True)
            t_hat = np.where(tang_norm > 1e-6, tang / np.maximum(tang_norm, 1e-6), np.zeros_like(tang))

            # Lookup sisa sudut belok ke tak hingga dari LUT Bruneton
            rem_defl = lookup_deflection_lut(lut, u_esc, delta_esc)
            new_delta = delta_esc + rem_defl

            d_inf = np.cos(new_delta)[:, None] * r_hat + np.sin(new_delta)[:, None] * t_hat
            d_inf /= np.maximum(np.linalg.norm(d_inf, axis=1, keepdims=True), 1e-6)
        else:
            d_inf = v_hat
        final_dir[esc_mask] = d_inf

        # Divergensi arah layar (screen-space footprint) dengan masking tepi shadow/planet
        esc_grid = esc_mask.reshape(height, width)
        dir_grid = final_dir.reshape(height, width, 3)

        valid_x = esc_grid[:, :-1] & esc_grid[:, 1:]
        valid_y = esc_grid[:-1, :] & esc_grid[1:, :]

        dx_norm = np.zeros((height, width), dtype=np.float32)
        dy_norm = np.zeros((height, width), dtype=np.float32)
        dx_norm[:, :-1] = np.where(valid_x, np.linalg.norm(dir_grid[:, 1:] - dir_grid[:, :-1], axis=2), 0.0)
        dy_norm[:-1, :] = np.where(valid_y, np.linalg.norm(dir_grid[1:, :] - dir_grid[:-1, :], axis=2), 0.0)

        base_pixel_angle = np.radians(fov_deg) / max(height, 1)
        beam_stretch = np.maximum(dx_norm, dy_norm).ravel()[esc_mask] / max(base_pixel_angle, 1e-5)

        if view_mode == "shaded":
            sky_rgb = sample_skybox_mipmapped(
                skybox_mipmaps,
                d_inf,
                beam_stretch,
                use_mipmaps=use_lut_aa,
                tile_scale=sky_tile_scale,
            )
            accum_rgb[esc_mask] += transmittance[esc_mask, None] * sky_rgb

    if view_mode == "deflection":
        diag = np.full((n_rays, 3), [10, 10, 15], dtype=np.uint8)
        if np.any(esc_mask):
            defl = np.arccos(np.clip(np.sum(local_dirs[esc_mask] * d_inf, axis=1), -1.0, 1.0))
            diag[esc_mask] = _colormap_inferno(defl / np.pi)
        diag[fate == 4] = [40, 170, 190]
        return Image.fromarray(diag.reshape(height, width, 3), mode="RGB")

    if view_mode == "lod":
        diag = np.full((n_rays, 3), [15, 18, 26], dtype=np.uint8)
        if np.any(esc_mask):
            max_lod = max(len(skybox_mipmaps) - 1, 1)
            lod_norm = np.clip(np.log2(np.maximum(1.0, beam_stretch)) / max_lod, 0.0, 1.0)
            diag[esc_mask] = _colormap_inferno(lod_norm)
        return Image.fromarray(diag.reshape(height, width, 3), mode="RGB")

    if view_mode == "fate":
        palette = np.array(
            [
                [12, 12, 18],    # 0: horizon
                [25, 55, 115],   # 1: early_bypass
                [70, 185, 225],  # 2: curved_escape
                [245, 165, 50],  # 3: disk
                [60, 200, 120],  # 4: planet
            ],
            dtype=np.uint8,
        )
        return Image.fromarray(palette[fate].reshape(height, width, 3), mode="RGB")

    hdr_img = accum_rgb.reshape(height, width, 3)
    if bloom:
        hdr_img = apply_bloom(hdr_img)
    img_u8 = tone_map_aces(hdr_img)
    return Image.fromarray(img_u8, mode="RGB")
