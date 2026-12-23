"""
3D Schwarzschild Gravitational Lensing Renderer
===============================================
Terinspirasi dari dua paper utama:
1. Eric Bruneton (2020) — "Real-time High-Quality Rendering of Non-Rotating Black Holes":
   - Precomputed 2D Deflection & Beam-Jacobian Lookup Table (LUT) yang invarian skala (u = rs / r, delta).
   - Mipmap skybox prefiltering untuk anti-aliasing di sekitar photon sphere.
   - Accretion disk fisik dengan gravitational redshift, relativistic Doppler beaming,
     konversi blackbody-ke-RGB, dan ACES filmic tone mapping.
2. Eduard Gröller (1995) — "Nonlinear Ray Tracing: Visualizing Strange Worlds":
   - Integrasi numerik sinar melengkung 3D (Runge-Kutta orde 4 / RK4) dengan adaptive step size.
   - Uji interseksi segmen piecewise-linear terhadap objek 3D (sphere planet & equatorial disk)
     sehingga menghasilkan primary dan secondary lensed images secara alami.
"""

from dataclasses import dataclass
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Struktur Data Scene & LUT
# ---------------------------------------------------------------------------

@dataclass
class DeflectionLUT:
    """Menyimpan tabel prekomputasi pembelokan cahaya dan Jacobian beam (ala Bruneton)."""
    u_min: float
    u_max: float
    u_steps: int
    angle_steps: int
    deflection: np.ndarray  # Bentuk (u_steps, angle_steps): sudut belok sisa ke tak hingga (rad)
    jacobian: np.ndarray    # Bentuk (u_steps, angle_steps): |d(deflection)/d(delta)| untuk anti-aliasing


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

def build_skybox_mipmaps(image: Image.Image, max_levels: int = 6) -> list[np.ndarray]:
    """
    Membangun piramida mipmap (linear RGB float32) dari gambar latar belakang equirectangular.
    Setiap level menurunkan resolusi 2x agar sampling di dekat photon sphere tidak aliasing.
    """
    rgb_img = image.convert("RGB")
    mipmaps: list[np.ndarray] = []

    current = rgb_img
    for _ in range(max_levels):
        # Konversi sRGB -> Linear RGB agar blending dan tone-mapping lebih akurat secara fisik
        arr = (np.asarray(current, dtype=np.float32) / 255.0) ** 2.2
        mipmaps.append(arr)

        w, h = current.size
        if w <= 16 or h <= 16:
            break
        current = current.resize((max(1, w // 2), max(1, h // 2)), Image.Resampling.BILINEAR)

    return mipmaps


def build_deflection_lut(u_steps: int = 64, angle_steps: int = 192) -> DeflectionLUT:
    """
    Membuat Lookup Table (LUT) 2D terprekomputasi untuk pembelokan sinar di metrik Schwarzschild.
    Tabel bersifat scale-invariant karena diparameterisasi oleh:
      - u = rs / r  (invers jarak ternormalisasi terhadap Schwarzschild radius)
      - delta       (sudut awal sinar terhadap vektor radial keluar r_hat, dalam [0, pi])

    Karena hanya dihitung sekali saat startup (vektorisasi penuh di NumPy), tabel ini
    memungkinkan penyempurnaan lintasan far-field O(1) dan estimasi beam stretching.
    """
    u_min = 0.002
    u_max = 0.50  # Hingga r = 2 * rs (cukup dekat dengan photon sphere 1.5 * rs)

    u_vals = np.linspace(u_min, u_max, u_steps, dtype=np.float32)
    delta_vals = np.linspace(0.0, np.pi, angle_steps, dtype=np.float32)

    uu, dd = np.meshgrid(u_vals, delta_vals, indexing="ij")
    u_flat = uu.ravel()
    d_flat = dd.ravel()

    # Integrasi 2D pada bidang orbital (z = 0) dengan rs = 1.0
    r0 = 1.0 / u_flat
    pos = np.stack([r0, np.zeros_like(r0)], axis=-1)  # Mulai di (r0, 0)

    # Kecepatan awal eksak pengamat statis Schwarzschild (v_r = cos(delta), v_t = sin(delta)/sqrt(1-u))
    inv_metric = 1.0 / np.sqrt(np.maximum(1.0 - u_flat, 1e-5))
    vel = np.stack([np.cos(d_flat), np.sin(d_flat) * inv_metric], axis=-1)

    # Momentum sudut spesifik h = |r x v| = r0 * v_t
    h2 = (pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]) ** 2

    active = np.ones(len(u_flat), dtype=bool)
    # Sinar tepat menuju pusat (delta ~ pi) atau tepat menjauh (delta ~ 0) tidak membelok
    active &= (d_flat > 1e-4) & (d_flat < np.pi - 1e-4)
    total_deflection = np.zeros(len(u_flat), dtype=np.float32)

    r_far = 250.0
    max_steps = 260

    def accel_2d(p: np.ndarray, h2_arr: np.ndarray) -> np.ndarray:
        r2 = p[:, 0] ** 2 + p[:, 1] ** 2
        inv_r5 = 1.0 / np.maximum(r2 * r2 * np.sqrt(r2), 1e-12)
        return -1.5 * (h2_arr * inv_r5)[:, None] * p

    for _ in range(max_steps):
        if not np.any(active):
            break

        p_act = pos[active]
        v_act = vel[active]
        h2_act = h2[active]

        r_act = np.sqrt(p_act[:, 0] ** 2 + p_act[:, 1] ** 2)
        # Langkah adaptif: rapat dekat photon sphere, longgar saat jauh
        dt = np.clip(0.08 * np.maximum(r_act - 1.0, 0.08), 0.02, 8.0)

        k1_p = v_act
        k1_v = accel_2d(p_act, h2_act)

        p2 = p_act + 0.5 * dt[:, None] * k1_p
        v2 = v_act + 0.5 * dt[:, None] * k1_v
        k2_p = v2
        k2_v = accel_2d(p2, h2_act)

        p3 = p_act + 0.5 * dt[:, None] * k2_p
        v3 = v_act + 0.5 * dt[:, None] * k2_v
        k3_p = v3
        k3_v = accel_2d(p3, h2_act)

        p4 = p_act + dt[:, None] * k3_p
        v4 = v_act + dt[:, None] * k3_v
        k4_p = v4
        k4_v = accel_2d(p4, h2_act)

        p_new = p_act + (dt[:, None] / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        v_new = v_act + (dt[:, None] / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

        # Akumulasi sudut belok inkremental (bebas branch-cut wrapping 2*pi di dekat photon sphere)
        cross_v = v_act[:, 0] * v_new[:, 1] - v_act[:, 1] * v_new[:, 0]
        dot_v = v_act[:, 0] * v_new[:, 0] + v_act[:, 1] * v_new[:, 1]
        d_turn = np.arctan2(cross_v, dot_v)
        total_deflection[active] += np.maximum(d_turn, 0.0)

        pos[active] = p_new
        vel[active] = v_new

        r_new = np.sqrt(p_new[:, 0] ** 2 + p_new[:, 1] ** 2)
        # Berhenti jika tertangkap event horizon (r <= 1.02) atau sudah sangat jauh (r >= r_far)
        done = (r_new <= 1.02) | (r_new >= r_far)
        act_idx = np.nonzero(active)[0]
        active[act_idx[done]] = False

    # Bersihkan sinar yang tertangkap horizon
    r_final = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2)
    captured = r_final <= 1.15
    deflection = np.where(captured, 0.0, total_deflection)
    deflection = np.where(d_flat <= 1e-4, 0.0, deflection)

    deflection_2d = deflection.reshape(u_steps, angle_steps).astype(np.float32)

    # Jacobian |d(deflection)/d(delta)| mengukur pelebaran berkas sinar (beam stretching)
    d_delta = np.pi / (angle_steps - 1)
    grad = np.abs(np.gradient(deflection_2d, d_delta, axis=1))
    # Clamp Jacobian di perbatasan bayangan agar tetap stabil secara numerik
    captured_2d = captured.reshape(u_steps, angle_steps)
    jacobian_2d = np.where(captured_2d, 0.0, np.clip(grad, 0.0, 64.0)).astype(np.float32)

    return DeflectionLUT(
        u_min=u_min,
        u_max=u_max,
        u_steps=u_steps,
        angle_steps=angle_steps,
        deflection=deflection_2d,
        jacobian=jacobian_2d,
    )


def lookup_deflection_lut(
    lut: DeflectionLUT, u: np.ndarray, delta: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Melakukan interpolasi bilinear pada DeflectionLUT dalam waktu O(1) per sinar.
    Mengembalikan (deflection_angle, beam_jacobian).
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

    def bilerp(table: np.ndarray) -> np.ndarray:
        v00 = table[i0, j0]
        v01 = table[i0, j1]
        v10 = table[i1, j0]
        v11 = table[i1, j1]
        return (
            v00 * (1.0 - wu) * (1.0 - wd)
            + v01 * (1.0 - wu) * wd
            + v10 * wu * (1.0 - wd)
            + v11 * wu * wd
        )

    return bilerp(lut.deflection), bilerp(lut.jacobian)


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
    tile_scale: float = 2.0,
) -> np.ndarray:
    """
    Mengambil warna skybox 3D menggunakan pemetaan equirectangular + pemilihan mipmap (trilinear).
    Level mipmap ditentukan dari faktor pelebaran beam (beam_stretch) agar area dekat
    photon sphere halus dan bebas shimmering/aliasing.
    """
    dx = directions[:, 0]
    dy = np.clip(directions[:, 1], -1.0, 1.0)
    dz = directions[:, 2]

    # Tiling halus (2x) agar resolusi tekstur latar tetap tajam pada FOV sempit
    u = (np.arctan2(dz, dx) / (2.0 * np.pi) + 0.5) * tile_scale
    v = (np.arccos(dy) / np.pi) * tile_scale
    # Pantulkan koordinat v secara mulus (mirrored repeat) agar tidak ada jahitan di kutub
    v_mod = np.mod(v, 2.0)
    v = np.where(v_mod > 1.0, 2.0 - v_mod, v_mod)

    if not use_mipmaps or len(mipmaps) <= 1:
        return _sample_equirect_level(mipmaps[0], u, v)

    max_lod = float(len(mipmaps) - 1)
    lod = np.clip(np.log2(np.maximum(1.0, beam_stretch)), 0.0, max_lod)

    lvl0 = np.floor(lod).astype(np.int32)
    lvl1 = np.minimum(lvl0 + 1, len(mipmaps) - 1)
    frac = (lod - lvl0)[:, None]

    out = np.zeros((len(u), 3), dtype=np.float32)

    # Evaluasi hanya pada level mipmap yang benar-benar terpakai untuk efisiensi
    for lvl in range(len(mipmaps)):
        m0 = lvl0 == lvl
        if np.any(m0):
            c0 = _sample_equirect_level(mipmaps[lvl], u[m0], v[m0])
            out[m0] += c0 * (1.0 - frac[m0])

        m1 = lvl1 == lvl
        if np.any(m1):
            c1 = _sample_equirect_level(mipmaps[lvl], u[m1], v[m1])
            out[m1] += c1 * frac[m1]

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


def geodesic_acceleration(pos: np.ndarray, h2: np.ndarray, rs: float) -> np.ndarray:
    """
    Menghitung percepatan efektif geodesik foton Schwarzschild dalam koordinat Kartesian 3D:
        a(r) = -(3/2) * rs * h^2 * r / |r|^5
    Persamaan ini ekuivalen secara eksak dengan persamaan Binet d^2u/dphi^2 + u = (3/2) rs u^2.
    """
    r2 = np.sum(pos * pos, axis=1)
    inv_r5 = 1.0 / np.maximum(r2 * r2 * np.sqrt(r2), 1e-12)
    factor = (-1.5 * rs * h2 * inv_r5)[:, None]
    return factor * pos


def rk4_step(
    pos: np.ndarray, vel: np.ndarray, h2: np.ndarray, rs: float, dt: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Satu langkah integrasi Runge-Kutta orde 4 (RK4) untuk sinar melengkung 3D.
    Mengembalikan posisi dan kecepatan baru (pos_next, vel_next).
    """
    dt_col = dt[:, None]

    k1_p = vel
    k1_v = geodesic_acceleration(pos, h2, rs)

    p2 = pos + 0.5 * dt_col * k1_p
    v2 = vel + 0.5 * dt_col * k1_v
    k2_p = v2
    k2_v = geodesic_acceleration(p2, h2, rs)

    p3 = pos + 0.5 * dt_col * k2_p
    v3 = vel + 0.5 * dt_col * k2_v
    k3_p = v3
    k3_v = geodesic_acceleration(p3, h2, rs)

    p4 = pos + dt_col * k3_p
    v4 = vel + dt_col * k3_v
    k4_p = v4
    k4_v = geodesic_acceleration(p4, h2, rs)

    pos_next = pos + (dt_col / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
    vel_next = vel + (dt_col / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return pos_next, vel_next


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
    v_loc = np.sqrt(np.clip(rs / (2.0 * np.maximum(r - rs, 0.1 * rs)), 0.0, 0.85))
    grav_factor = np.sqrt(np.clip(1.0 - 1.5 * rs / np.maximum(r, 1.51 * rs), 0.05, 1.0))
    g = grav_factor / np.maximum(1.0 + v_loc * cos_alpha, 0.2)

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
    r_hit = np.linalg.norm(hit_pos, axis=1, keepdims=True)
    grav_shift = np.sqrt(np.clip(1.0 - rs / np.maximum(r_hit, 1.05 * rs), 0.25, 1.0))
    return (lit * grav_shift).astype(np.float32)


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
# 4. Pipeline Hybrid Renderer Utama (Gröller RK4 + Bruneton LUT)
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
) -> Image.Image:
    """
    Merender scene 3D gravitational lensing secara hybrid:
      1. Menembakkan sinar 3D dari kamera dengan koreksi metrik Schwarzschild.
      2. Mengintegrasikan sinar melengkung secara aktif via RK4 adaptif (Gröller 1995),
         menguji interseksi segmen terhadap event horizon, 3D sphere planet, dan accretion disk.
      3. Begitu sinar keluar dari bounding sphere interaksi lokal (r > R_escape & bergerak menjauh),
         sisa pembelokan ke tak hingga diselesaikan dalam O(1) memakai DeflectionLUT (Bruneton 2020),
         lalu skybox disampling dengan mipmap berbasis beam stretching.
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

    # Radius bounding interaksi lokal (di luar radius ini + bergerak menjauh => langsung LUT!)
    r_escape = max(r_out if show_disk else 2.5 * rs, 2.5 * rs)
    if planet is not None:
        r_escape = max(r_escape, float(np.linalg.norm(planet.center)) + planet.radius + 0.5 * rs)
    r_escape += 0.5 * rs

    # Hitung Jacobian awal dari LUT Bruneton untuk estimasi beam stretching (anti-aliasing)
    r0_cam = float(np.linalg.norm(cam_pos))
    r0_hat = cam_pos / max(r0_cam, 1e-6)
    init_delta = np.arccos(np.clip(np.sum(local_dirs * r0_hat[None, :], axis=1), -1.0, 1.0))
    _, init_jacobian = lookup_deflection_lut(lut, np.full(n_rays, rs / r0_cam, dtype=np.float32), init_delta)

    # Buffer warna HDR terakumulasi & transmitansi (untuk lapisan piringan semi-transparan)
    accum_rgb = np.zeros((n_rays, 3), dtype=np.float32)
    transmittance = np.ones(n_rays, dtype=np.float32)

    # Status sinar: 0 = aktif, 1 = tertangkap horizon / hit planet, 2 = lolos ke skybox
    state = np.zeros(n_rays, dtype=np.uint8)
    final_dir = np.zeros((n_rays, 3), dtype=np.float32)

    # Uji dini (Step 0 — Bruneton O(1) fast-path):
    # Sinar di luar R_escape yang (a) bergerak menjauh, atau (b) memiliki impact parameter
    # h^2 > R_escape^2 / (1 - rs / R_escape) secara matematis TIDAK BISA masuk ke R_escape,
    # sehingga langsung dilewatkan ke Bruneton DeflectionLUT tanpa perlu 1 langkah RK4 pun!
    r_init = np.linalg.norm(pos, axis=1)
    rdotv_init = np.sum(pos * vel, axis=1)
    h2_bypass_thresh = (r_escape * r_escape) / max(1.0 - rs / r_escape, 0.1)
    early_esc = (r_init > r_escape) & ((rdotv_init > 0.0) | (h2 > h2_bypass_thresh))
    if np.any(early_esc):
        state[early_esc] = 2

    # Kompakkan hanya sinar aktif agar operasi RK4 & memori jauh lebih cepat
    active_idx = np.nonzero(~early_esc)[0].astype(np.int32)
    p_cur = pos[active_idx].copy()
    v_cur = vel[active_idx].copy()
    h2_cur = h2[active_idx].copy()

    # Loop integrasi sinar melengkung (Gröller 1995) pada sinar aktif terkompaksi
    for _ in range(max_steps):
        if len(active_idx) == 0:
            break

        r_cur = np.linalg.norm(p_cur, axis=1)

        # Adaptive step size: sangat rapat dekat photon sphere, lebih longgar di jarak jauh
        dt = np.where(
            r_cur < 3.5 * rs,
            np.clip(0.11 * np.maximum(r_cur - rs, 0.06 * rs), 0.035 * rs, 0.45 * rs),
            np.clip(0.20 * (r_cur - rs), 0.15 * rs, 2.2 * rs),
        )
        if planet is not None:
            dist_planet = np.linalg.norm(p_cur - planet.center[None, :], axis=1) - planet.radius
            dt = np.minimum(dt, np.clip(0.38 * np.maximum(dist_planet, 0.08 * planet.radius), 0.05 * rs, 2.2 * rs))

        p_next, v_next = rk4_step(p_cur, v_cur, h2_cur, rs, dt)

        # 1) Uji interseksi objek 3D sphere planet dan piringan akresi pada segmen [p_cur, p_next]
        hit_planet_local = np.zeros(len(active_idx), dtype=bool)
        t_planet = np.full(len(active_idx), np.inf, dtype=np.float32)
        p_hit_pos = np.empty((0, 3), dtype=np.float32)
        if planet is not None:
            hit_planet_local, t_planet, p_hit_pos = intersect_segment_sphere(
                p_cur, p_next, planet.center, planet.radius
            )

        # Piringan akresi hanya dirender jika berada di depan planet pada segmen yang sama
        if show_disk:
            d_hit, t_disk, d_pos = intersect_segment_disk(p_cur, p_next, r_in, r_out)
            if np.any(d_hit):
                d_before_planet = t_disk[d_hit] < t_planet[d_hit]
                if np.any(d_before_planet):
                    d_hit_idx = np.nonzero(d_hit)[0][d_before_planet]
                    g_idx = active_idx[d_hit_idx]
                    emission, opacity = shade_accretion_disk(
                        d_pos[d_before_planet], v_cur[d_hit_idx], rs, r_in, r_out, spin_time=disk_spin_time
                    )
                    accum_rgb[g_idx] += transmittance[g_idx, None] * emission
                    transmittance[g_idx] *= (1.0 - opacity)

        # 2) Terapkan shading planet 3D (opaque -> hentikan sinar)
        if np.any(hit_planet_local):
            g_idx = active_idx[hit_planet_local]
            planet_rgb = shade_planet(p_hit_pos, v_cur[hit_planet_local], planet, rs)
            accum_rgb[g_idx] += transmittance[g_idx, None] * planet_rgb
            transmittance[g_idx] = 0.0
            state[g_idx] = 1

        # 3) Uji tangkapan event horizon, opasitas penuh, atau lolos keluar R_escape
        r_next = np.linalg.norm(p_next, axis=1)
        rdotv_next = np.sum(p_next * v_next, axis=1)

        captured_local = (~hit_planet_local) & (r_next <= 1.03 * rs)
        opaque_local = (~hit_planet_local) & (~captured_local) & (transmittance[active_idx] < 0.015)
        escaped_local = (
            (~hit_planet_local)
            & (~captured_local)
            & (~opaque_local)
            & (r_next > r_escape)
            & (rdotv_next > 0.0)
        )

        if np.any(captured_local | opaque_local):
            state[active_idx[captured_local | opaque_local]] = 1
        if np.any(escaped_local):
            esc_g = active_idx[escaped_local]
            pos[esc_g] = p_next[escaped_local]
            vel[esc_g] = v_next[escaped_local]
            state[esc_g] = 2

        still_active = ~(hit_planet_local | captured_local | opaque_local | escaped_local)
        if np.all(still_active):
            p_cur = p_next
            v_cur = v_next
        else:
            active_idx = active_idx[still_active]
            p_cur = p_next[still_active]
            v_cur = v_next[still_active]
            h2_cur = h2_cur[still_active]

    # Sinar yang masih tersisa setelah max_steps (orbit sangat dekat photon sphere)
    if len(active_idx) > 0:
        r_rem = np.linalg.norm(p_cur, axis=1)
        pos[active_idx] = p_cur
        vel[active_idx] = v_cur
        state[active_idx] = np.where(r_rem > 1.5 * rs, 2, 1)

    # 5) Penyelesaian far-field O(1) dengan Bruneton DeflectionLUT untuk semua sinar yang lolos
    esc_mask = state == 2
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

        cos_d = np.clip(np.sum(v_hat * r_hat, axis=1), -1.0, 1.0)
        delta_esc = np.arccos(cos_d)

        # Vektor tangen di bidang orbital sinar
        tang = v_hat - cos_d[:, None] * r_hat
        tang_norm = np.linalg.norm(tang, axis=1, keepdims=True)
        t_hat = np.where(tang_norm > 1e-6, tang / np.maximum(tang_norm, 1e-6), np.zeros_like(tang))

        # Lookup sisa sudut belok ke tak hingga dari LUT Bruneton
        rem_defl, _ = lookup_deflection_lut(lut, u_esc, delta_esc)
        new_delta = delta_esc + rem_defl

        d_inf = np.cos(new_delta)[:, None] * r_hat + np.sin(new_delta)[:, None] * t_hat
        d_inf /= np.maximum(np.linalg.norm(d_inf, axis=1, keepdims=True), 1e-6)
        final_dir[esc_mask] = d_inf

        # Gabungkan Bruneton Jacobian + divergensi arah layar (screen-space footprint) untuk mipmap
        dir_grid = final_dir.reshape(height, width, 3)
        dx_dir = np.zeros_like(dir_grid)
        dy_dir = np.zeros_like(dir_grid)
        dx_dir[:, :-1] = dir_grid[:, 1:] - dir_grid[:, :-1]
        dy_dir[:-1, :] = dir_grid[1:, :] - dir_grid[:-1, :]

        # Estimasi lebar sudut 1 piksel normal pada FOV kamera
        base_pixel_angle = np.radians(fov_deg) / max(height, 1)
        screen_stretch = (
            np.maximum(np.linalg.norm(dx_dir, axis=2), np.linalg.norm(dy_dir, axis=2)).ravel()
            / max(base_pixel_angle, 1e-5)
        )
        beam_stretch = np.maximum(1.0 + 0.5 * init_jacobian[esc_mask], screen_stretch[esc_mask])

        sky_rgb = sample_skybox_mipmapped(
            skybox_mipmaps, d_inf, beam_stretch, use_mipmaps=use_lut_aa
        )
        accum_rgb[esc_mask] += transmittance[esc_mask, None] * sky_rgb

    img_u8 = tone_map_aces(accum_rgb.reshape(height, width, 3))
    return Image.fromarray(img_u8, mode="RGB")
