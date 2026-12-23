# 3D Black Hole Gravitational Lensing Renderer

Proyek ini adalah peningkatan (*upgrade*) dari simulasi *2D point-mass lensing* menjadi **3D Schwarzschild Gravitational Lensing Renderer** tingkat menengah dengan objek 3D standar (*sphere planet*) dan *relativistic accretion disk*.

## Inspirasi Paper
1. **Eric Bruneton (2020)** — *Real-time High-Quality Rendering of Non-Rotating Black Holes* ([arXiv:2010.08735](https://arxiv.org/abs/2010.08735))
   - **Precomputed 2D Deflection & Beam-Jacobian LUT** (`build_deflection_lut`, `lookup_deflection_lut`): invarian skala terhadap $u = r_s / r$ dan sudut $\delta$, digunakan untuk menyelesaikan pembelokan sinar *far-field* dalam $O(1)$ serta estimasi pelebaran berkas sinar.
   - **Mipmap Skybox Prefiltering** (`build_skybox_mipmaps`, `sample_skybox_mipmapped`): mengurangi *aliasing/shimmering* di sekitar *photon sphere*.
   - **Relativistic Accretion Disk** (`shade_accretion_disk`, `blackbody_to_rgb`, `tone_map_aces`): profil suhu radial, *gravitational redshift*, *Doppler beaming*, konversi *blackbody-to-RGB*, dan ACES *tone mapping*.
2. **Eduard Gröller (1995)** — *Nonlinear Ray Tracing: Visualizing Strange Worlds* (*The Visual Computer*, Vol. 11)
   - **Integrasi Numerik Sinar Melengkung 3D** (`geodesic_acceleration`, `rk4_step`): melacak geodesik foton Schwarzschild 3D dengan *adaptive-step* Runge-Kutta orde 4 (RK4).
   - **Piecewise-Linear Curved Ray Intersection** (`intersect_segment_sphere`, `intersect_segment_disk`): menguji tabrakan segmen sinar melengkung terhadap **3D sphere planet** dan piringan akresi, sehingga secara alami menghasilkan *primary image* sekaligus *secondary lensed image* (cincin/busur distorsi planet di balik black hole).

## Struktur File
- `lensing3d.py` — Mesin fisika & rendering 3D (*LUT*, *mipmaps*, RK4 geodesik, interseksi planet 3D & disk, shading fisik, *tone mapping*).
- `impl.py` — Aplikasi interaktif berbasis Pygame (orbit kamera 3D, zoom, slider massa/jarak/orbit planet, toggle fitur).
- `parse.py` — CLI renderer untuk menghasilkan gambar 3D secara *reproducible*.
- `FUNCTIONS.md` — Dokumentasi mendetail untuk setiap struktur data dan fungsi di seluruh proyek.

## Instalasi
```bash
pip install -r requirements.txt
```

## Menjalankan Aplikasi Interaktif
```bash
python impl.py
```
Kontrol:
- **Klik & Geser (Drag) di viewport:** Orbit kamera 3D mengelilingi black hole.
- **Scroll Mouse:** Zoom jarak kamera.
- **Slider Panel Kanan:**
  - `Radius Rs (Mass)` — Mengatur radius Schwarzschild (sebanding dengan massa black hole).
  - `Cam Distance` — Mengatur jarak kamera dari pusat black hole.
  - `Planet Orbit (deg)` — Menggerakkan planet 3D mengorbit black hole (coba geser ke sekitar `170°–185°` untuk melihat planet terdistorsi di belakang black hole).
- **Tombol Toggle:** Ganti skybox, nyalakan/matikan Accretion Disk, 3D Planet, dan Bruneton LUT Anti-Aliasing.

## Menjalankan CLI Renderer
```bash
# Render default 3D (black hole + accretion disk + 3D sphere planet)
python parse.py --bg starfield_loop_2.jpg --out render_3d.png

# Lihat planet 3D terdistorsi menjadi cincin/busur di balik black hole
python parse.py --bg starfield_loop_2.jpg --planet-angle 176 --pitch 3 --no-disk --out lensed_planet.png

# Resolusi lebih tinggi dengan massa lebih besar
python parse.py --bg starfield_loop_2.jpg --width 1280 --height 720 --rs 1.4 --distance 14 --out hd_hole.png
```
