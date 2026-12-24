# 3D Black Hole Gravitational Lensing Renderer
Hello there!
This was made by Andrew, Davin, and Farrell for the purposes of the final project assignment.

Proyek ini adalah peningkatan (*upgrade*) dari simulasi *2D point-mass lensing* menjadi **3D Schwarzschild Gravitational Lensing Renderer** dengan objek 3D standar (*sphere planet*) dan *relativistic accretion disk*.

## Inspirasi Paper
1. **Eric Bruneton (2020)** — *Real-time High-Quality Rendering of Non-Rotating Black Holes* ([arXiv:2010.08735](https://arxiv.org/abs/2010.08735))
   - **Precomputed 2D Deflection LUT** (`build_deflection_lut`, `lookup_deflection_lut`): invarian skala terhadap $u = r_s / r$ dan sudut $\delta$, menyelesaikan pembelokan sinar *far-field* dalam $O(1)$.
   - **Mipmap Skybox Prefiltering** (`build_skybox_mipmaps`, `sample_skybox_mipmapped`): mengurangi *aliasing/shimmering* di sekitar *photon sphere*.
   - **Relativistic Accretion Disk** (`shade_accretion_disk`, `blackbody_to_rgb`, `apply_bloom`, `tone_map_aces`): profil suhu radial, *gravitational redshift*, *Doppler beaming*, konversi *blackbody-to-RGB*, HDR bloom, dan ACES *tone mapping*.
2. **Eduard Gröller (1995)** — *Nonlinear Ray Tracing: Visualizing Strange Worlds* (*The Visual Computer*, Vol. 11)
   - **Integrasi Numerik Sinar Melengkung 3D (SoA Velocity Verlet):** melacak geodesik foton Schwarzschild 3D dengan *adaptive step size* (1 evaluasi percepatan per langkah) serta *early bypass* untuk sinar *far-field*.
   - **Piecewise-Linear Curved Ray Intersection** (`intersect_segment_sphere`, `intersect_segment_disk`): menguji tabrakan segmen sinar melengkung terhadap **3D sphere planet** dan piringan akresi, menghasilkan *primary image* sekaligus *secondary lensed image* (cincin/busur Einstein).

## Struktur File
- `lensing3d.py` — Mesin fisika & rendering 3D (*LUT*, *mipmaps*, SoA Velocity Verlet, interseksi planet 3D & disk, shading fisik, *HDR bloom*, *diagnostic views*, *tone mapping*).
- `impl.py` — Aplikasi interaktif berbasis Pygame (orbit kamera 3D, zoom, slider, toggle fitur, mode diagnostik, animasi, dan preset kamera).
- `parse.py` — CLI renderer untuk menghasilkan gambar 3D, mode diagnostik, atau animasi GIF secara *reproducible*.
- `benchmark.py` — Skrip evaluasi kuantitatif & ablasi otomatis (menyimpan gambar perbandingan ke `eval_outputs/` dan mencetak tabel Markdown).
- `FUNCTIONS.md` — Dokumentasi mendetail struktur data dan fungsi di seluruh proyek.

## Instalasi
```bash
pip install -r requirements.txt
```

## Menjalankan Aplikasi Interaktif
```bash
python impl.py
```
Kontrol:
- **Mouse:**
  - **Klik & Geser (Drag) di viewport:** Orbit kamera 3D mengelilingi black hole.
  - **Scroll Mouse:** Zoom jarak kamera mendekat/menjauh dari black hole.
- **Slider Panel Kanan:**
  - **`Radius Rs (Mass)`:** Mengatur radius Schwarzschild (sebanding dengan massa black hole dan ukuran bayangan *event horizon*).
  - **`Cam Distance`:** Mengatur jarak kamera dari pusat black hole.
  - **`Planet Orbit (deg)`:** Menggerakkan posisi planet 3D mengelilingi black hole (coba geser ke sekitar `170°–185°` untuk melihat planet teregang menjadi cincin/busur Einstein di belakang black hole).
- **Tombol Panel Kanan:**
  - **`Sky`:** Mengganti tekstur latar belakang (*skybox* *equirectangular*: `Dark Space`, `Multi-Colour`, `Starfield`, `Porygon`).
  - **`Accretion Disk`:** Menyalakan/mematikan piringan akresi di sekitar black hole.
  - **`3D Planet`:** Menyalakan/mematikan objek planet 3D yang mengorbit black hole.
  - **`Bruneton LUT AA`:** Menyalakan/mematikan *mipmap anti-aliasing* untuk mengurangi *shimmering* di dekat *photon sphere*.
  - **`HDR Bloom`:** Menyalakan/mematikan efek pendar cahaya (*glow*) pada area terang piringan akresi sebelum ACES *tone mapping*.
  - **`Relativistic`:** Menyalakan/mematikan efek *Doppler beaming* & *gravitational redshift* (sisi piringan yang mendekat tampak terang kebiruan, yang menjauh redup kemerahan).
  - **`View`:** Mengganti mode tampilan antara `shaded` (render normal), `deflection` (peta sudut belok cahaya), `lod` (peta level mipmap/pelebaran berkas), dan `fate` (status akhir sinar: *horizon*, *early bypass*, *curved escape*, *disk*, *planet*).
  - **`Animate: Play/Pause`:** Memutar atau menjeda animasi rotasi piringan akresi dan orbit planet secara otomatis.
  - **`P1` / `P2` / `P3`:** Preset sudut kamera cepat — `P1` (*Gargantua*, sudut miring sinematik), `P2` (*Ring*, planet tepat di belakang black hole membentuk cincin Einstein), dan `P3` (*Top*, tampak atas).
- **Shortcut Keyboard:**
  - **`Space`:** Play/Pause animasi.
  - **`V`:** Ganti mode tampilan (`shaded` → `deflection` → `lod` → `fate`).
  - **`1` / `2` / `3`:** Pindah ke preset kamera `P1`, `P2`, atau `P3`.

## Menjalankan CLI Renderer
```bash
# Render default 3D dengan skybox equirectangular 4K (preset: dark | multi | starfield | porygon)
python parse.py --bg dark --out render_dark.png
python parse.py --bg multi --out render_multi.png

# Atau langsung sebutkan path file skybox
python parse.py --bg "multi-coloured skybox.png" --out render_3d.png

# Mode visualisasi diagnostik (shaded | deflection | lod | fate)
python parse.py --bg multi --view deflection --out diag_deflection.png

# Render tanpa bloom / tanpa efek relativistik / tanpa early bypass (pure numerical)
python parse.py --bg dark --no-bloom --no-relativistic --no-bypass --out ref_full.png

# Animasi GIF planet melintas di belakang black hole sambil disk berputar
python parse.py --bg multi --planet-angle 180 --pitch 3 --width 480 --height 270 --animate 36 --fps 15 --out orbit.gif
```

## Reproduksi Hasil Evaluasi & Benchmark
```bash
python benchmark.py
```
Menghasilkan tabel performa/PSNR di terminal serta gambar perbandingan di `eval_outputs/`:
- `cmp_hybrid_vs_full.png` — Hybrid (Early Bypass + LUT) vs Pure Numerical Integration + peta galat 8×.
- `cmp_aa.png` — Bruneton Mipmap AA ON vs OFF beserta *zoom crop* di dekat *photon sphere*.
- `cmp_relativistic.png` — Efek relativistik (Doppler beaming & redshift) ON vs OFF.
- `cmp_bloom.png` — HDR Bloom ON vs OFF.
- `diagnostic_modes.png` — Grid 2×2 mode visualisasi (`shaded`, `deflection`, `lod`, `fate`).
