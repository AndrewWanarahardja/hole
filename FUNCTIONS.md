# Dokumentasi Fungsi — 3D Black Hole Gravitational Lensing Renderer

Dokumen ini menjelaskan secara mendetail setiap struktur data dan fungsi pada proyek **3D Schwarzschild Gravitational Lensing Renderer** yang tersebar di empat file utama:
- `lensing3d.py` — Mesin fisika, prekomputasi LUT/mipmap, *nonlinear ray tracing* 3D, *shading*, *post-processing*, dan mode diagnostik.
- `impl.py` — Aplikasi interaktif berbasis Pygame (orbit kamera 3D, slider, tombol fitur, animasi, dan preset kamera).
- `parse.py` — Antarmuka CLI untuk rendering gambar statis maupun animasi GIF 3D secara *reproducible*.
- `benchmark.py` — Skrip evaluasi kuantitatif & studi ablasi otomatis (menghasilkan gambar perbandingan di `eval_outputs/` serta metrik performa/akurasi).

---

## Arsitektur Pipeline Hybrid

Implementasi menggabungkan dua gagasan utama:
1. **Eric Bruneton (2020)** — *Real-time High-Quality Rendering of Non-Rotating Black Holes*: *precomputed scale-invariant LUT*, *mipmap skybox prefiltering*, serta *accretion disk* dengan efek relativistik (*gravitational redshift*, *Doppler beaming*, *blackbody-to-RGB*, dan ACES *tone mapping*).
2. **Eduard Gröller (1995)** — *Nonlinear Ray Tracing: Visualizing Strange Worlds*: integrasi sinar melengkung 3D via *Velocity Verlet SoA* adaptif dan uji interseksi segmen *piecewise-linear* terhadap objek 3D (*sphere planet* dan *equatorial disk*).

```mermaid
flowchart TD
    A["generate_camera_rays()<br/>Koreksi metrik pengamat statis"] --> B{"Early Bypass (Step 0)<br/>Di luar r_core_esc & jauh dari planet?"}
    B -- Ya --> F["lookup_deflection_lut()<br/>Sisa pembelokan O(1) (Bruneton)"]
    B -- Tidak --> C["SoA Velocity Verlet (Kick-Drift-Kick)<br/>Integrasi sinar melengkung 3D"]
    C --> D["Uji interseksi planet 3D & piringan akresi<br/>(dengan bounding check)"]
    D --> E{"Status sinar?"}
    E -- "Hit Planet / Horizon" --> H["Akumulasi warna HDR<br/>(shade_planet / hitam)"]
    E -- "Lolos keluar" --> F
    E -- "Masih aktif" --> C
    F --> G["sample_skybox_mipmapped()<br/>Trilinear mipmap anti-aliasing"]
    G --> H
    H --> I["apply_bloom() → tone_map_aces()<br/>Separable Gaussian HDR Bloom + ACES Filmic + Gamma sRGB"]
```

---

## 1. `lensing3d.py` — Mesin Fisika & Rendering 3D

### Struktur Data

#### `DeflectionLUT`
Menyimpan tabel prekomputasi 2D pembelokan cahaya Schwarzschild yang bersifat *scale-invariant*:
- `u_min`, `u_max`: batas rentang $u = r_s / r$.
- `u_steps`, `angle_steps`: resolusi grid tabel (`64 × 192`).
- `deflection`: array 2D sudut belok sisa ke tak hingga $\Delta\varphi$ (radian).

#### `Planet3D`
Representasi objek 3D standar berbentuk bola (*sphere planet*):
- `center`: vektor posisi 3D pusat planet `(x, y, z)`.
- `radius`: radius bola planet.
- `spin_angle`: sudut rotasi permukaan prosedural planet (radian).

---

### Fungsi Utilitas Scene 3D

#### `orbital_camera_position(distance, yaw_deg, pitch_deg)`
* **Tujuan:** Menghitung posisi kamera 3D dalam koordinat Kartesian yang mengorbit pusat black hole di $(0, 0, 0)$.
* **Parameter:**
  - `distance` (`float`): jarak kamera dari pusat black hole.
  - `yaw_deg` (`float`): sudut orbit horizontal (derajat).
  - `pitch_deg` (`float`): sudut elevasi vertikal (derajat), di-*clamp* pada $[-82^\circ, 82^\circ]$ untuk mencegah *gimbal lock* dengan vektor `world_up`.
* **Return:** `np.ndarray` berbentuk `(3,)` (`float32`).
* **Rumus:**
  $$x = d \cos(\text{pitch}) \sin(\text{yaw}), \quad y = d \sin(\text{pitch}), \quad z = d \cos(\text{pitch}) \cos(\text{yaw})$$

#### `planet_from_orbit(orbit_deg, orbit_radius=10.5, height_offset=1.4, radius=1.5)`
* **Tujuan:** Menempatkan `Planet3D` pada lintasan orbit melingkar di sekitar black hole.
* **Parameter:**
  - `orbit_deg` (`float`): sudut orbit planet (derajat). Nilai sekitar $180^\circ$ (saat kamera di `yaw = 0°`) menempatkan planet tepat di belakang black hole sehingga teregang menjadi cincin Einstein.
  - `orbit_radius` (`float`): radius orbit planet dari origin.
  - `height_offset` (`float`): sedikit variasi ketinggian $y$ agar komposisi 3D tampak dinamis.
  - `radius` (`float`): radius bola planet.
* **Return:** objek `Planet3D`.

---

### Bagian Prekomputasi & Tekstur (Inspirasi: Eric Bruneton 2020)

#### `SKYBOX_PRESETS`
Konstanta `dict[str, str]` yang memetakan nama preset CLI/UI (`"dark"`, `"multi"`, `"starfield"`, `"porygon"`) ke path file tekstur bawaan (`dark space skybox.png`, `multi-coloured skybox.png`, `starfield_loop_2.jpg`, `porygon.jpg`).

#### `build_skybox_mipmaps(image, max_levels=8)`
* **Tujuan:** Membangun piramida tekstur (*mipmap*) berruang warna **Linear RGB** dari gambar latar belakang *equirectangular*.
* **Parameter:**
  - `image` (`PIL.Image.Image`): gambar latar belakang input.
  - `max_levels` (`int`): jumlah maksimum level mipmap (default `8`, cukup untuk menurunkan skybox 4K `4096 × 2048` hingga `32 × 16`, berhenti otomatis jika dimensi $\le 16$).
* **Return:** `list[np.ndarray]` berisi array `(H_k, W_k, 3)` bertipe `float32` dalam rentang `[0, 1]`.
* **Detail Implementasi:** Menggunakan tabel lookup `_SRGB_TO_LINEAR` (256 entri `float32`) untuk konversi sRGB → Linear RGB secara instan sebelum melakukan *downsampling* bilinear.

#### `infer_skybox_tile_scale(mipmaps)`
* **Tujuan:** Menentukan faktor *tiling* UV secara otomatis berdasarkan dimensi skybox level 0:
  - Mengembalikan `1.0` untuk panorama *equirectangular* 2:1 beresolusi tinggi ($\text{lebar} \ge 1024$, rasio $\approx 2.0$, seperti `dark space skybox.png` dan `multi-coloured skybox.png`) agar dipetakan penuh $360^\circ \times 180^\circ$ tanpa pengulangan atau lipatan di ekuator.
  - Mengembalikan `2.0` untuk tekstur latar kecil non-*equirectangular* lama (`starfield_loop_2.jpg`, `porygon.jpg`).

#### `build_deflection_lut(u_steps=64, angle_steps=192)`
* **Tujuan:** Menghitung tabel pembelokan sinar satu kali saja saat *startup* menggunakan integrasi 2D **SoA Velocity Verlet** tervektorisasi (1 evaluasi percepatan per langkah).
* **Parameter:**
  - `u_steps` (`int`): jumlah sampel sepanjang $u = r_s / r \in [0.002, 0.50]$.
  - `angle_steps` (`int`): jumlah sampel sepanjang sudut emisi lokal $\delta \in [0, \pi]$.
* **Return:** objek `DeflectionLUT`.
* **Detail Fisika & Numerik:**
  - Karena menggunakan variabel tak berdimensi $u = r_s / r$, tabel ini **berlaku untuk semua nilai massa / $r_s$** tanpa perlu dihitung ulang saat pengguna menggeser slider massa.
  - Mengakumulasi sudut belok secara inkremental di tiap langkah (`arctan2(v_old × v_new, v_old · v_new)`) sehingga aman dari diskontinuitas *branch-cut* $2\pi$ pada sinar yang memutar penuh di sekitar *photon sphere*.

#### `lookup_deflection_lut(lut, u, delta)`
* **Tujuan:** Mengambil sisa sudut belok ke tak hingga secara instan ($O(1)$ per sinar).
* **Parameter:**
  - `lut` (`DeflectionLUT`): tabel prekomputasi.
  - `u` (`np.ndarray`): array nilai $r_s / r$.
  - `delta` (`np.ndarray`): array sudut sinar terhadap vektor radial keluar $\hat{\mathbf{r}}$.
* **Return:** `deflection_angle` berbentuk `(N,)`.
* **Detail Implementasi:** Menormalisasi `(u, delta)` ke indeks grid lalu melakukan interpolasi bilinear pada keempat tetangga terdekat.

#### `_sample_equirect_level(tex, u, v)`
* **Tujuan:** Fungsi bantu internal untuk *bilinear texture lookup* pada satu level tekstur *equirectangular*.
* **Detail Implementasi:** Koordinat horizontal `u` membungkus secara siklik (`% 1.0`), sedangkan koordinat vertikal `v` di-*clamp* pada `[0, 1]`.

#### `sample_skybox_mipmapped(mipmaps, directions, beam_stretch, use_mipmaps=True, tile_scale=None)`
* **Tujuan:** Mengambil warna skybox 3D dari arah akhir sinar dengan *anti-aliasing* berbasis *mipmap* (*trilinear filtering*).
* **Parameter:**
  - `mipmaps` (`list[np.ndarray]`): piramida tekstur hasil `build_skybox_mipmaps`.
  - `directions` (`np.ndarray`): vektor arah sinar 3D ternormalisasi `(N, 3)`.
  - `beam_stretch` (`np.ndarray`): faktor pelebaran berkas sinar `(N,)` dari divergensi arah layar.
  - `use_mipmaps` (`bool`): jika `False`, langsung sampling level 0 (berguna untuk membandingkan efek AA).
  - `tile_scale` (`float | None`): jika `None`, dipilih otomatis via `infer_skybox_tile_scale` (`1.0` untuk panorama *equirectangular* 2:1 sejati, `2.0` + *mirrored repeat* untuk gambar latar kecil lama).
* **Return:** warna Linear RGB berbentuk `(N, 3)`.
* **Rumus LOD:**
  $$\text{LOD} = \operatorname{clip}\!\left(\log_2(\max(1, \text{beam\_stretch})),\; 0,\; L_{\max}\right)$$

---

### Bagian Nonlinear Ray Tracing 3D (Inspirasi: Eduard Gröller 1995)

#### `generate_camera_rays(width, height, cam_pos, cam_target, fov_deg, rs)`
* **Tujuan:** Membangkitkan seluruh sinar primer dari kamera *pinhole* 3D lengkap dengan koreksi relativitas umum untuk pengamat statis Schwarzschild.
* **Parameter:**
  - `width`, `height` (`int`): resolusi render.
  - `cam_pos`, `cam_target` (`np.ndarray`): posisi kamera dan titik bidik 3D.
  - `fov_deg` (`float`): sudut pandang vertikal (derajat).
  - `rs` (`float`): radius Schwarzschild.
* **Return:** tuple `(pos0, vel0, h2, local_dirs)` berbentuk `(N, 3), (N, 3), (N,), (N, 3)`.
* **Detail Fisika:**
  - Memecah arah lokal kamera $\hat{\mathbf{d}}$ menjadi komponen radial $\mathbf{d}_\parallel$ dan tangensial $\mathbf{d}_\perp$, lalu menskalakan kecepatan awal ODE menjadi:
    $$\mathbf{v}_0 = \mathbf{d}_{\parallel} + \frac{\mathbf{d}_{\perp}}{\sqrt{1 - r_s / r_0}}$$
  - Dengan skalasi ini, momentum sudut spesifik $h = \|\mathbf{r}_0 \times \mathbf{v}_0\|$ sama persis dengan *impact parameter* eksak $b = r_0 \sin\delta / \sqrt{1 - r_s/r_0}$ dan konstan sepanjang integrasi.

#### `geodesic_acceleration` & Integrasi Sinar (Velocity Verlet SoA)
Pada versi teroptimasi, fungsi `geodesic_acceleration` dan `rk4_step` sebelumnya digabung langsung ke dalam loop **SoA Velocity Verlet (Kick-Drift-Kick)** di `render_scene_3d` dan `build_deflection_lut`. Percepatan efektif geodesik foton Schwarzschild tetap identik:
$$\mathbf{a}(\mathbf{r}) = -\frac{3}{2} r_s h^2 \frac{\mathbf{r}}{\|\mathbf{r}\|^5}$$
namun hanya membutuhkan **1 evaluasi percepatan per langkah** (dibandingkan 4 pada RK4) dengan array 1D kontigu (`px, py, pz, vx, vy, vz, ax, ay, az`) untuk performa jauh lebih tinggi di NumPy.

#### `intersect_segment_sphere(p0, p1, center, radius)`
* **Tujuan:** Menguji apakah segmen garis *piecewise-linear* $[\mathbf{p}_0, \mathbf{p}_1]$ menabrak bola planet 3D (konsep inti *nonlinear ray intersection* Gröller 1995).
* **Parameter:** titik awal `p0`, titik akhir `p1` (`(M, 3)`), pusat bola `center` (`(3,)`), dan `radius` (`float`).
* **Return:** `(hit_mask, t_hit, hit_pos)`.
* **Detail Implementasi:** Menyelesaikan persamaan kuadrat $\|(\mathbf{p}_0 - \mathbf{c}) + t(\mathbf{p}_1 - \mathbf{p}_0)\|^2 = R^2$ dan mengambil akar terkecil $t \in [0, 1]$. Karena dijalankan pada setiap segmen sinar melengkung, sinar yang membelok melewati balik black hole otomatis dapat menabrak planet dan membentuk *secondary lensed image* atau cincin Einstein.

#### `intersect_segment_disk(p0, p1, r_in, r_out)`
* **Tujuan:** Mendeteksi apakah segmen $[\mathbf{p}_0, \mathbf{p}_1]$ memotong bidang ekuator piringan akresi ($y = 0$) pada jarak radial $r \in [r_{\text{in}}, r_{\text{out}}]$.
* **Parameter:** `p0`, `p1` (`(M, 3)`), radius dalam `r_in` ($3\,r_s$ / ISCO), dan radius luar `r_out` ($7.5\,r_s$).
* **Return:** `(hit_mask, t_hit, hit_pos)`.
* **Detail Implementasi:** Mengecek perubahan tanda koordinat $y$ ($y_0 y_1 \le 0$), menghitung titik potong eksak $t = -y_0 / (y_1 - y_0)$, lalu memfilter radius pada bidang XZ.

---

### Bagian Shading Fisik & Tone Mapping

#### `blackbody_to_rgb(temp_kelvin)`
* **Tujuan:** Mengonversi suhu termal benda hitam (dalam Kelvin, `1000 K – 40000 K`) menjadi warna Linear RGB.
* **Parameter:** `temp_kelvin` (`np.ndarray`) array suhu dalam Kelvin.
* **Return:** warna Linear RGB `(K, 3)` (`float32`).
* **Detail Implementasi:** Menggunakan aproksimasi lokus Planckian (Tanner Helland) untuk sRGB lalu dikonversi ke ruang linier (`** 2.2`).

#### `shade_accretion_disk(hit_pos, ray_dir, rs, r_in, r_out, spin_time=0.0, relativistic=True)`
* **Tujuan:** Menghitung emisi warna HDR dan opasitas piringan akresi dengan efek relativistik (inspirasi Bruneton 2020).
* **Parameter:**
  - `hit_pos` (`(K, 3)`): titik potong pada bidang $y = 0$.
  - `ray_dir` (`(K, 3)`): arah sinar datang dari kamera (mundur).
  - `rs`, `r_in`, `r_out`: parameter geometri black hole dan disk.
  - `spin_time` (`float`): fase rotasi opsional untuk pola filamen spiral.
  - `relativistic` (`bool`): jika `True` (default), menerapkan *gravitational redshift* dan *Doppler beaming*; jika `False`, faktor pergeseran frekuensi diset $g = 1$ (tampilan simetris untuk studi ablasi).
* **Return:** tuple `(emission_rgb, opacity)` untuk *front-to-back alpha compositing*.
* **Rumus Fisika:**
  - Kecepatan orbit lokal Keplerian: $v_{\text{loc}} = \sqrt{\frac{r_s}{2(r - r_s)}}$
  - Pergeseran frekuensi gabungan (*gravitational redshift* + *Doppler beaming*):
    $$g = \frac{\sqrt{1 - 1.5\,r_s / r}}{1 + v_{\text{loc}} (\hat{\mathbf{v}}_{\text{orb}} \cdot \hat{\mathbf{d}}_{\text{ray}})}$$
  - Temperatur teramati $T_{\text{obs}} = g \cdot T_{\text{emit}}(r)$ dengan $T_{\text{emit}}(r) = 7200\,(r_{\text{in}}/r)^{0.75}\text{ K}$ dan penguatan kecerahan $\propto g^{3.2}$. Sisi piringan yang berputar menuju kamera tampak terang kebiruan (*blueshift*), sedangkan sisi yang menjauh tampak lebih redup dan kemerahan (*redshift*).

#### `shade_planet(hit_pos, ray_dir, planet, rs, relativistic=True)`
* **Tujuan:** Melakukan *shading* 3D pada permukaan *sphere planet*.
* **Parameter:** titik tabrak `hit_pos`, arah sinar `ray_dir`, objek `planet`, `rs`, dan `relativistic` (mengaktifkan/menonaktifkan *gravitational redshift* halus $\sqrt{1 - r_s / r}$).
* **Return:** warna Linear RGB `(K, 3)`.
* **Komponen Shading:**
  1. Normal permukaan analitik $\hat{\mathbf{n}} = (\mathbf{p}_{\text{hit}} - \mathbf{c}_p)/R_p$.
  2. Tekstur prosedural berbasis bujur/lintang (samudra biru, daratan hijau/gurun, es kutub, dan awan putih).
  3. Pencahayaan **Lambertian diffuse** + **Blinn-Phong specular** (terutama pantulan pada samudra) yang disinari dari pusat piringan akresi hangat, ditambah sedikit *ambient* dingin agar sisi gelap tetap terlihat bentuknya.
  4. **Fresnel atmospheric rim glow** (pendar biru tipis pada sudut pandang miring di tepi planet).
  5. Faktor *gravitational redshift* halus $\sqrt{1 - r_s / r}$ (saat `relativistic=True`).

#### `_blur_1d_5tap(img, axis)`
* **Tujuan:** Fungsi bantu internal untuk *separable* 5-tap Gaussian blur cepat pada satu sumbu (`axis=0` vertikal atau `axis=1` horizontal) dengan bobot `[0.06136, 0.24477, 0.38774, 0.24477, 0.06136]` dan *edge padding*.

#### `apply_bloom(hdr_img, threshold=0.75, strength=0.60)`
* **Tujuan:** Menerapkan *post-processing* HDR Bloom pada buffer Linear RGB sebelum *tone mapping*.
* **Tahapan:** *bright-pass* (`max(hdr_img - threshold, 0)`), *downsample* $2\times$, dua *pass* *separable* 5-tap Gaussian blur (`_blur_1d_5tap`), *upsample* $2\times$, *3-tap smoothing* ringan untuk menghilangkan artefak blok $2\times 2$, lalu penjumlahan aditif (`hdr_img + strength * glow`).

#### `_colormap_inferno(t)`
* **Tujuan:** Memetakan array skalar ternormalisasi `t` $\in [0, 1]$ ke palet warna RGB `uint8` mirip *Inferno* untuk mode visualisasi diagnostik (`deflection` dan `lod`).

#### `tone_map_aces(hdr_rgb)`
* **Tujuan:** Memetakan warna Linear HDR (yang nilainya bisa jauh di atas `1.0` akibat *Doppler beaming*) ke rentang tampilan `[0, 255]` (`uint8`) secara sinematik.
* **Detail Implementasi:** Menerapkan kurva *ACES Filmic* $\frac{x(2.51x + 0.03)}{x(2.43x + 0.59) + 0.14}$ diikuti koreksi gamma Linear → sRGB (`** (1/2.2)`).

---

### Orkestrator Utama

#### `render_scene_3d(skybox_mipmaps, lut, width, height, cam_pos, cam_target=None, fov_deg=55.0, rs=1.0, planet=None, show_disk=True, use_lut_aa=True, max_steps=120, disk_spin_time=0.0, bloom=True, relativistic=True, use_hybrid_lut=True, view_mode="shaded", sky_tile_scale=None)`
* **Tujuan:** Menyatukan seluruh pipeline hybrid Gröller + Bruneton menjadi satu gambar akhir `PIL.Image`.
* **Parameter Tambahan Penting:**
  - `bloom` (`bool`): mengaktifkan/menonaktifkan `apply_bloom()` sebelum ACES *tone mapping*.
  - `relativistic` (`bool`): mengaktifkan/menonaktifkan efek Doppler beaming & gravitational redshift pada disk dan planet.
  - `use_hybrid_lut` (`bool`): jika `True`, memakai *Step-0 Early Bypass* + `DeflectionLUT`; jika `False`, menjalankan integrasi numerik penuh ($r_{\text{core\_esc}} = 100\,r_s$) sebagai referensi *ground truth*.
  - `view_mode` (`str`): memilih mode keluaran — `"shaded"` (render akhir), `"deflection"` (heatmap sudut belok total), `"lod"` (peta level mipmap), atau `"fate"` (status akhir sinar: *horizon*, *early bypass*, *curved escape*, *disk*, *planet*).
  - `sky_tile_scale` (`float | None`): *override* skala *tiling* UV skybox (`None` = deteksi otomatis).
* **Tahapan Eksekusi:**
  1. **Bangkitkan sinar & bounding sphere:** Menghitung $r_{\text{core\_esc}}$ (black hole + disk, atau $100\,r_s$ bila `use_hybrid_lut=False`) dan radius luar planet jika aktif.
  2. **Early Bypass (Step 0):** Bila `use_hybrid_lut=True`, sinar di luar $r_{\text{core\_esc}}$ yang bergerak menjauh atau memenuhi ketidaksetaraan Schwarzschild $h^2 > r_{\text{core\_esc}}^2 / (1 - r_s / r_{\text{core\_esc}})$ langsung dilewatkan ke tahap LUT — kecuali sinar yang berpotensi melintas dekat *bounding cylinder* bola planet 3D.
  3. **Active-Ray Compaction + Loop SoA Velocity Verlet:** Hanya sinar aktif yang disimpan dalam array 1D kontigu (`px, py, pz, vx, vy, vz, ax, ay, az`) dan diintegrasikan dengan metode *Kick-Drift-Kick* (1 evaluasi percepatan $\mathbf{a} = -\frac{3}{2} r_s h^2 \mathbf{r}/\|\mathbf{r}\|^5$ per langkah) serta langkah `dt` adaptif. Di setiap segmen:
     - Uji interseksi bola planet 3D hanya dipanggil pada subset sinar di dekat *bounding sphere* segmen terhadap planet.
     - Uji interseksi piringan akresi ($y = 0$) dibandingkan dengan `t_planet` agar oklusi akurat, lalu warna disk diakumulasi secara *front-to-back alpha compositing*.
     - Menghentikan sinar yang menabrak planet, terserap *event horizon* ($r \le 1.03\,r_s$), memiliki transmitansi $< 1.5\%$, atau lolos keluar bounding sphere.
  4. **Far-Field LUT Completion & Skybox Sampling:** Untuk sinar yang lolos, kecepatan ODE dikonversi kembali ke arah ortonormal pengamat statis, sisa pembelokan diambil dari `lookup_deflection_lut` (jika `use_hybrid_lut=True`), lalu arah akhir di tak hingga disampling pada skybox menggunakan `sample_skybox_mipmapped` dengan *screen-space beam stretch* yang tepi shadow/planet-nya di-*mask*.
  5. **Visualisasi Diagnostik / Post-Processing:** Jika `view_mode` bukan `"shaded"`, mengembalikan visualisasi diagnostik (`deflection`, `lod`, atau `fate`); jika `"shaded"`, menjalankan `apply_bloom` (bila `bloom=True`) lalu mengonversi buffer HDR ke `PIL.Image` RGB melalui `tone_map_aces`.

---

## 2. `impl.py` — Aplikasi Interaktif Pygame

#### `convert_to_surface(image, target_size=None)`
* **Tujuan:** Mengonversi hasil render `PIL.Image` menjadi `pygame.Surface` siap tampil di layar.
* **Detail:** Jika `target_size` berbeda dari ukuran gambar (misalnya saat mode *preview* cepat `200 × 134` diperbesar ke viewport `720 × 480`), fungsi melakukan *scaling* via `pygame.transform.smoothscale` langsung pada `Surface` tanpa alokasi ulang buffer besar di PIL.

#### `draw_slider(screen, font, x, y, slider_width, label, value, min_value, max_value, fmt=".2f")`
* **Tujuan:** Menggambar komponen slider linier (label nilai, track abu-abu, bar progres biru, dan *handle* lingkaran) pada panel kontrol kanan.

#### `slider_value_linear(mouse_x, x, slider_width, min_value, max_value)`
* **Tujuan:** Memetakan koordinat kursor mouse `mouse_x` menjadi nilai float ter-*clamp* pada rentang `[min_value, max_value]`.

#### `draw_button(screen, font, rect, text, active=False)`
* **Tujuan:** Menggambar tombol klik dengan sudut membulat (*rounded rect*) dan warna sorotan biru ketika berstatus `active=True`.

#### `main()`
* **Tujuan:** Menjalankan aplikasi interaktif 3D Pygame.
* **Alur Kerja:**
  - Memuat skybox awal (`dark space skybox.png`) menjadi mipmap dan memanggil `build_deflection_lut()` satu kali di awal; skybox berikutnya (`multi-coloured skybox.png`, `starfield_loop_2.jpg`, `porygon.jpg`) dimuat & di-*cache* secara *lazy* saat tombol *Sky* diklik.
  - Mengelola interaksi pengguna: *drag* di viewport untuk orbit kamera (`yaw`, `pitch`), *scroll mouse* untuk zoom (`cam_dist`), tiga slider (`Radius Rs (Mass)`, `Cam Distance`, `Planet Orbit (deg)`), **8 tombol fitur** (*Sky*, *Accretion Disk*, *3D Planet*, *Bruneton LUT AA*, *HDR Bloom*, *Relativistic*, *View*, *Animate*), **3 tombol preset kamera** (`P1: Gargantua`, `P2: Ring`, `P3: Top`), serta *shortcut* keyboard (`Space` untuk animasi, `V` untuk ganti mode visualisasi, `1`–`3` untuk preset kamera).
  - Menerapkan strategi **dua resolusi**: saat pengguna masih menggeser slider, mengorbit kamera, atau menjalankan animasi, render dilakukan pada resolusi preview `200 × 134` (`max_steps=80`) agar tetap responsif; begitu tombol mouse dilepas (atau animasi dijeda), otomatis merender ulang resolusi penuh `720 × 480` (`max_steps=125`).

---

## 3. `parse.py` — CLI Renderer

#### `valid_rs(value)`
* **Tujuan:** Validator `argparse` untuk memastikan nilai `--rs` berada di rentang aman `[0.2, 3.0]`.

#### `valid_distance(value)`
* **Tujuan:** Validator `argparse` untuk memastikan jarak kamera `--distance` berada di rentang aman `[5.0, 50.0]`.

#### `parse_arguments()`
* **Tujuan:** Mendefinisikan seluruh argumen baris perintah (`--bg` yang mendukung preset `dark | multi | starfield | porygon` atau path file langsung, `--tile-scale`, `--out`, `--width`, `--height`, `--rs`, `--distance`, `--yaw`, `--pitch`, `--fov`, `--planet-angle`, `--planet-radius`, `--no-planet`, `--no-disk`, `--no-aa`, `--no-bloom`, `--no-relativistic`, `--no-bypass`, `--view`, `--spin-time`, `--animate`, `--fps`).

#### `main()`
* **Tujuan:** Menjalankan rendering *headless* dari terminal tanpa mengimpor Pygame: memuat skybox, membangun mipmap & LUT, lalu merender gambar statis melalui `render_scene_3d` (`max_steps=140`, atau `260` saat `--no-bypass`) atau menghasilkan animasi GIF sebanyak `--animate` frame pada `--fps` tertentu, mencetak durasi prekomputasi serta render, dan menyimpan hasilnya ke `--out`.

---

## 4. `benchmark.py` — Evaluasi Kuantitatif & Ablasi Otomatis

#### `_label(img, text)`
* **Tujuan:** Menambahkan kotak label teks pada pojok kiri atas gambar hasil render untuk memudahkan pembacaan panel perbandingan.

#### `_hstack(images)`
* **Tujuan:** Menggabungkan daftar gambar `PIL.Image` secara horizontal menjadi satu kanvas perbandingan.

#### `_psnr_mae(ref, test)`
* **Tujuan:** Menghitung metrik error gambar **PSNR (dB)** dan **MAE (0–255)** antara gambar referensi (integrasi numerik penuh) dan gambar uji (Hybrid Bypass + LUT).

#### `main()`
* **Tujuan:** Menjalankan rangkaian evaluasi kuantitatif dan studi ablasi otomatis (menerima argumen opsional `--bg`, default `multi-coloured skybox.png`), mencetak tabel Markdown hasil benchmark, serta menyimpan gambar perbandingan ke `eval_outputs/`:
  1. `cmp_hybrid_vs_full.png` — Hybrid Bypass + LUT (`max_steps=140`) vs. integrasi numerik penuh (`max_steps=260`) beserta peta error $\times 8$, speedup, MAE, dan PSNR.
  2. `cmp_aa.png` — Bruneton Mipmap AA ON vs. OFF lengkap dengan *zoom crop* di dekat *photon sphere*.
  3. `cmp_relativistic.png` — Efek relativistik (Doppler beaming + gravitational redshift) ON vs. OFF.
  4. `cmp_bloom.png` — Post-processing HDR Bloom ON vs. OFF.
  5. `diagnostic_modes.png` — Grid $2\times 2$ empat mode visualisasi diagnostik (`shaded`, `deflection`, `lod`, `fate`).
  6. Tabel skalabilitas resolusi (`320×180`, `640×360`, `800×450`, `1280×720`) dengan waktu render (ms) dan *effective FPS*.
