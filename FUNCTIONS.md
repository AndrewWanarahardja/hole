# Dokumentasi Fungsi — 3D Black Hole Gravitational Lensing Renderer

Dokumen ini menjelaskan secara mendetail setiap struktur data dan fungsi pada proyek **3D Schwarzschild Gravitational Lensing Renderer** yang tersebar di tiga file utama:
- `lensing3d.py` — Mesin fisika, prekomputasi LUT/mipmap, *nonlinear ray tracing* 3D, dan *shading*.
- `impl.py` — Aplikasi interaktif berbasis Pygame (orbit kamera 3D, slider, tombol toggle).
- `parse.py` — Antarmuka CLI untuk rendering gambar 3D secara *reproducible*.

---

## Arsitektur Pipeline Hybrid

Implementasi menggabungkan dua gagasan utama:
1. **Eric Bruneton (2020)** — *Real-time High-Quality Rendering of Non-Rotating Black Holes*: *precomputed scale-invariant LUT*, *mipmap skybox prefiltering*, serta *accretion disk* dengan efek relativistik (*gravitational redshift*, *Doppler beaming*, *blackbody-to-RGB*, dan ACES *tone mapping*).
2. **Eduard Gröller (1995)** — *Nonlinear Ray Tracing: Visualizing Strange Worlds*: integrasi sinar melengkung 3D via RK4 adaptif dan uji interseksi segmen *piecewise-linear* terhadap objek 3D (*sphere planet* dan *equatorial disk*).

```mermaid
flowchart TD
    A["generate_camera_rays()<br/>Koreksi metrik pengamat statis"] --> B{"Early Bypass (Step 0)<br/>h^2 > R_esc^2 / (1 - rs/R_esc)?"}
    B -- Ya --> F["lookup_deflection_lut()<br/>Sisa pembelokan O(1) (Bruneton)"]
    B -- Tidak --> C["rk4_step() + geodesic_acceleration()<br/>Integrasi sinar melengkung 3D (Gröller)"]
    C --> D["intersect_segment_sphere() & intersect_segment_disk()<br/>Uji tabrakan planet 3D & piringan akresi"]
    D --> E{"Status sinar?"}
    E -- "Hit Planet / Horizon" --> H["Akumulasi warna HDR<br/>(shade_planet / hitam)"]
    E -- "Lolos r > R_escape" --> F
    E -- "Masih aktif" --> C
    F --> G["sample_skybox_mipmapped()<br/>Trilinear mipmap anti-aliasing"]
    G --> H
    H --> I["tone_map_aces()<br/>ACES Filmic + Gamma sRGB"]
```

---

## 1. `lensing3d.py` — Mesin Fisika & Rendering 3D

### Struktur Data

#### `DeflectionLUT`
Menyimpan tabel prekomputasi 2D pembelokan cahaya Schwarzschild yang bersifat *scale-invariant*:
- `u_min`, `u_max`: batas rentang $u = r_s / r$.
- `u_steps`, `angle_steps`: resolusi grid tabel (`64 × 192`).
- `deflection`: array 2D sudut belok sisa ke tak hingga $\Delta\varphi$ (radian).
- `jacobian`: array 2D turunan $|\partial \Delta\varphi / \partial \delta|$ untuk mengestimasi pelebaran berkas sinar (*beam stretching*).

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

#### `build_skybox_mipmaps(image, max_levels=6)`
* **Tujuan:** Membangun piramida tekstur (*mipmap*) berruang warna **Linear RGB** dari gambar latar belakang *equirectangular*.
* **Parameter:**
  - `image` (`PIL.Image.Image`): gambar latar belakang input.
  - `max_levels` (`int`): jumlah maksimum level mipmap (tiap level mengecil 2× lebar & tinggi).
* **Return:** `list[np.ndarray]` berisi array `(H_k, W_k, 3)` bertipe `float32` dalam rentang `[0, 1]`.
* **Detail Implementasi:** Mengonversi sRGB ke Linear RGB (`(arr / 255.0) ** 2.2`) sebelum melakukan *downsampling* bilinear, agar *filtering* dan *tone mapping* tidak menggelapkan bintang secara tidak alami.

#### `build_deflection_lut(u_steps=64, angle_steps=192)`
* **Tujuan:** Menghitung tabel pembelokan sinar dan *beam Jacobian* satu kali saja saat *startup* (~750 ms) menggunakan RK4 2D tervektorisasi.
* **Parameter:**
  - `u_steps` (`int`): jumlah sampel sepanjang $u = r_s / r \in [0.002, 0.50]$.
  - `angle_steps` (`int`): jumlah sampel sepanjang sudut emisi lokal $\delta \in [0, \pi]$.
* **Return:** objek `DeflectionLUT`.
* **Detail Fisika & Numerik:**
  - Karena menggunakan variabel tak berdimensi $u = r_s / r$, tabel ini **berlaku untuk semua nilai massa / $r_s$** tanpa perlu dihitung ulang saat pengguna menggeser slider massa.
  - Mengakumulasi sudut belok secara inkremental di tiap langkah (`arctan2(v_old × v_new, v_old · v_new)`) sehingga aman dari diskontinuitas *branch-cut* $2\pi$ pada sinar yang memutar penuh di sekitar *photon sphere*.
  - Menghitung `jacobian = |d(deflection)/d(delta)|` dengan `np.gradient` sebagai estimasi seberapa kuat dua sinar bertetangga melebar (dasar pemilihan level mipmap).

#### `lookup_deflection_lut(lut, u, delta)`
* **Tujuan:** Mengambil sisa sudut belok ke tak hingga dan nilai *beam Jacobian* secara instan ($O(1)$ per sinar).
* **Parameter:**
  - `lut` (`DeflectionLUT`): tabel prekomputasi.
  - `u` (`np.ndarray`): array nilai $r_s / r$.
  - `delta` (`np.ndarray`): array sudut sinar terhadap vektor radial keluar $\hat{\mathbf{r}}$.
* **Return:** tuple `(deflection_angle, beam_jacobian)` masing-masing berbentuk `(N,)`.
* **Detail Implementasi:** Menormalisasi `(u, delta)` ke indeks grid lalu melakukan interpolasi bilinear pada keempat tetangga terdekat.

#### `_sample_equirect_level(tex, u, v)`
* **Tujuan:** Fungsi bantu internal untuk *bilinear texture lookup* pada satu level tekstur *equirectangular*.
* **Detail Implementasi:** Koordinat horizontal `u` membungkus secara siklik (`% 1.0`), sedangkan koordinat vertikal `v` di-*clamp* pada `[0, 1]`.

#### `sample_skybox_mipmapped(mipmaps, directions, beam_stretch, use_mipmaps=True, tile_scale=2.0)`
* **Tujuan:** Mengambil warna skybox 3D dari arah akhir sinar dengan *anti-aliasing* berbasis *mipmap* (*trilinear filtering*).
* **Parameter:**
  - `mipmaps` (`list[np.ndarray]`): piramida tekstur hasil `build_skybox_mipmaps`.
  - `directions` (`np.ndarray`): vektor arah sinar 3D ternormalisasi `(N, 3)`.
  - `beam_stretch` (`np.ndarray`): faktor pelebaran berkas sinar `(N,)` dari Jacobian LUT & divergensi layar.
  - `use_mipmaps` (`bool`): jika `False`, langsung sampling level 0 (berguna untuk membandingkan efek AA).
  - `tile_scale` (`float`): pengali *tiling* UV (`2.0`) dengan pantulan vertikal (*mirrored repeat*) agar tekstur latar tetap tajam pada FOV sempit tanpa jahitan kutub.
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

#### `geodesic_acceleration(pos, h2, rs)`
* **Tujuan:** Menghitung percepatan pembelokan foton dalam ruang-waktu Schwarzschild pada koordinat Kartesian 3D.
* **Parameter:**
  - `pos` (`np.ndarray`): posisi sinar aktif `(M, 3)`.
  - `h2` (`np.ndarray`): kuadrat momentum sudut spesifik $h^2$ tiap sinar `(M,)`.
  - `rs` (`float`): radius Schwarzschild.
* **Return:** vektor percepatan `(M, 3)`.
* **Rumus:**
  $$\mathbf{a}(\mathbf{r}) = -\frac{3}{2} r_s h^2 \frac{\mathbf{r}}{\|\mathbf{r}\|^5}$$
  Bentuk 3D ini menghasilkan lintasan identik dengan persamaan Binet $d^2u/d\varphi^2 + u = \frac{3}{2} r_s u^2$, termasuk *photon sphere* tepat pada $r = 1.5\,r_s$ dan sudut belok medan lemah $\Delta\theta = 4GM / (c^2 b)$.

#### `rk4_step(pos, vel, h2, rs, dt)`
* **Tujuan:** Memajukan posisi dan kecepatan sinar melengkung sejauh satu langkah waktu/parameter afin `dt` dengan metode **Runge-Kutta orde 4 (RK4)**.
* **Parameter:** `pos`, `vel` (`(M, 3)`), `h2` (`(M,)`), `rs` (`float`), dan `dt` (`(M,)` langkah adaptif per sinar).
* **Return:** `(pos_next, vel_next)` berbentuk `(M, 3)`.
* **Alasan:** RK4 memiliki galat lokal $O(\Delta t^5)$, jauh lebih stabil daripada Euler di sekitar *photon sphere* tempat kelengkungan berubah drastis.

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

#### `shade_accretion_disk(hit_pos, ray_dir, rs, r_in, r_out, spin_time=0.0)`
* **Tujuan:** Menghitung emisi warna HDR dan opasitas piringan akresi dengan efek relativistik (inspirasi Bruneton 2020).
* **Parameter:**
  - `hit_pos` (`(K, 3)`): titik potong pada bidang $y = 0$.
  - `ray_dir` (`(K, 3)`): arah sinar datang dari kamera (mundur).
  - `rs`, `r_in`, `r_out`: parameter geometri black hole dan disk.
  - `spin_time` (`float`): fase rotasi opsional untuk pola filamen spiral.
* **Return:** tuple `(emission_rgb, opacity)` untuk *front-to-back alpha compositing*.
* **Rumus Fisika:**
  - Kecepatan orbit lokal Keplerian: $v_{\text{loc}} = \sqrt{\frac{r_s}{2(r - r_s)}}$
  - Pergeseran frekuensi gabungan (*gravitational redshift* + *Doppler beaming*):
    $$g = \frac{\sqrt{1 - 1.5\,r_s / r}}{1 + v_{\text{loc}} (\hat{\mathbf{v}}_{\text{orb}} \cdot \hat{\mathbf{d}}_{\text{ray}})}$$
  - Temperatur teramati $T_{\text{obs}} = g \cdot T_{\text{emit}}(r)$ dengan $T_{\text{emit}}(r) = 7200\,(r_{\text{in}}/r)^{0.75}\text{ K}$ dan penguatan kecerahan $\propto g^{3.2}$. Sisi piringan yang berputar menuju kamera tampak terang kebiruan (*blueshift*), sedangkan sisi yang menjauh tampak lebih redup dan kemerahan (*redshift*).

#### `shade_planet(hit_pos, ray_dir, planet, rs)`
* **Tujuan:** Melakukan *shading* 3D pada permukaan *sphere planet*.
* **Parameter:** titik tabrak `hit_pos`, arah sinar `ray_dir`, objek `planet`, dan `rs`.
* **Return:** warna Linear RGB `(K, 3)`.
* **Komponen Shading:**
  1. Normal permukaan analitik $\hat{\mathbf{n}} = (\mathbf{p}_{\text{hit}} - \mathbf{c}_p)/R_p$.
  2. Tekstur prosedural berbasis bujur/lintang (samudra biru, daratan hijau/gurun, es kutub, dan awan putih).
  3. Pencahayaan **Lambertian diffuse** + **Blinn-Phong specular** (terutama pantulan pada samudra) yang disinari dari pusat piringan akresi hangat, ditambah sedikit *ambient* dingin agar sisi gelap tetap terlihat bentuknya.
  4. **Fresnel atmospheric rim glow** (pendar biru tipis pada sudut pandang miring di tepi planet).
  5. Faktor *gravitational redshift* halus $\sqrt{1 - r_s / r}$.

#### `tone_map_aces(hdr_rgb)`
* **Tujuan:** Memetakan warna Linear HDR (yang nilainya bisa jauh di atas `1.0` akibat *Doppler beaming*) ke rentang tampilan `[0, 255]` (`uint8`) secara sinematik.
* **Detail Implementasi:** Menerapkan kurva *ACES Filmic* $\frac{x(2.51x + 0.03)}{x(2.43x + 0.59) + 0.14}$ diikuti koreksi gamma Linear → sRGB (`** (1/2.2)`).

---

### Orkestrator Utama

#### `render_scene_3d(skybox_mipmaps, lut, width, height, cam_pos, cam_target=None, fov_deg=55.0, rs=1.0, planet=None, show_disk=True, use_lut_aa=True, max_steps=120, disk_spin_time=0.0)`
* **Tujuan:** Menyatukan seluruh pipeline hybrid Gröller + Bruneton menjadi satu gambar akhir `PIL.Image`.
* **Tahapan Eksekusi:**
  1. **Bangkitkan sinar & bounding sphere:** Menghitung $R_{\text{escape}}$ yang melingkupi piringan akresi dan planet 3D, serta mengambil *initial Jacobian* dari LUT Bruneton.
  2. **Early Bypass (Step 0):** Sinar di luar $R_{\text{escape}}$ yang bergerak menjauh atau memenuhi ketidaksetaraan Schwarzschild $h^2 > R_{\text{escape}}^2 / (1 - r_s / R_{\text{escape}})$ dipastikan tidak akan pernah mencapai planet, disk, maupun black hole — sehingga langsung dilewatkan ke tahap LUT tanpa integrasi RK4.
  3. **Active-Ray Compaction + Loop RK4:** Hanya sinar aktif yang diintegrasikan dengan langkah adaptif (sangat rapat dekat *photon sphere* dan planet, lebih longgar di jarak jauh). Di setiap segmen:
     - Menguji interseksi planet dan disk; jika keduanya kena di segmen yang sama, dibandingkan `t_disk < t_planet` agar oklusi planet akurat.
     - Mengakumulasi warna disk secara *semi-transparent alpha compositing* (`accum_rgb += transmittance * emission`) sehingga sinar bisa menembus beberapa lapisan piringan (sisi depan + sisi lensed atas/bawah + *photon ring*).
     - Menghentikan sinar yang menabrak planet, terserap *event horizon* ($r \le 1.03\,r_s$), memiliki transmitansi $< 1.5\%$, atau lolos keluar $R_{\text{escape}}$.
  4. **Far-Field LUT Completion & Skybox Sampling:** Untuk sinar yang lolos, kecepatan ODE dikonversi kembali ke arah ortonormal pengamat statis, sisa pembelokan diambil dari `lookup_deflection_lut`, lalu arah akhir di tak hingga disampling pada skybox menggunakan `sample_skybox_mipmapped` dengan *beam stretch* gabungan (Jacobian LUT + divergensi piksel layar).
  5. **Tone Mapping:** Mengonversi buffer HDR ke `PIL.Image` RGB melalui `tone_map_aces`.

---

## 2. `impl.py` — Aplikasi Interaktif Pygame

#### `convert_to_surface(image, target_size=None)`
* **Tujuan:** Mengonversi hasil render `PIL.Image` menjadi `pygame.Surface` siap tampil di layar.
* **Detail:** Jika `target_size` berbeda dari ukuran gambar (misalnya saat mode *preview* cepat `200 × 116` diperbesar ke viewport `720 × 420`), fungsi melakukan *resize* bilinear secara otomatis.

#### `draw_slider(screen, font, x, y, slider_width, label, value, min_value, max_value, fmt=".2f")`
* **Tujuan:** Menggambar komponen slider linier (label nilai, track abu-abu, bar progres biru, dan *handle* lingkaran) pada panel kontrol kanan.

#### `slider_value_linear(mouse_x, x, slider_width, min_value, max_value)`
* **Tujuan:** Memetakan koordinat kursor mouse `mouse_x` menjadi nilai float ter-*clamp* pada rentang `[min_value, max_value]`.

#### `draw_button(screen, font, rect, text, active=False)`
* **Tujuan:** Menggambar tombol klik dengan sudut membulat (*rounded rect*) dan warna sorotan biru ketika berstatus `active=True`.

#### `main()`
* **Tujuan:** Menjalankan aplikasi interaktif 3D Pygame.
* **Alur Kerja:**
  - Memuat daftar skybox (`starfield_loop_2.jpg`, `porygon.jpg`) menjadi mipmap dan memanggil `build_deflection_lut()` satu kali di awal.
  - Mengelola interaksi pengguna: *drag* di viewport untuk orbit kamera (`yaw`, `pitch`), *scroll mouse* untuk zoom (`cam_dist`), tiga slider (`Radius Rs`, `Cam Distance`, `Planet Orbit`), dan empat tombol (*Next Sky*, *Accretion Disk*, *3D Planet*, *Bruneton LUT AA*).
  - Menerapkan strategi **dua resolusi**: saat pengguna masih menggeser slider atau mengorbit kamera, render dilakukan pada resolusi preview `200 × 116` (`max_steps=80`) agar tetap responsif; begitu tombol mouse dilepas, otomatis merender ulang resolusi penuh `720 × 420` (`max_steps=125`).

---

## 3. `parse.py` — CLI Renderer

#### `valid_rs(value)`
* **Tujuan:** Validator `argparse` untuk memastikan nilai `--rs` berada di rentang aman `[0.2, 3.0]`.

#### `valid_distance(value)`
* **Tujuan:** Validator `argparse` untuk memastikan jarak kamera `--distance` berada di rentang aman `[5.0, 50.0]`.

#### `parse_arguments()`
* **Tujuan:** Mendefinisikan seluruh argumen baris perintah (`--bg`, `--out`, `--width`, `--height`, `--rs`, `--distance`, `--yaw`, `--pitch`, `--fov`, `--planet-angle`, `--planet-radius`, `--no-planet`, `--no-disk`, `--no-aa`).

#### `main()`
* **Tujuan:** Menjalankan rendering *headless* dari terminal tanpa mengimpor Pygame: memuat skybox, membangun mipmap & LUT, merender scene 3D melalui `render_scene_3d` (`max_steps=140`), mencetak durasi prekomputasi serta render, lalu menyimpan hasilnya ke `--out`.
