// ============================================================
//  KODE ESP32-CAM - Sistem IoT Deteksi Kebocoran Gas & Kebakaran
//  Tugas: HTTP Web Server dengan fitur:
//         1. /          -> Halaman utama + link ke stream & foto
//         2. /ambil_foto -> Ambil satu foto (dipanggil ESP32 Utama)
//         3. /stream    -> Live streaming MJPEG (buka di browser)
//
//  Library yang Dibutuhkan:
//  - Sudah built-in di ESP32 Arduino Core (esp_camera, WebServer)
//
//  Board: AI Thinker ESP32-CAM
//  PENTING: Saat upload, GPIO0 harus terhubung ke GND via MB Shield.
//           Setelah upload selesai, lepas koneksi GPIO0-GND lalu reset.
// ============================================================

#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <dataset_api_inferencing.h>             // Model Edge Impulse (deteksi api / normal)
#include "img_converters.h"                       // fmt2rgb888(), fmt2jpg()
#include "edge-impulse-sdk/dsp/image/image.hpp"   // resize_image()
#include "mbedtls/base64.h"                        // untuk halaman /debug_ai
#include "freertos/FreeRTOS.h"                     // task & mutex (inferensi di core 0)
#include "freertos/task.h"
#include "freertos/semphr.h"

// ------------------------------------------------------------
//  !! BAGIAN KONFIGURASI - SESUAIKAN DENGAN MILIK ANDA !!
// ------------------------------------------------------------

// --- Konfigurasi WiFi ---
// Harus sama persis dengan WiFi yang digunakan ESP32 Utama
#define WIFI_SSID       "y" // <-- Ganti dengan SSID WiFi Anda
#define WIFI_PASSWORD   "Mahendra"  // <-- Ganti dengan Password WiFi Anda

// --- Konfigurasi Mode Daya --
// HEMAT_PERMANEN = true  -> SELALU hemat daya (CPU 80MHz + WiFi modem sleep),
//                           walaupun sedang streaming. Device tetap NYALA 24/7
//                           & server selalu aktif; TIDAK perlu ada yang streaming.
//                           Konsekuensi: FPS stream lebih rendah / agak patah.
//                = false -> otomatis: hemat saat idle, daya penuh saat streaming.
#define HEMAT_PERMANEN      false

// Turunkan daya pancar WiFi agar lebih hemat (opsional).
// HATI-HATI: makin rendah = makin hemat TAPI jangkauan makin pendek.
// Set false kalau WiFi sering putus. Level: WIFI_POWER_19_5dBm (max) s/d WIFI_POWER_2dBm (min).
#define TURUNKAN_TX_POWER   false
#define TX_POWER_LEVEL      WIFI_POWER_13dBm

// --- Komunikasi ke devkit ---
// Hasil deteksi api TIDAK lagi lewat MQTT/internet. Devkit cukup poll endpoint
// HTTP lokal /fire (lihat handleFire) lewat WiFi yang sama -> tanpa broker,
// tanpa DNS, tanpa internet. Lebih andal & menghilangkan DNS-blocking di stream.
#define MDNS_HOST           "bombe-cam"                    // -> http://bombe-cam.local/

// --- Konfigurasi Deteksi Api (Edge Impulse) ---
// AMBANG_KEBAKARAN: confidence minimum kelas "kebakaran" agar dianggap BAHAYA.
//   Naikkan (mis. 0.90) kalau sering salah alarm; turunkan kalau api lolos tak terdeteksi.
#define AMBANG_KEBAKARAN    0.80f
#define INFER_INTERVAL_MS   3000                           // jalankan deteksi tiap 3 detik

// ------------------------------------------------------------
//  AKHIR BAGIAN KONFIGURASI
// ------------------------------------------------------------


// --- Pin Mapping Kamera AI-Thinker (JANGAN DIUBAH) ---
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// --- Web Server port 80 untuk /ambil_foto dan / ---
WebServer server(80);

// --- WiFiServer port 81 khusus untuk /stream (MJPEG) ---
// Stream butuh koneksi persistent, tidak bisa pakai WebServer biasa
WiFiServer streamServer(81);

// --- Counter foto ---
int nomorFoto = 0;

// --- Flag: sedang ada client streaming atau tidak ---
bool sedangStreaming = false;

// --- Client streaming aktif (global, dilayani non-blocking dari loop) ---
WiFiClient streamClient;

// --- FPS streaming (dihitung di layaniStream, ditampilkan via /status) ---
volatile float fpsSekarang = 0.0;
uint32_t streamFrameCount   = 0;
uint32_t streamFpsTimer     = 0;

// --- Status mode daya: true = mode hemat (idle), false = daya penuh ---
bool modeHemat = false;

// --- Edge Impulse: buffer RGB888 (dialokasi sekali di PSRAM) + hasil deteksi ---
#define EI_BUF_SIZE   (640UL * 480UL * 3UL)   // cukup untuk frame VGA
#define JPG_TMP_SIZE  (100UL * 1024UL)        // salinan JPEG sementara

static uint8_t *eiRgbBuf   = nullptr;   // buffer inferensi (dipakai task core 0)
static uint8_t *eiDebugBuf = nullptr;   // buffer khusus /debug_ai (core 1, terpisah)
static uint8_t *jpgTmp     = nullptr;   // salinan JPEG agar kunci kamera sebentar saja

// Hasil deteksi: ditulis task (core 0), dibaca /fire & /debug_ai (core 1) -> volatile
volatile bool  apiTerdeteksi = false;   // true = kelas "api" di atas ambang
volatile float confidenceApi = 0.0f;    // confidence kelas "api"

// Mutex kamera: stream (core 1) & inferensi (core 0) tidak boleh akses kamera bersamaan
SemaphoreHandle_t camMutex = nullptr;

// Forward declaration (dipakai handleDebugAi yang letaknya di atas definisinya)
static int eiGetData(size_t offset, size_t length, float *out_ptr);


// ============================================================
//  FUNGSI: Inisialisasi Kamera
// ============================================================
bool inisialisasiKamera() {
  camera_config_t config;
  config.ledc_channel  = LEDC_CHANNEL_0;
  config.ledc_timer    = LEDC_TIMER_0;
  config.pin_d0        = Y2_GPIO_NUM;
  config.pin_d1        = Y3_GPIO_NUM;
  config.pin_d2        = Y4_GPIO_NUM;
  config.pin_d3        = Y5_GPIO_NUM;
  config.pin_d4        = Y6_GPIO_NUM;
  config.pin_d5        = Y7_GPIO_NUM;
  config.pin_d6        = Y8_GPIO_NUM;
  config.pin_d7        = Y9_GPIO_NUM;
  config.pin_xclk      = XCLK_GPIO_NUM;
  config.pin_pclk      = PCLK_GPIO_NUM;
  config.pin_vsync     = VSYNC_GPIO_NUM;
  config.pin_href      = HREF_GPIO_NUM;
  config.pin_sccb_sda  = SIOD_GPIO_NUM;
  config.pin_sccb_scl  = SIOC_GPIO_NUM;
  config.pin_pwdn      = PWDN_GPIO_NUM;
  config.pin_reset     = RESET_GPIO_NUM;
  config.xclk_freq_hz  = 20000000;
  config.pixel_format  = PIXFORMAT_JPEG;

  // PENTING untuk stream lancar: selalu ambil frame TERBARU, buang yang basi.
  // Tanpa ini frame menumpuk -> stream makin lag lalu freeze.
  config.grab_mode = CAMERA_GRAB_LATEST;

  // Untuk streaming, gunakan resolusi lebih kecil agar frame rate lebih lancar
  if (psramFound()) {
    config.frame_size   = FRAMESIZE_VGA;  // 640x480 - cukup untuk streaming
    config.jpeg_quality = 12;
    config.fb_count     = 2;              // butuh >=2 agar GRAB_LATEST efektif
    Serial.println("[KAMERA] PSRAM ditemukan. Resolusi: VGA (640x480)");
  } else {
    config.frame_size   = FRAMESIZE_QVGA; // 320x240 - fallback tanpa PSRAM
    config.jpeg_quality = 15;
    config.fb_count     = 1;
    Serial.println("[KAMERA] Tanpa PSRAM. Resolusi: QVGA (320x240)");
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[KAMERA] GAGAL inisialisasi. Error: 0x%x\n", err);
    return false;
  }

  Serial.println("[KAMERA] Berhasil diinisialisasi.");
  return true;
}


// ============================================================
//  HANDLER: Route GET / (Halaman Utama)
// ============================================================
void handleRoot() {
  String ip = WiFi.localIP().toString();
  String html = "<!DOCTYPE html><html><head>";
  html += "<meta charset='UTF-8'>";
  html += "<meta name='viewport' content='width=device-width, initial-scale=1'>";
  html += "<title>ESP32-CAM Monitor</title>";
  html += "<style>";
  html += "body{font-family:sans-serif;padding:16px;background:#111;color:#eee;}";
  html += "h2{color:#4fc3f7;margin:0 0 10px;}h3{color:#4fc3f7;}a{color:#81d4fa;}";
  html += "img{max-width:100%;border:2px solid #333;border-radius:6px;}";
  html += ".grid{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0;}";
  html += ".card{background:#1c1c1c;border:1px solid #333;border-radius:8px;padding:8px 12px;min-width:86px;}";
  html += ".card .v{font-size:19px;font-weight:bold;color:#4fc3f7;}";
  html += ".card .l{font-size:10px;color:#aaa;text-transform:uppercase;}";
  html += ".btn{display:inline-block;background:#4fc3f7;color:#111;padding:10px 18px;border-radius:6px;text-decoration:none;font-weight:bold;}";
  html += "</style></head><body>";
  html += "<h2>ESP32-CAM - Gas &amp; Fire Monitor</h2>";
  html += "<p>IP: <b>" + ip + "</b></p>";

  // Panel status real-time (diisi oleh JavaScript dari endpoint /status)
  html += "<div class='grid'>";
  html += "<div class='card'><div class='v' id='sig'>-</div><div class='l'>Sinyal dBm</div></div>";
  html += "<div class='card'><div class='v' id='qual'>-</div><div class='l'>Kualitas</div></div>";
  html += "<div class='card'><div class='v' id='lat'>-</div><div class='l'>Latency ms</div></div>";
  html += "<div class='card'><div class='v' id='fps'>-</div><div class='l'>FPS Stream</div></div>";
  html += "<div class='card'><div class='v' id='cpu'>-</div><div class='l'>CPU MHz</div></div>";
  html += "<div class='card'><div class='v' id='heap'>-</div><div class='l'>RAM Bebas KB</div></div>";
  html += "<div class='card'><div class='v' id='mode'>-</div><div class='l'>Mode Daya</div></div>";
  html += "<div class='card'><div class='v' id='up'>-</div><div class='l'>Uptime s</div></div>";
  html += "</div>";

  html += "<h3>Live Stream</h3>";
  html += "<img id='stream' src='http://" + ip + ":81/stream' />";

  html += "<h3>Ambil &amp; Simpan Foto</h3>";
  html += "<p>Capture foto resolusi tinggi (SVGA) lalu file otomatis ter-download ke perangkat ini.</p>";
  html += "<p><a class='btn' href='/ambil_foto'>&#128247; Ambil &amp; Simpan Foto</a></p>";

  // JavaScript: poll /status tiap 1.5 dtk + ukur latency (round-trip ke ESP32 via hotspot)
  html += "<script>";
  html += "function q(t){if(t>=-60)return 'Bagus';if(t>=-70)return 'Cukup';if(t>=-80)return 'Lemah';return 'Buruk';}";
  html += "function upd(){var t0=performance.now();";
  html += "fetch('/status').then(function(r){return r.json();}).then(function(d){";
  html += "var lat=Math.round(performance.now()-t0);";
  html += "document.getElementById('sig').textContent=d.rssi;";
  html += "document.getElementById('qual').textContent=q(d.rssi);";
  html += "document.getElementById('lat').textContent=lat;";
  html += "document.getElementById('fps').textContent=d.fps;";
  html += "document.getElementById('cpu').textContent=d.cpu;";
  html += "document.getElementById('heap').textContent=Math.round(d.heap/1024);";
  html += "document.getElementById('mode').textContent=d.hemat?'Hemat':'Penuh';";
  html += "document.getElementById('up').textContent=d.uptime;";
  html += "}).catch(function(e){document.getElementById('lat').textContent='X';});}";
  html += "setInterval(upd,1500);upd();";
  html += "</script>";

  html += "</body></html>";
  server.send(200, "text/html", html);
}


// ============================================================
//  HANDLER: Route GET /ambil_foto
//  Dipanggil oleh ESP32 Utama saat kondisi bahaya
// ============================================================
void handleAmbilFoto() {
  Serial.println("\n[SERVER] Request masuk: /ambil_foto");

  // Kunci kamera selama proses ini (sensor di-SVGA-kan), supaya task inferensi
  // tidak ikut mengambil frame SVGA yang ukurannya melebihi buffer-nya.
  if (camMutex) xSemaphoreTake(camMutex, portMAX_DELAY);

  // Naikkan resolusi sensor ke SVGA untuk hasil foto lebih tajam
  sensor_t *s = esp_camera_sensor_get();
  if (s) {
    s->set_framesize(s, FRAMESIZE_SVGA);
    // Buang 1 frame: buffer lama masih beresolusi stream (VGA) -> jangan dipakai.
    // Ini memastikan foto benar-benar hasil capture baru, bukan frame stream basi.
    camera_fb_t *buang = esp_camera_fb_get();
    if (buang) esp_camera_fb_return(buang);
  }

  camera_fb_t *fb = esp_camera_fb_get();

  if (!fb) {
    if (s) s->set_framesize(s, psramFound() ? FRAMESIZE_VGA : FRAMESIZE_QVGA);
    if (camMutex) xSemaphoreGive(camMutex);
    Serial.println("[KAMERA] GAGAL mengambil frame!");
    server.send(500, "text/plain", "GAGAL: Kamera tidak bisa mengambil foto.");
    return;
  }

  nomorFoto++;
  Serial.print("[KAMERA] Foto ke-");
  Serial.print(nomorFoto);
  Serial.print(" berhasil diambil! Ukuran: ");
  Serial.print(fb->len);
  Serial.println(" bytes");

  // "attachment" -> browser otomatis men-download & menyimpan file (bukan inline)
  char headerDisp[64];
  snprintf(headerDisp, sizeof(headerDisp), "attachment; filename=foto_%d.jpg", nomorFoto);
  server.sendHeader("Content-Disposition", headerDisp);
  server.send_P(200, "image/jpeg", (const char *)fb->buf, fb->len);

  esp_camera_fb_return(fb);

  // Kembalikan resolusi ke VGA untuk streaming
  if (s) {
    s->set_framesize(s, psramFound() ? FRAMESIZE_VGA : FRAMESIZE_QVGA);
  }
  if (camMutex) xSemaphoreGive(camMutex);

  Serial.println("[SERVER] Foto berhasil dikirim.");
}


// ============================================================
//  HANDLER: Route tidak ditemukan (404)
// ============================================================
void handleNotFound() {
  server.send(404, "text/plain", "Route tidak ditemukan. Gunakan / atau /ambil_foto");
}


// ============================================================
//  HANDLER: /status -> JSON status sistem (untuk panel di halaman utama)
//  Berisi: RSSI (sinyal), FPS stream, CPU, RAM, uptime, mode daya, dll.
// ============================================================
void handleStatus() {
  String json = "{";
  json += "\"rssi\":"    + String(WiFi.RSSI());
  json += ",\"fps\":"    + String(fpsSekarang, 1);
  json += ",\"cpu\":"    + String(getCpuFrequencyMhz());
  json += ",\"heap\":"   + String(ESP.getFreeHeap());
  json += ",\"uptime\":" + String(millis() / 1000);
  json += ",\"foto\":"   + String(nomorFoto);
  json += ",\"streaming\":" + String(sedangStreaming ? "true" : "false");
  json += ",\"hemat\":"  + String(modeHemat ? "true" : "false");
  json += ",\"gateway\":\"" + WiFi.gatewayIP().toString() + "\"";
  json += "}";
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.send(200, "application/json", json);
}


// ============================================================
//  HANDLER: /ping -> balasan super ringan untuk ukur latency dari browser
// ============================================================
void handlePing() {
  server.send(200, "text/plain", "ok");
}


// ============================================================
//  HANDLER: /debug_ai -> tampilkan gambar 96x96 PERSIS yang dilihat model
//  Buka di browser: http://<ip-cam>/debug_ai  (refresh untuk frame baru)
//  Tujuan: pastikan api terlihat jelas & warna benar (oranye, bukan biru).
// ============================================================
void handleDebugAi() {
  if (!eiDebugBuf) { server.send(500, "text/plain", "Buffer debug null"); return; }

  // Ambil frame ke buffer TERPISAH (eiDebugBuf), kunci kamera sebentar.
  // CATATAN: tidak menjalankan run_classifier di sini (biar ringan & cepat);
  //          skor diambil dari hasil TERBARU task inferensi (core 0).
  uint32_t w = 0, h = 0; bool ok = false;
  if (camMutex) xSemaphoreTake(camMutex, portMAX_DELAY);
  camera_fb_t *fb = esp_camera_fb_get();
  if (fb) {
    w = fb->width; h = fb->height;
    if ((uint32_t)w * h * 3UL <= EI_BUF_SIZE)
      ok = fmt2rgb888(fb->buf, fb->len, PIXFORMAT_JPEG, eiDebugBuf);
    esp_camera_fb_return(fb);
  }
  if (camMutex) xSemaphoreGive(camMutex);
  if (!ok) { server.send(500, "text/plain", "Ambil/decode frame gagal"); return; }

  // Resize ke 96x96 (SQUASH) -> persis seperti yang dikonsumsi model
  ei::image::processing::resize_image(
      eiDebugBuf, w, h, eiDebugBuf,
      EI_CLASSIFIER_INPUT_WIDTH, EI_CLASSIFIER_INPUT_HEIGHT, 3);

  float cKebakaran = confidenceApi;            // hasil terbaru dari task (core 0)
  float cNormal    = 1.0f - confidenceApi;     // perkiraan (2 kelas softmax)

  // fmt2rgb888 sudah RGB -> langsung di-encode (jangan ditukar, nanti warna kebalik)
  uint8_t *jpg = nullptr; size_t jpgLen = 0;
  bool je = fmt2jpg(eiDebugBuf, EI_CLASSIFIER_INPUT_WIDTH * EI_CLASSIFIER_INPUT_HEIGHT * 3,
                    EI_CLASSIFIER_INPUT_WIDTH, EI_CLASSIFIER_INPUT_HEIGHT,
                    PIXFORMAT_RGB888, 90, &jpg, &jpgLen);
  if (!je) { server.send(500, "text/plain", "Encode JPG gagal"); return; }

  // Encode JPEG -> base64 untuk ditanam di HTML (image data URI)
  size_t b64Len = 0;
  mbedtls_base64_encode(NULL, 0, &b64Len, jpg, jpgLen);   // hitung kebutuhan ukuran
  char *b64 = (char *)malloc(b64Len + 1);
  if (!b64) { free(jpg); server.send(500, "text/plain", "OOM base64"); return; }
  mbedtls_base64_encode((unsigned char *)b64, b64Len + 1, &b64Len, jpg, jpgLen);
  b64[b64Len] = '\0';
  free(jpg);

  bool api = (cKebakaran >= AMBANG_KEBAKARAN);
  String html = "<!DOCTYPE html><html><head><meta charset='UTF-8'>";
  html += "<meta name='viewport' content='width=device-width,initial-scale=1'>";
  html += "<meta http-equiv='refresh' content='2'>";   // auto-refresh tiap 2 dtk
  html += "<title>Debug AI</title></head>";
  html += "<body style='font-family:sans-serif;background:#111;color:#eee;text-align:center;padding:12px'>";
  html += "<h2>Yang DILIHAT model (96x96)</h2>";
  html += "<img style='width:288px;height:288px;image-rendering:pixelated;border:2px solid #444' ";
  html += "src='data:image/jpeg;base64,";
  html += b64;
  html += "'>";
  html += "<h3 style='color:";
  html += api ? "#ff5252" : "#4fc3f7";
  html += "'>api: " + String(cKebakaran, 3) + "<br>normal: ~" + String(cNormal, 3) + "</h3>";
  html += "<p style='color:#888'>Skor = hasil deteksi TERBARU (background, diperbarui tiap " + String(INFER_INTERVAL_MS/1000) + " dtk).<br>Auto-refresh 2 dtk. Arahkan api ke kamera.</p>";
  html += "</body></html>";
  free(b64);

  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.send(200, "text/html", html);
}


// ============================================================
//  FUNGSI: Manajemen Daya
//  - HEMAT_PERMANEN = true : selalu CPU 80MHz + modem sleep (device tetap 24/7)
//  - HEMAT_PERMANEN = false: hemat saat idle, daya penuh saat streaming
//  Catatan: 80MHz adalah frekuensi minimum yang masih aman untuk WiFi.
//           XCLK kamera (20MHz) tidak terpengaruh karena bersumber dari APB.
// ============================================================
void aktifkanDayaPenuh() {
#if HEMAT_PERMANEN
  return;                            // mode hemat permanen: jangan pernah naik daya
#else
  if (!modeHemat) return;            // sudah daya penuh
  setCpuFrequencyMhz(160);           // 160MHz: cukup untuk VGA stream, spike arus lebih kecil dari 240
  WiFi.setSleep(false);
  modeHemat = false;
  Serial.println("[DAYA] Mode DAYA PENUH (160MHz, WiFi full).");
#endif
}

void aktifkanHematDaya() {
  if (modeHemat) return;             // sudah hemat
  setCpuFrequencyMhz(80);
  WiFi.setSleep(false);              // JANGAN modem sleep: bikin hotspot iPhone nendang ESP & write lambat.
                                     // Hemat daya cukup dari CPU 80MHz saja; WiFi tetap full agar koneksi stabil.
  modeHemat = true;
  Serial.println("[DAYA] Mode HEMAT DAYA (80MHz, WiFi full).");
}


// ============================================================
//  FUNGSI STREAM (NON-BLOCKING) di port 81
//  Dipecah 3 bagian supaya loop() tetap melayani port 80 (status/foto)
//  walaupun sedang streaming.
// ============================================================

// Hentikan & bersihkan stream yang sedang berjalan
void hentikanStream() {
  streamClient.stop();
  sedangStreaming = false;
  fpsSekarang = 0.0;
  aktifkanHematDaya();               // balik hemat daya saat tidak ada penonton
  Serial.println("[STREAM] Client streaming terputus.");
}

// Mulai stream baru: simpan client + kirim header MJPEG sekali di awal
void mulaiStream(WiFiClient client) {
  streamClient = client;
  streamClient.setTimeout(2);        // write tidak boleh nge-block selamanya
  sedangStreaming = true;
  aktifkanDayaPenuh();               // streaming butuh daya penuh

  streamClient.print("HTTP/1.1 200 OK\r\n");
  streamClient.print("Content-Type: multipart/x-mixed-replace; boundary=frame\r\n");
  streamClient.print("Access-Control-Allow-Origin: *\r\n");
  streamClient.print("Cache-Control: no-cache\r\n");
  streamClient.print("Connection: keep-alive\r\n");
  streamClient.print("\r\n");

  streamFrameCount = 0;
  streamFpsTimer = millis();
  Serial.println("[STREAM] Client streaming terhubung.");
}

// Kirim SATU frame per pemanggilan (dipanggil tiap iterasi loop)
void layaniStream() {
  if (!sedangStreaming) return;
  if (!streamClient.connected()) { hentikanStream(); return; }

  if (camMutex && xSemaphoreTake(camMutex, pdMS_TO_TICKS(2000)) != pdTRUE) return;
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    if (camMutex) xSemaphoreGive(camMutex);
    Serial.println("[STREAM] Gagal ambil frame."); hentikanStream(); return;
  }

  char partHeader[80];
  int hlen = snprintf(partHeader, sizeof(partHeader),
                      "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n",
                      fb->len);

  bool ok = (streamClient.write((const uint8_t *)partHeader, hlen) == (size_t)hlen);
  if (ok) ok = (streamClient.write(fb->buf, fb->len) == fb->len);
  if (ok) streamClient.print("\r\n");

  esp_camera_fb_return(fb);          // WAJIB: kembalikan buffer secepatnya
  if (camMutex) xSemaphoreGive(camMutex);

  if (!ok) { Serial.println("[STREAM] Write gagal."); hentikanStream(); return; }

  // --- Hitung FPS tiap 1 detik ---
  streamFrameCount++;
  uint32_t now = millis();
  if (now - streamFpsTimer >= 1000) {
    fpsSekarang = streamFrameCount * 1000.0 / (now - streamFpsTimer);
    Serial.printf("[STREAM] FPS: %.1f | RSSI: %d dBm\n", fpsSekarang, WiFi.RSSI());
    streamFrameCount = 0;
    streamFpsTimer = now;
  }
}


// ============================================================
//  DETEKSI API (Edge Impulse) -> hasil disajikan via HTTP /fire
// ============================================================

// Callback data untuk Edge Impulse: ubah buffer RGB888 96x96 -> 1 float per piksel.
// fmt2rgb888 di core ini sudah menghasilkan urutan RGB -> JANGAN ditukar
// (kalau ditukar, Merah<->Biru kebalik: api oranye jadi biru -> model meleset).
static int eiGetData(size_t offset, size_t length, float *out_ptr) {
  size_t pixel_ix = offset * 3;
  size_t out_ix   = 0;
  while (length != 0) {
    out_ptr[out_ix] = (eiRgbBuf[pixel_ix]     << 16)   // R
                    + (eiRgbBuf[pixel_ix + 1] << 8)     // G
                    +  eiRgbBuf[pixel_ix + 2];          // B
    out_ix++;
    pixel_ix += 3;
    length--;
  }
  return 0;
}

// Ambil 1 frame -> decode JPEG ke RGB -> resize 96x96 -> klasifikasi.
// Mengisi apiTerdeteksi & confidenceApi. Dipanggil dari TASK core 0 (background),
// jadi run_classifier yang ~1.8 dtk TIDAK memblok loop utama (stream/web) di core 1.
bool jalankanInferensi() {
  if (!eiRgbBuf || !jpgTmp || !camMutex) return false;

  // --- Ambil frame: KUNCI kamera SEBENTAR saja (salin JPEG), lalu lepas ---
  uint32_t srcW = 0, srcH = 0; size_t jlen = 0;
  if (xSemaphoreTake(camMutex, pdMS_TO_TICKS(2000)) != pdTRUE) return false;
  camera_fb_t *fb = esp_camera_fb_get();
  if (fb) {
    srcW = fb->width; srcH = fb->height;
    if (fb->len <= JPG_TMP_SIZE && (uint32_t)srcW * srcH * 3UL <= EI_BUF_SIZE) {
      memcpy(jpgTmp, fb->buf, fb->len);
      jlen = fb->len;
    }
    esp_camera_fb_return(fb);
  }
  xSemaphoreGive(camMutex);
  if (jlen == 0) return false;               // frame gagal / kebesaran (mis. SVGA) -> lewati

  // --- Decode + resize + klasifikasi (TANPA kamera, di LUAR kunci) ---
  if (!fmt2rgb888(jpgTmp, jlen, PIXFORMAT_JPEG, eiRgbBuf)) return false;
  // SQUASH resize agar SAMA dengan EI_CLASSIFIER_RESIZE_SQUASH saat training.
  ei::image::processing::resize_image(
      eiRgbBuf, srcW, srcH,
      eiRgbBuf, EI_CLASSIFIER_INPUT_WIDTH, EI_CLASSIFIER_INPUT_HEIGHT, 3);

  ei::signal_t signal;
  signal.total_length = EI_CLASSIFIER_INPUT_WIDTH * EI_CLASSIFIER_INPUT_HEIGHT;
  signal.get_data     = &eiGetData;

  ei_impulse_result_t result = { 0 };
  EI_IMPULSE_ERROR err = run_classifier(&signal, &result, false);
  if (err != EI_IMPULSE_OK) { Serial.printf("[AI] run_classifier err=%d\n", err); return false; }

  // Index 0 = "api", 1 = "normal" (lihat model_variables.h)
  confidenceApi = result.classification[0].value;
  apiTerdeteksi = (confidenceApi >= AMBANG_KEBAKARAN);

  Serial.printf("[AI] api=%.2f normal=%.2f -> %s (%dms)\n",
                result.classification[0].value, result.classification[1].value,
                apiTerdeteksi ? "BAHAYA(API)" : "aman",
                result.timing.dsp + result.timing.classification);
  return true;
}

// Task inferensi di CORE 0 (background). Loop utama (core 1) tetap lancar untuk stream/web.
void tugasInferensi(void *param) {
  for (;;) {
    jalankanInferensi();
    vTaskDelay(pdMS_TO_TICKS(INFER_INTERVAL_MS));
  }
}

// ============================================================
//  HANDLER: /fire -> JSON status deteksi api untuk devkit (HTTP lokal)
//  Devkit poll endpoint ini tiap loop (~1 dtk) lewat WiFi yang sama.
//  Ringan: cuma menyajikan hasil TERBARU dari task inferensi (core 0),
//  tidak menjalankan kamera/inferensi -> tidak mengganggu stream.
// ============================================================
void handleFire() {
  char json[96];
  snprintf(json, sizeof(json),
           "{\"fire_detected\":%s,\"fire_type\":\"%s\",\"confidence\":%.2f}",
           apiTerdeteksi ? "true" : "false",
           apiTerdeteksi ? "fire" : "no_fire",
           confidenceApi);
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.send(200, "application/json", json);
}


// ============================================================
//  SETUP
// ============================================================
void setup() {
  Serial.begin(115200);
  Serial.println("\n\n=== ESP32-CAM - Camera Server dengan Streaming ===");

  // --- Inisialisasi Kamera ---
  if (!inisialisasiKamera()) {
    Serial.println("[SISTEM] Kamera gagal! Sistem berhenti.");
    while (true) { delay(1000); }
  }

  // --- Koneksi WiFi ---
  Serial.print("[WiFi] Menghubungkan ke: ");
  Serial.println(WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  int retry = 0;
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
    retry++;
    if (retry > 40) {
      Serial.println("\n[WiFi] GAGAL konek! Restart...");
      ESP.restart();
    }
  }

  Serial.println("\n[WiFi] Terhubung!");
  Serial.print("[WiFi] IP Address ESP32-CAM: ");
  Serial.println(WiFi.localIP());
  Serial.println(">>> CATAT IP INI dan masukkan ke kode ESP32 Utama! <<<");

  // Auto-reconnect: kalau WiFi sempat putus, langsung konek lagi sendiri.
  // Ini yang menjaga device "selalu nyala & reachable" tanpa perlu restart.
  WiFi.setAutoReconnect(true);

#if TURUNKAN_TX_POWER
  WiFi.setTxPower(TX_POWER_LEVEL);
  Serial.println("[WiFi] Daya pancar (TX power) diturunkan untuk hemat daya.");
#endif

  // --- Setup Route Web Server (port 80) ---
  server.on("/",           handleRoot);
  server.on("/ambil_foto", HTTP_GET, handleAmbilFoto);
  server.on("/status",     HTTP_GET, handleStatus);
  server.on("/ping",       HTTP_GET, handlePing);
  server.on("/debug_ai",   HTTP_GET, handleDebugAi);   // lihat gambar yang dilihat model
  server.on("/fire",       HTTP_GET, handleFire);      // devkit poll status api dari sini
  server.onNotFound(handleNotFound);
  server.begin();
  Serial.println("[SERVER] Web Server berjalan di port 80.");

  // --- Jalankan Stream Server (port 81) ---
  streamServer.begin();
  Serial.println("[SERVER] Stream Server berjalan di port 81.");

  // --- mDNS: supaya devkit bisa akses http://bombe-cam.local/ambil_foto ---
  if (MDNS.begin(MDNS_HOST)) {
    MDNS.addService("http", "tcp", 80);
    Serial.printf("[mDNS] %s.local aktif.\n", MDNS_HOST);
  } else {
    Serial.println("[mDNS] Gagal start (devkit pakai fallback IP).");
  }

  // --- Alokasi buffer (PSRAM) + mutex kamera + jalankan task inferensi ---
  camMutex   = xSemaphoreCreateMutex();
  eiRgbBuf   = (uint8_t *)ps_malloc(EI_BUF_SIZE);    // buffer inferensi (task core 0)
  eiDebugBuf = (uint8_t *)ps_malloc(EI_BUF_SIZE);    // buffer /debug_ai (core 1)
  jpgTmp     = (uint8_t *)ps_malloc(JPG_TMP_SIZE);   // salinan JPEG (kunci kamera singkat)
  if (!eiRgbBuf || !eiDebugBuf || !jpgTmp || !camMutex) {
    Serial.println("[AI] GAGAL alokasi buffer/mutex! Deteksi api NONAKTIF.");
  } else {
    // run_classifier (beberapa detik) memonopoli core 0 -> task IDLE0 tak sempat reset
    // task-watchdog -> ESP reboot berulang. Matikan WDT core 0 (pola standar ESP32-CAM).
    disableCore0WDT();
    // Inferensi di CORE 0 (prioritas rendah, di bawah WiFi) -> loop utama (stream/web) lancar di core 1
    xTaskCreatePinnedToCore(tugasInferensi, "inferensi", 16384, NULL, 1, NULL, 0);
    Serial.println("[AI] Siap. Model api/normal jalan di CORE 0 (background).");
  }

  // --- Aktifkan mode hemat daya (CPU 80MHz + WiFi modem sleep) ---
  // Device tetap nyala 24/7 & server selalu aktif walau tidak ada yang streaming.
  aktifkanHematDaya();

  Serial.println("[SERVER] Akses di browser:");
  Serial.print("  Halaman utama : http://");
  Serial.println(WiFi.localIP());
  Serial.print("  Live stream   : http://");
  Serial.print(WiFi.localIP());
  Serial.println(":81/stream");
  Serial.println("[SERVER] Siap menerima request...\n");
}


// ============================================================
//  LOOP UTAMA
// ============================================================
void loop() {
  // Selalu layani request port 80 (/, /ambil_foto, /status, /ping)
  // -> tetap responsif walaupun sedang streaming (karena stream non-blocking)
  server.handleClient();

  // Catatan: CAM tidak lagi pakai MQTT. Devkit menarik status api lewat
  // HTTP lokal GET /fire (handleFire), jadi loop ini bebas dari blocking DNS.

  if (!sedangStreaming) {
    // Belum ada yang streaming -> cek apakah ada client baru di port 81
    WiFiClient c = streamServer.available();
    if (c) mulaiStream(c);
  } else {
    // Sedang streaming -> kirim satu frame lalu balik ke loop
    layaniStream();
  }

  // --- Jaga koneksi WiFi tetap hidup (cek tiap 5 detik) ---
  // Walau modem sleep / sinyal lemah, kalau putus langsung reconnect sendiri
  // sehingga device tetap nyala & bisa diakses terus.
  static uint32_t cekWifi = 0;
  if (millis() - cekWifi > 5000) {
    cekWifi = millis();
    if (WiFi.status() != WL_CONNECTED) {
      Serial.println("[WiFi] Terputus -> reconnect...");
      WiFi.reconnect();
    }
  }
}