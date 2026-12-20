/*
 * ESP32-S3 + ADS1298 8-channel EEG sender.
 *
 * Core 1 (Arduino loop) only services DRDY: RDATAC SPI readback, frame packing,
 * and a non-blocking enqueue of each completed 5-sample batch. A FreeRTOS task
 * pinned to Core 0 drains the queue to Wi-Fi UDP or USB-CDC, so UDP retries or
 * a stalled USB host can never delay DRDY servicing past the 4 ms / 2 ms sample
 * period. Frame layout must stay in sync with core/protocol.py (<BBHI8iB, LE):
 *
 *   0..1   0xAA 0x55
 *   2..3   uint16 packet_id  (= DRDY count, so missed samples show up as gaps)
 *   4..7   uint32 timestamp_us
 *   8..39  int32 x 8, sign-extended 24-bit counts
 *   40     XOR of bytes 0..39
 *
 * Register setup must match config.py: VREF 2.4 V, PGA gain 12.
 */

#include <Arduino.h>
#include <SPI.h>
#include <WiFi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/task.h>

// 250 or 500 (keep in sync with --sample-rate on the host). Use 500 SPS on live
// hardware so ADS1298 sinc3 roll-off (< 1 dB at 55-95 Hz vs -6.5 dB @ 95 Hz at 250 SPS)
// preserves full 55-95 Hz facial/jaw EMG guard sensitivity.
#define SAMPLE_RATE_SPS 250

// 0 = wired USB-CDC bench mode. Leave Wi-Fi off on the bench so batches never
// alternate between UDP and USB when the AP link flaps.
#define USE_WIFI 0

// Set to 1 ONLY if the Rev 1.3 schematic routes the ear/mastoid reference via SRB1
// instead of tying reference directly to IN1N..IN8N in copper (writes REG_MISC1 = 0x20).
#define USE_SRB1_REFERENCE 0

#if USE_WIFI
#include <WiFiUdp.h>
// Lab credentials and host IP: edit before flashing a Wi-Fi build.
static const char* WIFI_SSID     = "BCI_LAB_WIFI";
static const char* WIFI_PASSWORD = "CHANGE_ME";
static const IPAddress HOST_IP(192, 168, 1, 100);
static const uint16_t HOST_UDP_PORT = 8888;
static WiFiUDP udp;
static bool udpStarted = false;
#endif

static const int PIN_SPI_MOSI  = 11;
static const int PIN_SPI_MISO  = 13;
static const int PIN_SPI_SCLK  = 12;
static const int PIN_ADS_CS    = 10;
static const int PIN_ADS_DRDY  = 9;
static const int PIN_ADS_RESET = 14;
static const int PIN_ADS_START = 15;

static const uint8_t CMD_RDATAC = 0x10;
static const uint8_t CMD_SDATAC = 0x11;
static const uint8_t CMD_RREG   = 0x20;
static const uint8_t CMD_WREG   = 0x40;

static const uint8_t REG_ID        = 0x00;
static const uint8_t REG_CONFIG1   = 0x01;
static const uint8_t REG_CONFIG2   = 0x02;
static const uint8_t REG_CONFIG3   = 0x03;
static const uint8_t REG_CH1SET    = 0x05;
static const uint8_t REG_RLD_SENSP = 0x0D;
static const uint8_t REG_RLD_SENSN = 0x0E;
static const uint8_t REG_MISC1     = 0x15;

// CONFIG1: HR bit (0x80) + DR[2:0]. HR/DR=110 -> 500 SPS, LP/DR=110 -> 250 SPS.
#if SAMPLE_RATE_SPS == 500
static const uint8_t CONFIG1_VALUE = 0x86;
#elif SAMPLE_RATE_SPS == 250
static const uint8_t CONFIG1_VALUE = 0x06;
#else
#error "SAMPLE_RATE_SPS must be 250 or 500"
#endif

// CONFIG3 = 0xCC: reference buffer on, VREF 2.4 V, internal RLD reference, RLD buffer on.
static const uint8_t CONFIG3_VALUE = 0xCC;
// CHnSET = 0x60: powered up, gain 12, normal electrode input.
static const uint8_t CHNSET_VALUE = 0x60;
// Zeroed MOSI buffer so ADS1298 DIN stays strictly LOW throughout 27-byte RDATAC readback.
static const uint8_t TX_ZERO[27] = {0};

struct __attribute__((packed)) EEGFrame41 {
  uint8_t  sync1;
  uint8_t  sync2;
  uint16_t packet_id;
  uint32_t timestamp_us;
  int32_t  channels[8];
  uint8_t  xor_checksum;
};

static_assert(sizeof(EEGFrame41) == 41, "EEGFrame41 must be exactly 41 bytes");

static const size_t BATCH_SAMPLES = 5;  // 205-byte datagrams, one per 20 ms at 250 SPS

struct EEGBatch {
  EEGFrame41 frames[BATCH_SAMPLES];
};

// 8 batches = 160 ms of slack at 250 SPS before Core 1 starts dropping batches.
static const UBaseType_t TX_QUEUE_DEPTH = 8;
static QueueHandle_t txQueue = nullptr;
static volatile uint32_t txQueueDrops = 0;

static EEGBatch fillBatch;
static size_t batchIndex = 0;

static SPIClass adsSpi(FSPI);
static const SPISettings adsSpiSettings(4000000, MSBFIRST, SPI_MODE1);
static bool adsHealthy = false;
static bool txReady = false;
static uint8_t lastDevId = 0x00;
static uint32_t lastDiagMs = 0;

static volatile uint32_t drdyCount = 0;
static uint32_t lastServiced = 0;
static TaskHandle_t drdyTaskHandle = nullptr;

void IRAM_ATTR onDrdy() {
  drdyCount++;
  if (drdyTaskHandle != nullptr) {
    BaseType_t higherPriorityTaskWoken = pdFALSE;
    vTaskNotifyGiveFromISR(drdyTaskHandle, &higherPriorityTaskWoken);
    if (higherPriorityTaskWoken == pdTRUE) {
      portYIELD_FROM_ISR();
    }
  }
}

static inline int32_t signExtend24(uint8_t msb, uint8_t mid, uint8_t lsb) {
  uint32_t v = ((uint32_t)msb << 24) | ((uint32_t)mid << 16) | ((uint32_t)lsb << 8);
  return ((int32_t)v) >> 8;  // arithmetic shift keeps the sign
}

static inline uint8_t xor40(const uint8_t* p) {
  uint8_t chk = 0;
  for (size_t i = 0; i < 40; ++i) chk ^= p[i];
  return chk;
}

// Safe 4 us margin above TI's t_SCCS / command decode >= 4 t_CLK (~1.95 us at 2.048 MHz).
static inline void decodeGap() { delayMicroseconds(4); }

static void adsCommand(uint8_t cmd) {
  adsSpi.beginTransaction(adsSpiSettings);
  digitalWrite(PIN_ADS_CS, LOW);
  adsSpi.transfer(cmd);
  decodeGap();
  digitalWrite(PIN_ADS_CS, HIGH);
  delayMicroseconds(2);
  adsSpi.endTransaction();
}

static uint8_t adsReadReg(uint8_t reg) {
  adsSpi.beginTransaction(adsSpiSettings);
  digitalWrite(PIN_ADS_CS, LOW);
  adsSpi.transfer(CMD_RREG | (reg & 0x1F));
  decodeGap();
  adsSpi.transfer(0x00);  // one register
  decodeGap();
  const uint8_t val = adsSpi.transfer(0x00);
  decodeGap();
  digitalWrite(PIN_ADS_CS, HIGH);
  delayMicroseconds(2);
  adsSpi.endTransaction();
  return val;
}

static void adsWriteReg(uint8_t reg, uint8_t val) {
  adsSpi.beginTransaction(adsSpiSettings);
  digitalWrite(PIN_ADS_CS, LOW);
  adsSpi.transfer(CMD_WREG | (reg & 0x1F));
  decodeGap();
  adsSpi.transfer(0x00);  // one register
  decodeGap();
  adsSpi.transfer(val);
  decodeGap();
  digitalWrite(PIN_ADS_CS, HIGH);
  delayMicroseconds(2);
  adsSpi.endTransaction();
}

static void printSpiFault() {
  if (Serial) {
    if (!txReady) {
      Serial.println("[ADS1298] FreeRTOS TX queue/task allocation failed");
    } else {
      Serial.printf("[ADS1298] SPI ID mismatch: got 0x%02X, expected 0x92\n", lastDevId);
    }
  }
}

static void initAds1298() {
  pinMode(PIN_ADS_CS, OUTPUT);
  pinMode(PIN_ADS_RESET, OUTPUT);
  pinMode(PIN_ADS_START, OUTPUT);
  pinMode(PIN_ADS_DRDY, INPUT);  // DRDY is push-pull when CS is active

  digitalWrite(PIN_ADS_CS, HIGH);
  digitalWrite(PIN_ADS_START, LOW);
  digitalWrite(PIN_ADS_RESET, HIGH);

  delay(150);  // t_POR >= 2^18 t_CLK (~128 ms) after power-up before reset pulse
  digitalWrite(PIN_ADS_RESET, LOW);
  delayMicroseconds(20);
  digitalWrite(PIN_ADS_RESET, HIGH);
  delay(50);

  adsCommand(CMD_SDATAC);  // device wakes up in RDATAC; halt before register access
  delay(2);

  uint8_t devId = adsReadReg(REG_ID);  // expected 0x92 on 8-channel ADS1298
  if (devId != 0x92) {
    delay(5);
    devId = adsReadReg(REG_ID);
  }
  lastDevId = devId;
  adsHealthy = (devId == 0x92);
  if (!adsHealthy) {
    printSpiFault();
    lastDiagMs = millis();
    return;  // SPI / power fault: leave START low rather than streaming invalid bus noise
  }

  adsWriteReg(REG_CONFIG3, CONFIG3_VALUE);
  delay(150);  // internal 2.4 V reference settling
  adsWriteReg(REG_CONFIG1, CONFIG1_VALUE);
  adsWriteReg(REG_CONFIG2, 0x00);  // test signals off
  for (uint8_t ch = 0; ch < 8; ++ch) {
    adsWriteReg(REG_CH1SET + ch, CHNSET_VALUE);
  }
  // Sum IN1P..IN8P into RLD; keep RLD_SENSN = 0x00 to avoid 8x weighting on tied INxN/REF.
  adsWriteReg(REG_RLD_SENSP, 0xFF);
  adsWriteReg(REG_RLD_SENSN, 0x00);
#if USE_SRB1_REFERENCE
  adsWriteReg(REG_MISC1, 0x20);
#endif

  adsCommand(CMD_RDATAC);
  drdyCount = 0;
  lastServiced = 0;
  attachInterrupt(digitalPinToInterrupt(PIN_ADS_DRDY), onDrdy, FALLING);
  digitalWrite(PIN_ADS_START, HIGH);
}

// Runs on Core 0 only. Serial and udp are touched exclusively from this task
// while streaming, so no extra locking is needed.
static void sendBatch(const EEGBatch& batch) {
  const uint8_t* bytes = reinterpret_cast<const uint8_t*>(batch.frames);
  const size_t len = sizeof(batch.frames);

#if USE_WIFI
  // WiFi.status() is not free; poll it at 1 Hz instead of once per batch.
  static bool wifiUp = false;
  static uint32_t lastWifiCheckMs = 0;
  const uint32_t now = millis();
  if (lastWifiCheckMs == 0 || now - lastWifiCheckMs >= 1000) {
    lastWifiCheckMs = now;
    wifiUp = (WiFi.status() == WL_CONNECTED);
  }
  if (wifiUp) {
    if (!udpStarted) {
      udp.begin(0);
      udpStarted = true;
    }
    udp.beginPacket(HOST_IP, HOST_UDP_PORT);
    udp.write(bytes, len);
    udp.endPacket();
    return;
  }
  if (udpStarted) {
    udp.stop();
    udpStarted = false;
  }
#endif

  if (Serial) {
    // Core 0 txTask drains the full 205-byte batch without partial-FIFO frame truncation.
    Serial.write(bytes, len);
  }
}

static void txTask(void*) {
  EEGBatch batch;
  for (;;) {
    if (xQueueReceive(txQueue, &batch, portMAX_DELAY) == pdTRUE) {
      sendBatch(batch);
    }
  }
}

static void readSample(uint32_t expectedCount) {
  uint8_t raw[27];  // 24-bit status word (0xC0xxxx) + 8 x 24-bit channels
  const uint32_t ts = (uint32_t)micros();

  adsSpi.beginTransaction(adsSpiSettings);
  digitalWrite(PIN_ADS_CS, LOW);
  adsSpi.transferBytes(TX_ZERO, raw, sizeof(raw));
  decodeGap();  // satisfy t_SCCS >= 4 t_CLK before raising CS
  digitalWrite(PIN_ADS_CS, HIGH);
  delayMicroseconds(2);
  adsSpi.endTransaction();

  // Drop sample if a new DRDY arrived since loop() latched expectedCount or status header lost sync.
  if (drdyCount != expectedCount || (raw[0] & 0xF0) != 0xC0) {
    return;
  }

  EEGFrame41& f = fillBatch.frames[batchIndex];
  f.sync1 = 0xAA;
  f.sync2 = 0x55;
  f.packet_id = (uint16_t)expectedCount;
  f.timestamp_us = ts;
  for (size_t ch = 0; ch < 8; ++ch) {
    const size_t b = 3 + ch * 3;
    f.channels[ch] = signExtend24(raw[b], raw[b + 1], raw[b + 2]);
  }
  f.xor_checksum = xor40(reinterpret_cast<const uint8_t*>(&f));

  if (++batchIndex >= BATCH_SAMPLES) {
    // Never block Core 1: a full queue drops the batch and the host sees a packet_id gap.
    if (txQueue == nullptr || xQueueSend(txQueue, &fillBatch, 0) != pdTRUE) {
      txQueueDrops++;
    }
    batchIndex = 0;
  }
}

void setup() {
#if !defined(ARDUINO_USB_CDC_ON_BOOT) || !ARDUINO_USB_CDC_ON_BOOT || (defined(ARDUINO_USB_MODE) && ARDUINO_USB_MODE == 1)
  Serial.setTxBufferSize(2048);  // UART0 & HWCDC TX buffer (USBCDC uses TinyUSB FIFO)
#endif
#if defined(ARDUINO_USB_CDC_ON_BOOT) && ARDUINO_USB_CDC_ON_BOOT
  Serial.setTxTimeoutMs(5);      // applies to both HWCDC (mode 1) and USBCDC (mode 0)
#endif
  Serial.begin(921600);

#if USE_WIFI
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);  // modem sleep adds 50-100 ms of UDP jitter
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  const uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 4000) delay(50);
#else
  WiFi.mode(WIFI_OFF);
#endif

  txQueue = xQueueCreate(TX_QUEUE_DEPTH, sizeof(EEGBatch));
  if (txQueue != nullptr) {
    txReady = (xTaskCreatePinnedToCore(txTask, "eeg_tx", 6144, nullptr, 2, nullptr, 0) == pdPASS);
  }

  drdyTaskHandle = xTaskGetCurrentTaskHandle();
  adsSpi.begin(PIN_SPI_SCLK, PIN_SPI_MISO, PIN_SPI_MOSI, PIN_ADS_CS);
  if (txReady) {
    initAds1298();
  } else {
    lastDiagMs = millis();
    printSpiFault();
  }
}

void loop() {
  if (!adsHealthy || !txReady) {
    // Repeat the fault so opening Serial Monitor after boot still shows it.
    const uint32_t now = millis();
    if (now - lastDiagMs >= 2000) {
      lastDiagMs = now;
      printSpiFault();
    }
    delay(50);
    return;
  }
  uint32_t count = drdyCount;  // 32-bit aligned read is atomic on the S3
  if (count == lastServiced) {
    // Sleep Core 1 until onDrdy() fires (10 ms timeout guards against missed edge).
    ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(10));
    count = drdyCount;
  }
  if (count != lastServiced) {
    lastServiced = count;
    readSample(count);
  }
}
