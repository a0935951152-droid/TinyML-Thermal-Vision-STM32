#include <Arduino.h>
#include <Wire.h>
#include "MLX90640_API.h"
#include "MLX90640_I2C_Driver.h"

#define LED_PIN PC13
static const uint8_t MLX_ADDR = 0x33;

// Packet: AA55 | type | seq | sub | len(le) | payload
static const uint8_t SOF[2] = {0xAA, 0x55};
static uint8_t seq_id = 0;

// Buffers (RAM safe on F103C8)
static uint16_t eeData[832];
static uint16_t frameData[834];

static inline void write_u16_le(uint16_t v) {
  Serial.write((uint8_t)(v & 0xFF));
  Serial.write((uint8_t)(v >> 8));
}

static void die_blink() {
  while (1) {
    digitalWrite(LED_PIN, !digitalRead(LED_PIN));
    delay(50);
  }
}

static void send_eeprom() {
  const uint8_t type = 0x10;
  const uint8_t seq  = 0;      // EEPROM 不需要 seq
  const uint8_t sub  = 0xFF;
  const uint16_t payload_len = 832 * 2;

  Serial.write(SOF, 2);
  Serial.write(type);
  Serial.write(seq);
  Serial.write(sub);
  write_u16_le(payload_len);
  Serial.write((const uint8_t*)eeData, payload_len);
  // 不要 Serial.flush()，避免 CDC 偶發卡頓
}

static void send_raw_frame(uint8_t subpage) {
  const uint8_t type = 0x01;
  const uint16_t payload_len = 834 * 2;

  Serial.write(SOF, 2);
  Serial.write(type);
  Serial.write(seq_id++);
  Serial.write(subpage);
  write_u16_le(payload_len);
  Serial.write((const uint8_t*)frameData, payload_len);
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, HIGH);

  Serial.begin(2000000);

  Wire.begin();
  Wire.setClock(240000);  // 120kHz (你要求的穩定頻率)

  // 等 CDC（用 UART-USB 也不影響）
  uint32_t t0 = millis();
  while (!Serial && (millis() - t0) < 1500);

  // 讀 EEPROM
  int status = MLX90640_DumpEE(MLX_ADDR, eeData);
  if (status != 0) die_blink();

  // I2C=120kHz 建議 4Hz 最穩
  // 0x03=4Hz, 0x04=8Hz（線路夠好再上）
  MLX90640_SetRefreshRate(MLX_ADDR, 0x04);
  MLX90640_SetChessMode(MLX_ADDR);

  // 可選：開機先送一次 EEPROM（PC 端就不用等按 R）
  // send_eeprom();
}

void loop() {
  // PC 端送 'R' → 重送 EEPROM
  if (Serial.available()) {
    if (Serial.read() == 'R') {
      send_eeprom();
    }
  }

  int status = MLX90640_GetFrameData(MLX_ADDR, frameData);

  // SparkFun 多數版本：status==0 成功
  // 若你那版是 >=0 成功，把判斷改成 (status >= 0)
  if (status == 0) {
    uint8_t subpage = MLX90640_GetSubPageNumber(frameData);
    send_raw_frame(subpage);
    digitalWrite(LED_PIN, !digitalRead(LED_PIN));
  }
}
