#include <Arduino.h>
#include <Wire.h>
#include <hd44780.h>
#include <hd44780ioClass/hd44780_I2Cexp.h>
#include "esp_camera.h"

// I2C LCD 1602 (PCF8574 backpack) on Freenove example pins.
#define LCD_SDA_PIN 13
#define LCD_SCL_PIN 14
#define LCD_COLS 16
#define LCD_ROWS 2

hd44780_I2Cexp lcd;
bool lcdReady = false;

void scanI2cBus() {
  Serial.printf("I2C scan on SDA=%d SCL=%d:\n", LCD_SDA_PIN, LCD_SCL_PIN);
  uint8_t found = 0;
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("  device at 0x%02X\n", addr);
      found++;
    }
  }
  if (found == 0) {
    Serial.println("  no devices — check SDA→13, SCL→14, VCC, GND");
  }
}

bool initLcd() {
  Wire.begin(LCD_SDA_PIN, LCD_SCL_PIN);
  Wire.setClock(100000);
  delay(500);
  scanI2cBus();

  int status = lcd.begin(LCD_COLS, LCD_ROWS);
  if (status != 0) {
    Serial.printf("ERR LCD begin failed status=%d\n", status);
    return false;
  }

  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("hello world     ");
  lcd.setCursor(0, 1);
  lcd.print("WaveBack        ");
  lcdReady = true;
  Serial.println("READY LCD hd44780_I2Cexp hello");
  return true;
}

void showLcdHello() {
  if (!lcdReady) {
    return;
  }
  lcd.setCursor(0, 0);
  lcd.print("hello world     ");
  lcd.setCursor(0, 1);
  lcd.print("WaveBack        ");
}

// Freenove ESP32-WROVER / WROVER-KIT camera pin map.
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  21
#define SIOD_GPIO_NUM  26
#define SIOC_GPIO_NUM  27
#define Y9_GPIO_NUM    35
#define Y8_GPIO_NUM    34
#define Y7_GPIO_NUM    39
#define Y6_GPIO_NUM    36
#define Y5_GPIO_NUM    19
#define Y4_GPIO_NUM    18
#define Y3_GPIO_NUM    5
#define Y2_GPIO_NUM    4
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM  23
#define PCLK_GPIO_NUM  22

bool initCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 10000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_quality = 12;
  config.fb_count = 2;
  config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  config.fb_location = CAMERA_FB_IN_PSRAM;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("ERR camera init failed 0x%x\n", err);
    return false;
  }

  sensor_t *sensor = esp_camera_sensor_get();
  sensor->set_framesize(sensor, FRAMESIZE_QVGA);
  sensor->set_brightness(sensor, 1);
  sensor->set_saturation(sensor, -1);
  return true;
}

void sendFrame() {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("ERR capture failed");
    return;
  }

  Serial.printf("FRAME %u\n", fb->len);
  Serial.write(fb->buf, fb->len);
  Serial.print("\nEND\n");
  Serial.flush();
  esp_camera_fb_return(fb);
}

void setup() {
  Serial.begin(460800);
  delay(1000);

  Serial.println("READY booting camera serial demo");
  Serial.printf("READY psram=%s\n", psramFound() ? "yes" : "no");

  initLcd();

  if (initCamera()) {
    Serial.println("READY camera initialized");
    Serial.println("READY send FRAME to capture");
  }

  // Camera init must not run before LCD; refresh text after full boot.
  showLcdHello();
}

void loop() {
  static unsigned long lastLcdRefresh = 0;
  if (millis() - lastLcdRefresh > 1000) {
    showLcdHello();
    lastLcdRefresh = millis();
  }

  if (!Serial.available()) {
    delay(5);
    return;
  }

  String command = Serial.readStringUntil('\n');
  command.trim();

  if (command == "FRAME") {
    sendFrame();
  } else if (command == "PING") {
    Serial.println("PONG");
  } else if (command.length() > 0) {
    Serial.println("ERR unknown command");
  }
}
