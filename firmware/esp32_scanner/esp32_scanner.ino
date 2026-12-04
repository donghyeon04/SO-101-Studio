// ESP32 스캐너 펌웨어 (U5). 규약: docs/planning/ultrasonic-spec.md 7절 전부.
// hello, sync, sweep(서보 MG90S, GPIO 13), stream(팔 센서), stop, servo, once, gap, driver.
// 서보 구동은 둘 중 하나다(PC가 `driver` 명령으로 고른다, 기본 pwm): pwm = MG90S(LEDC), dxl = OpenRB-150 + XL330(UART2, 결정 0043).
// 센서 전원은 ESP32 5V, ECHO는 1k/2k 분압. 외부 라이브러리 없음(서보는 LEDC PWM 50Hz).
// 측정 줄의 "us"는 그 측정의 트리거 시각(µs)이다. 팔 위치와 맞출 때 메아리 왕복의 절반(최대 약 3.5ms)이 더해진다.
#include <Arduino.h>

const char *FW = "0.6";  // 0.6: 에코 시각을 GPIO 인터럽트로(pulseIn 없음), USB 수신·버스 중계를 core 0 태스크로, 수신 버퍼 4096. 중계와 레이더 측정이 서로 안 끊는다
// 0.5: 팔 Feetech 버스 UART1 중계(bus·bx, 결정 0082)
// 0.4: 핀을 실제 배선에 맞춤
//  // 0.4: 핀을 실제 배선(하드웨어 담당 브링업 패키지 2026-11-30)에 맞춤
const int TRIG_R = 25, ECHO_R = 32;  // 레이더(모터 쪽 센서). 실제 배선 기준(0.3까지는 ECHO 26)
const int TRIG_A = 18, ECHO_A = 19;  // 팔(로봇팔 쪽 센서). 실제 배선 기준(0.3까지는 32/33)
const int SERVO_PIN = 13;
const int SERVO_MIN_US = 500, SERVO_MAX_US = 2400;  // MG90S 펄스 폭
const int DXL_RX = 16, DXL_TX = 17;  // UART2 (OpenRB-150 Serial2의 TX/RX와 교차, GND 공통, 둘 다 3.3V)
const uint32_t DXL_BAUD = 115200;
const int BUS_RX = 21, BUS_TX = 22;  // UART1: ESP32 RX=GPIO21 <- Waveshare TX, ESP32 TX=GPIO22 -> Waveshare RX. 실물 PING 6/6 응답으로 확인(12-02). 배선표의 "D22/D21"은 ESP32 쪽 TX/RX 이름이었다. GND 공통, 3.3V
const uint32_t BUS_TIMEOUT_US = 8000, BUS_SILENCE_MS = 1000;  // 응답 대기, PC 침묵 감시
const uint32_t SERVO_START_MS = 100;  // 회전 시작 때 서보가 시작 각도까지 가는 시간

SemaphoreHandle_t outMu, busMu;  // outMu: USB 출력 한 줄씩(수신 태스크와 loop가 섞지 않게), busMu: UART1 한 번에 한 요청
struct OutLock { OutLock() { xSemaphoreTakeRecursive(outMu, portMAX_DELAY); } ~OutLock() { xSemaphoreGiveRecursive(outMu); } };
QueueHandle_t cmdQ;  // 수신 태스크 -> loop (버스가 아닌 명령 줄)
volatile bool busOpen = false;  // 두 태스크가 본다
volatile uint32_t busLastMs = 0;

static inline bool reached(uint32_t now, uint32_t t) { return (int32_t)(now - t) >= 0; }

uint32_t gapMs = 33;  // 어느 센서든 앞 측정과의 최소 간격 (gap 명령으로 변경)
uint32_t lastPingMs = 0;
uint32_t notBeforeMs = 0;  // 서보 이동 등으로 다음 측정을 미루는 시각

enum Mode { IDLE, SWEEP, STREAM };
Mode mode = IDLE;

// once
int onceLeft = 0, onceIdx = 0;
String onceK;
uint32_t onceMax = 600;
// sweep
// 서보 구동
bool useDxl = false;
float dxlDeg = NAN;       // OpenRB가 마지막으로 알려 준 실제 각도 (p 줄)
uint32_t dxlMs = 0;       // 그 줄을 받은 시각
String dxlBuf;
int swFrom = 10, swTo = 170, swStep = 4, swAngle = 10, swDir = 1, swLast = 170;
bool swBounce = true;
long swLeft = 0;  // 한 방향 회전 횟수, 0이면 stop까지
uint32_t swMax = 600;
// stream
uint32_t strPeriodMs = 33, strMax = 300, strLast = 0;

// 서보 구동은 이 두 함수뿐이다. XL330(OpenRB UART)로 바꾸면 servoWrite만 다시 쓴다(설계: 7절 ang, hello servo:"dxl").
void servoWritePwm(int deg) {
  deg = constrain(deg, 0, 180);
  uint32_t us = SERVO_MIN_US + (uint32_t)deg * (SERVO_MAX_US - SERVO_MIN_US) / 180;
  ledcWrite(SERVO_PIN, us * ((1u << 14) - 1) / 20000);
}
// OpenRB 줄 규약: ESP32 -> OpenRB "g <deg*10>\n"(목표 각도), OpenRB -> ESP32 "p <deg*10>\n"(실제 각도, 약 5ms마다) 또는 "e <코드>\n".
void servoWriteDxl(int deg) {
  Serial2.print("g "); Serial2.print(constrain(deg, 0, 180) * 10); Serial2.print('\n');
}
void servoWrite(int deg) { if (useDxl) servoWriteDxl(deg); else servoWritePwm(deg); }

// OpenRB가 보낸 줄을 읽어 마지막 실제 각도를 갱신한다. 오류 줄이면 PC에 알린다.
void pollDxl() {
  if (!useDxl) return;
  OutLock _o;
  while (Serial2.available()) {
    char c = Serial2.read();
    if (c != '\n') { if (c != '\r' && dxlBuf.length() < 30) dxlBuf += c; continue; }
    if (dxlBuf.startsWith("p ")) { dxlDeg = dxlBuf.substring(2).toInt() / 10.0f; dxlMs = millis(); }
    else if (dxlBuf.startsWith("e ")) { Serial.print("{\"t\":\"err\",\"msg\":\"openrb "); Serial.print(dxlBuf.substring(2)); Serial.println("\"}"); }
    dxlBuf = "";
  }
}

// 지금 쓸 수 있는 실제 각도(0.5초 안에 받은 값)가 있으면 true
bool dxlAngle(float &deg) {
  pollDxl();
  if (!useDxl || isnan(dxlDeg) || millis() - dxlMs > 500) return false;
  deg = dxlDeg;
  return true;
}

void setServoDriver(bool dxl) {
  if (dxl == useDxl) return;
  useDxl = dxl;
  if (dxl) { ledcDetach(SERVO_PIN); Serial2.begin(DXL_BAUD, SERIAL_8N1, DXL_RX, DXL_TX); dxlDeg = NAN; }
  else { Serial2.end(); ledcAttach(SERVO_PIN, 50, 14); }
  servoWrite(90);
}

// 에코 시각: GPIO 인터럽트가 상승·하강 시각(µs)을 적는다. pulseIn은 바쁜 대기라 중계 태스크에 끊기면 폭이 늘거나 시간 초과(null)가 났다(0.5, 12-03).
struct Echo { volatile uint32_t rise, fall; volatile bool haveRise, haveFall; int pin; };
Echo echoR = {0, 0, false, false, ECHO_R}, echoA = {0, 0, false, false, ECHO_A};
void IRAM_ATTR echoIsr(void *arg) {
  Echo *e = (Echo *)arg;
  uint32_t t = micros();
  if (digitalRead(e->pin)) { if (!e->haveRise) { e->rise = t; e->haveRise = true; } }
  else if (e->haveRise && !e->haveFall) { e->fall = t; e->haveFall = true; }
}
portMUX_TYPE trigMux = portMUX_INITIALIZER_UNLOCKED;

// 한 번 재서 mm를 돌려준다. 응답 없음(또는 ECHO가 LOW로 안 돌아옴) -1. trigUs = 트리거 시각.
// 메아리가 없으면 ECHO가 약 38ms HIGH로 남을 수 있어 LOW를 먼저 기다린다.
int ping(char k, uint32_t maxMm, uint32_t &trigUs) {
  int trig = k == 'r' ? TRIG_R : TRIG_A, echo = k == 'r' ? ECHO_R : ECHO_A;
  Echo &e = k == 'r' ? echoR : echoA;
  uint32_t w = millis();
  while (digitalRead(echo) == HIGH && millis() - w < 60) delayMicroseconds(100);
  trigUs = micros();
  if (digitalRead(echo) == HIGH) { lastPingMs = millis(); return -1; }
  e.haveRise = e.haveFall = false;
  digitalWrite(trig, LOW); delayMicroseconds(2);
  portENTER_CRITICAL(&trigMux);  // 10µs 펄스가 중간에 끊겨 길어지지 않게
  digitalWrite(trig, HIGH); delayMicroseconds(10);
  digitalWrite(trig, LOW);
  portEXIT_CRITICAL(&trigMux);
  trigUs = micros();
  lastPingMs = millis();  // gap은 트리거 시각부터 센다
  uint32_t timeoutUs = maxMm * 2000UL / 343 + 2500;  // 왕복 시간 + 메아리 시작 대기 여유 (상승·하강을 합친 대기 제한)
  while (!e.haveFall) { if (micros() - trigUs > timeoutUs) return -1; delayMicroseconds(20); }
  uint32_t us = e.fall - e.rise;
  int mm = (int)(us * 343UL / 2000UL);
  return mm > (int)maxMm ? -1 : mm;
}

void emitMeasure(char k, int mm, uint32_t us, int angle, bool hasAngle, bool hasAng = false, float ang = 0) {
  OutLock _o;
  Serial.print("{\"t\":\""); Serial.print(k); Serial.print("\"");
  if (k == 'r') { Serial.print(",\"a\":"); if (hasAngle) Serial.print(angle); else Serial.print("null"); }
  if (hasAng) { Serial.print(",\"ang\":"); Serial.print(ang, 1); }  // 읽은 실제 각도(dxl만, 측정 직전 값)
  Serial.print(",\"d\":");
  if (mm < 0) Serial.print("null"); else Serial.print(mm);
  Serial.print(",\"us\":"); Serial.print(us); Serial.println("}");
}

// 한 줄 JSON에서 정수 값 꺼내기 (없으면 def)
long num(const String &s, const char *key, long def) {
  int i = s.indexOf(String("\"") + key + "\"");
  if (i < 0) return def;
  i = s.indexOf(':', i);
  return i < 0 ? def : s.substring(i + 1).toInt();
}

// 값을 숫자 문자열 그대로 꺼낸다(sync의 pc는 64비트 ns라 정수로 바꾸지 않고 그대로 돌려준다)
String rawNum(const String &s, const char *key) {
  int i = s.indexOf(String("\"") + key + "\"");
  if (i < 0) return "0";
  i = s.indexOf(':', i);
  if (i < 0) return "0";
  int j = i + 1;
  while (j < (int)s.length() && s[j] == ' ') j++;
  int e = j;
  while (e < (int)s.length() && (isdigit(s[e]) || s[e] == '-')) e++;
  return e > j ? s.substring(j, e) : String("0");
}

String str(const String &s, const char *key) {
  int i = s.indexOf(String("\"") + key + "\"");
  if (i < 0) return "";
  i = s.indexOf('"', s.indexOf(':', i));
  int j = s.indexOf('"', i + 1);
  return (i < 0 || j < 0) ? "" : s.substring(i + 1, j);
}

void sweepEnd() {
  OutLock _o;
  Serial.print("{\"t\":\"end\",\"dir\":"); Serial.print(swDir); Serial.print(",\"us\":"); Serial.print(micros()); Serial.println("}");
  if (swBounce) { swDir = -swDir; swAngle = swDir < 0 ? swLast : swFrom; }
  else {  // 시작 각도로 크게 되돌아간다: 도착할 때까지 측정을 미룬다(MG90S 60°당 약 0.1초에 여유)
    swAngle = swFrom;
    notBeforeMs = millis() + (uint32_t)(swLast - swFrom) * 100UL / 60 * 3 / 2 + 30;
  }
  if (swLeft > 0 && --swLeft == 0) mode = IDLE;
  if (mode == SWEEP) servoWrite(swAngle);
}

uint32_t badLines = 0;  // 깨진 줄을 버린 횟수(hello의 drop). 오류 줄로 PC를 멈추지 않는다
void handle(const String &line) {
  OutLock _o;
  String cmd = str(line, "cmd");
  uint32_t now = millis();
  if (cmd == "hello") {
    Serial.print("{\"t\":\"hello\",\"fw\":\""); Serial.print(FW);
    Serial.print("\",\"servo\":\""); Serial.print(useDxl ? "dxl" : "pwm");
    Serial.print("\",\"drop\":"); Serial.print(badLines);  // 깨진 줄(cmd 없음·너무 김)을 버린 횟수
    Serial.println(",\"k\":[\"r\",\"a\"]}");
  } else if (cmd == "sync") {
    Serial.print("{\"t\":\"sync\",\"pc\":"); Serial.print(rawNum(line, "pc"));
    Serial.print(",\"us\":"); Serial.print(micros()); Serial.println("}");
  } else if (cmd == "gap") {
    gapMs = constrain(num(line, "ms", 33), 5, 1000);
    Serial.print("{\"t\":\"gap\",\"ms\":"); Serial.print(gapMs); Serial.println("}");
  } else if (cmd == "once") {
    onceK = str(line, "k");
    onceLeft = (onceK.length() > 0) ? constrain(num(line, "n", 5), 1, 1000) : 0;
    onceIdx = 0;
    onceMax = num(line, "max_mm", 600);
    if (onceLeft == 0) Serial.println("{\"t\":\"err\",\"msg\":\"once needs k\"}");
  } else if (cmd == "sweep") {
    swFrom = constrain(num(line, "from", 10), 0, 180);
    swTo = constrain(num(line, "to", 170), 0, 180);
    swStep = max(1L, num(line, "step", 4));
    swBounce = line.indexOf("\"bounce\":false") < 0;
    swLeft = max(0L, num(line, "sweeps", 0));
    swMax = num(line, "max_mm", 600);
    if (swTo < swFrom) { int t = swFrom; swFrom = swTo; swTo = t; }
    swLast = swFrom + ((swTo - swFrom) / swStep) * swStep;
    swAngle = swFrom; swDir = 1;
    servoWrite(swAngle);
    notBeforeMs = now + SERVO_START_MS;
    mode = SWEEP;
  } else if (cmd == "stream") {
    long hz = constrain(num(line, "hz", 30), 1, 100);
    strPeriodMs = max((uint32_t)(1000 / hz), gapMs);
    strMax = num(line, "max_mm", 300);
    strLast = now - strPeriodMs;
    mode = STREAM;  // 팔 센서 우선: 레이더 회전은 멈춘다
  } else if (cmd == "stop") {
    mode = IDLE;
    onceLeft = 0;
  } else if (cmd == "driver") {  // 서보 구동 고르기(pwm | dxl). 끝나면 hello를 다시 보낸다
    setServoDriver(str(line, "name") == "dxl");
    handle("{\"cmd\":\"hello\"}");
  } else if (cmd == "servo") {
    servoWrite(num(line, "deg", 90));
  } else {
    Serial.println("{\"t\":\"err\",\"msg\":\"unknown cmd\"}");
  }
}


// ---- 팔 버스 중계 (결정 0082) ----
// 규약: ultrasonic-spec.md 7절. {"cmd":"bus","op":"open|hb|close"}, {"cmd":"bx","q":N,"tx":"<hex>"} -> {"t":"bx","q":N,"rx":"<hex>"}.
int hexv(char c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }
int unhex(const String &h, uint8_t *out, int max) {
  int n = min((int)h.length() / 2, max);
  for (int i = 0; i < n; i++) out[i] = hexv(h[2 * i]) * 16 + hexv(h[2 * i + 1]);
  return n;
}
void busErr(const char *e, long q) { OutLock _o; Serial.print("{\"t\":\"bus\",\"err\":\""); Serial.print(e); Serial.print("\",\"q\":"); Serial.print(q); Serial.println("}"); }

// 거름: FF FF, ID 1~6 또는 0xFE, PING·READ·WRITE·SYNC_READ·SYNC_WRITE만, ID(5)·baud(6) 레지스터 쓰기 거부. 맞으면 true.
bool busAllowed(const uint8_t *p, int n) {
  if (n < 6 || p[0] != 0xFF || p[1] != 0xFF || p[3] + 4 != n) return false;
  uint8_t id = p[2], inst = p[4];
  if (!((id >= 1 && id <= 6) || id == 0xFE)) return false;
  const uint8_t *a = p + 5; int pl = n - 6;  // 파라미터
  if (inst == 1) return true;
  if (inst == 2) return pl == 2;
  if (inst == 3) return pl >= 2 && !(a[0] <= 6 && a[0] + (pl - 1) > 5);
  if (inst == 0x82) { if (pl < 3) return false; for (int i = 2; i < pl; i++) if (a[i] < 1 || a[i] > 6) return false; return true; }
  if (inst == 0x83) {
    if (pl < 2 || a[1] < 1) return false;
    int e = a[1] + 1;
    if ((pl - 2) % e) return false;
    for (int i = 2; i < pl; i += e) if (a[i] < 1 || a[i] > 6 || (a[0] <= 6 && a[0] + a[1] > 5)) return false;
    return true;
  }
  return false;
}
// 이 요청에 서보가 보낼 응답 바이트 수(0이면 응답 없음)
int busExpect(const uint8_t *p) {
  if (p[2] == 0xFE && p[4] != 0x82) return 0;
  switch (p[4]) { case 1: case 3: return 6; case 2: return 6 + p[6]; case 0x82: return (p[3] - 4) * (6 + p[6]); default: return 0; }
}
// 보내고 기대 길이까지(또는 8ms) 받는다. busMu를 쥔 채 부른다.
int busTx(const uint8_t *p, int n, uint8_t *rx, int rxMax) {
  while (Serial1.available()) Serial1.read();
  Serial1.write(p, n); Serial1.flush();
  int want = min(busExpect(p), rxMax), rn = 0;
  uint32_t t0 = micros();
  while (rn < want && micros() - t0 < BUS_TIMEOUT_US) { if (Serial1.available()) rx[rn++] = Serial1.read(); }
  return rn;
}
uint8_t busSum(const uint8_t *p, int n) { uint8_t s = 0; for (int i = 2; i < n - 1; i++) s += p[i]; return ~s; }
// 침묵 감시: 서보 1~6의 현재 위치(56)를 목표(42)로 써 그 자리에 세운다. 토크는 건드리지 않는다.
void busHold() {
  for (uint8_t id = 1; id <= 6; id++) {
    uint8_t rd[8] = {0xFF, 0xFF, id, 4, 2, 56, 2, 0}, rx[8], wr[9] = {0xFF, 0xFF, id, 5, 3, 42, 0, 0, 0};
    rd[7] = busSum(rd, 8);
    if (busTx(rd, 8, rx, 8) < 8) continue;
    wr[6] = rx[5]; wr[7] = rx[6]; wr[8] = busSum(wr, 9);
    busTx(wr, 9, rx, 8);
  }
}
void handleBus(const String &line) {
  String cmd = str(line, "cmd");
  long q = num(line, "q", 0);
  if (cmd == "bus") {
    String op = str(line, "op");
    xSemaphoreTake(busMu, portMAX_DELAY);
    if (op == "open") {
      Serial1.end(); Serial1.begin(num(line, "baud", 1000000), SERIAL_8N1, BUS_RX, BUS_TX);
      busLastMs = millis(); busOpen = true;  // 순서 중요: loop의 침묵 검사가 옛 busLastMs로 바로 닫지 않게
      OutLock _o; Serial.println("{\"t\":\"bus\",\"ok\":true}");
    } else if (op == "hb") busLastMs = millis();
    else if (op == "close") busOpen = false;
    xSemaphoreGive(busMu);
    return;
  }
  uint8_t tx[120], rx[256];
  int n = unhex(str(line, "tx"), tx, 120);
  if (!busOpen) return busErr("closed", q);
  if (!busAllowed(tx, n)) return busErr("deny", q);
  xSemaphoreTake(busMu, portMAX_DELAY);
  busLastMs = millis();
  int want = busExpect(tx), rn = busTx(tx, n, rx, 256);
  xSemaphoreGive(busMu);
  if (want == 0) return;  // 응답이 없는 명령(방송·SYNC_WRITE)
  static const char *H = "0123456789abcdef";
  String out = "{\"t\":\"bx\",\"q\":" + String(q) + ",\"rx\":\"";
  for (int i = 0; i < rn; i++) { out += H[rx[i] >> 4]; out += H[rx[i] & 15]; }
  out += "\"}";
  OutLock _o; Serial.println(out);
}
// USB 수신(core 0 태스크): bus·bx 줄은 여기서 바로 처리해 loop(core 1)의 측정에 안 끼어들고, 나머지는 loop로 넘긴다.
// 줄을 처리하는 동안(버스 대기 최대 8ms) 들어오는 바이트는 수신 버퍼가 받는다(4096, 921600bps로 약 44ms 분).
String rxBuf;
bool rxOver = false;
void usbLine() {
  String cmd = rxOver ? String("") : str(rxBuf, "cmd");
  if (cmd == "bus" || cmd == "bx") handleBus(rxBuf);
  else if (cmd.length() == 0) { if (rxBuf.length() > 0 || rxOver) badLines++; }  // 깨진 줄: 버린다(빈 줄은 세지 않는다)
  else { String *s = new String(rxBuf); if (xQueueSend(cmdQ, &s, 0) != pdTRUE) { delete s; badLines++; } }
  rxBuf = ""; rxOver = false;
}
void onUsbRx() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') usbLine();
    else if (c != '\r') { if (rxBuf.length() < 600) rxBuf += c; else rxOver = true; }
  }
}
void usbRxTask(void *) { for (;;) { onUsbRx(); vTaskDelay(1); } }

void setup() {
  Serial.setRxBufferSize(4096);  // begin 앞에서만 바뀐다
  Serial.begin(921600);
  outMu = xSemaphoreCreateRecursiveMutex(); busMu = xSemaphoreCreateMutex(); cmdQ = xQueueCreate(16, sizeof(String *));
  pinMode(TRIG_R, OUTPUT); pinMode(ECHO_R, INPUT);
  pinMode(TRIG_A, OUTPUT); pinMode(ECHO_A, INPUT);
  attachInterruptArg(ECHO_R, echoIsr, &echoR, CHANGE);
  attachInterruptArg(ECHO_A, echoIsr, &echoA, CHANGE);
  xTaskCreatePinnedToCore(usbRxTask, "usbrx", 8192, nullptr, 2, nullptr, 0);  // loop는 core 1
  ledcAttach(SERVO_PIN, 50, 14);
  servoWrite(90);  // 대기 자세(정면)
}

void loop() {
  pollDxl();
  String *s;
  while (xQueueReceive(cmdQ, &s, 0) == pdTRUE) { handle(*s); delete s; }
  if (busOpen && millis() - busLastMs > BUS_SILENCE_MS) {  // PC가 사라졌다: 그 자리에 세우고 닫는다. PC가 open을 다시 보내야 풀린다
    xSemaphoreTake(busMu, portMAX_DELAY);
    if (busOpen && millis() - busLastMs > BUS_SILENCE_MS) { busOpen = false; busHold(); busErr("closed", 0); }  // 잠금 안에서 다시 확인
    xSemaphoreGive(busMu);
  }
  uint32_t now = millis();
  if (!reached(now, lastPingMs + gapMs) || !reached(now, notBeforeMs)) return;
  uint32_t us;
  if (onceLeft > 0) {  // 실측용: 센서 번갈아 n회
    char k = onceK[onceIdx];
    float ang = 0;
    bool hasAng = k == 'r' && dxlAngle(ang);
    int mm = ping(k, onceMax, us);
    emitMeasure(k, mm, us, 0, false, hasAng, ang);
    if (++onceIdx >= (int)onceK.length()) { onceIdx = 0; onceLeft--; }
    if (onceLeft == 0) Serial.println("{\"t\":\"done\"}");
  } else if (mode == STREAM) {
    if (!reached(now, strLast + strPeriodMs)) return;
    strLast = now;
    int mm = ping('a', strMax, us);
    emitMeasure('a', mm, us, 0, false);
  } else if (mode == SWEEP) {
    int a = swAngle;
    float ang = 0;
    bool hasAng = dxlAngle(ang);  // 트리거 직전 값
    int mm = ping('r', swMax, us);
    emitMeasure('r', mm, us, a, true, hasAng, ang);
    swAngle += swDir * swStep;  // 다음 각도를 바로 명령해 두면 서보가 간격 동안 도착해 멈춰 있다
    if (swAngle < swFrom || swAngle > swLast) sweepEnd();
    else servoWrite(swAngle);
  }
}
