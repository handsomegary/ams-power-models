# 數位 LDO（DLDO）與 2:1 切換電容（SC）DC-DC 行為模型

## 目的
在畫電晶體之前，先用 Python 行為模型弄清楚：
- DLDO：負載階躍的電壓下陷（droop）與恢復時間、穩態極限環（limit cycle）漣波、控制器靜態電流造成的電流效率損失，分別被什麼限制。
- SC 轉換器：輸出阻抗的慢切換極限（SSL）與快切換極限（FSL）、效率對負載與切換頻率的關係、漣波，以及簡單的頻率調變（PFM）穩壓迴路。
並由此得到可以拿去做電晶體設計的規格目標。

## 執行方式
```bash
cd dldo_sc_dcdc
python3 -m unittest discover -s tests   # 15 個測試
python3 sweeps.py                       # 約 15 秒，產生 results.json 與 figures/*.png
```
只需要 numpy 與 matplotlib（不使用 scipy）。

## 模型
**DLDO（`simulate_dldo`）**
- N 個相同的 PMOS 功率開關。每個導通單元可選 `resistive`（線性區，I = Gu·(Vin−Vout)，預設）或 `current`（理想電流源，I = Iu）。
- 輸出節點為 Cout 加負載電流。時脈 Fclk 的每個上升緣，比較器取樣 Vout，控制器更新導通單元數 n：
  - `1bit`：雙向移位暫存器，Vout<Vref 則 n+1，否則 n−1；
  - `multibit`：3-bit 快閃 ADC（LSB 5 mV），n += k·code（k = 2 單元/LSB）。
- 兩個時脈緣之間 n 固定，ODE 用解析解（指數或線性）精確推進，沒有時間步長誤差。
- 控制器能量 = 每週期固定能量 E_fixed + 每次單元切換的閘極電荷 Cg·Vin²，換算成靜態電流 Iq，電流效率 η_I = Iload/(Iload+Iq)。
- 一階 droop 估計（電流源單元、步階對齊時脈緣）：ΔV ≈ ΔI/(f·C) + ΔI²/(2·Iu·f·C)。

**SC 2:1 串並聯（`simulate_sc`）**
- 相位 1：Vin–S1–Cfly–S2–Vout（串聯充電）；相位 2：Cfly 經 S3、S4 與 Vout 並聯。50 % 工作週期，每個開關電阻 Rsw。
- 以自寫的矩陣指數（scaling & squaring）求每個相位的精確仿射映射，再直接解週期穩態（不必模擬上千個週期）。
- 教科書結果：R_SSL = 1/(4·Cfly·fsw)，R_FSL = 2·Rsw；本拓撲在 Cout→∞ 時的精確解 R_out = 1/(4·Cfly·fsw·tanh(1/(4·fsw·τ)))，τ = 2·Rsw·Cfly。
- 效率：導通損耗（I²·Rout）+ 底板寄生 α·Cfly·Vout²·fsw + 開關閘極驅動 4·Cg·Vdrv²·fsw，Cg = (Rsw·Cg 優值)/Rsw。
- PFM（`simulate_sc_pfm`）：比較器以 fcmp = 1 GHz 取樣，Vout<Vref 時才切換相位，所以最高 fsw = fcmp/2。

## 假設（所有預設值都是 28 nm 等級的典型「估計值」，不是量測值，也不是出自特定論文）
| 參數 | 預設 | 說明 |
|---|---|---|
| DLDO Vin / Vref | 1.0 V / 0.9 V | 估計 |
| 單元數 N | 64 | 估計 |
| 單元電導 Gu | 1 mS（100 mV 壓差時 100 µA） | 估計 |
| Cout | 1 nF（晶片上去耦電容） | 估計 |
| Fclk | 500 MHz | 估計 |
| 控制器每週期能量 | 150 fJ + 每次切換 5 fF·Vin² | 估計 |
| SC Vin | 2.0 V（理想輸出 1.0 V） | 估計 |
| Cfly / Cout | 1 nF / 2 nF | 估計（約 0.1 mm² MOS 電容） |
| Rsw | 1 Ω / 開關 | 估計 |
| 底板寄生比 α | 5 %（MOS 電容） | 估計 |
| Rsw·Cg 優值 | 2 ps，Vdrv = 1 V | 估計 |

## 主要結果（本次執行的數字，見 `results.json`）
**DLDO**（負載 0.5 → 2.5 mA，Fclk 500 MHz，Cout 1 nF，圖 1–3）
- 1-bit、線性區單元：droop 33.4 mV，恢復約 190 ns；3-bit ADC 控制器：droop 13.3 mV。電流源單元的 1-bit：droop 46.2 mV（一階公式估計 44 mV，誤差約 5 %），之後出現 88 mV 峰對峰、不衰減的振盪——1-bit 積分器加上純電容負載是雙積分器，沒有阻尼；線性區 PMOS 的自我調節（Vout 下降→電流增加）才提供阻尼。
- droop 與 Fclk 成反比：1-bit 在 100 MHz 為 78 mV、1 GHz 為 15.4 mV；3-bit 分別為 32 mV、9.6 mV。代價是 Iq：100 MHz 時 16 µA，1 GHz 時 161 µA，0.5 mA 負載的電流效率由 96.9 % 掉到 75.7 %（圖 2）。
- 穩態漣波：負載剛好在兩個單元電流中間時，n 只在 k、k+1 間切換（週期 2），漣波 = 0.5·Iu/(f·C) = 0.1 mV（測試驗證）。但對多數負載值，極限環會進入高階模式，漣波約 2.8 mV（約 14 倍）；迴路多 1、2 個週期延遲時，中位漣波由 0.21 mV 增為 2.61、4.45 mV（圖 3 右）。在固定負載電流下增加 N（更細的量化）可降低漣波，但提高 Fclk 的效果比 Iu/(f·C) 預測的小，因為極限環模式階數會隨 f 增加（圖 3 左）。

**SC 2:1**（圖 4–7）
- 切換模擬與精確 tanh 公式在 1 MHz–5 GHz 全範圍吻合（測試誤差 < 0.5 %）；SSL 與 FSL 交會頻率 1/(8·Rsw·Cfly) = 125 MHz，100 MHz 時 R_out = 2.95 Ω（R_SSL 2.5 Ω、R_FSL 2 Ω）。Cout 只有 2 nF 時，低頻下平均 R_out 比公式小（例如 1 MHz 時 173 Ω 對 250 Ω），因為輸出電容參與電荷分享。
- 效率峰值約 80 %（2–30 mA，最佳 fsw 分別為 4.6、23、67 MHz），100 mA 時降到 72 %（187 MHz）。峰值高度主要由底板寄生 α 與內在比 Vout/(Vin/2) 決定，而不是負載；隨負載調整 fsw，可在 0.4–40 mA 都保持約 80 %（圖 5）。
- 漣波：低頻時接近 SSL 估計 I/(2·f·(Cout+Cfly))；進入 FSL 後下降得更快（圖 6）。
- PFM 穩壓到 0.9 V：負載 5→40 mA 時最低 0.894 V，穩態漣波約 11 mV，等效 fsw 由約 15 MHz 自動升到 150 MHz。輕載時每次切換都把較高電壓的 Cfly 倒進輸出，平均值偏高（0.918 V）、漣波約 32 mV。效率在 1–40 mA 為 76–80 %，60 mA 時 fsw 撞到 fcmp/2 = 500 MHz 上限，效率降到 63 %（上限 Vout/(Vin/2) = 90 %）（圖 7）。

## 限制（沒有模擬的部分）
- PMOS 單元用固定電導或固定電流，沒有 Vgs/Vds 相依、溫度、製程角或單元失配；沒有 Vin 漣波（PSRR）。
- 比較器只有偏移與高斯雜訊，沒有亞穩態、回踢（kickback）與時脈抖動；控制器能量是單一估計值。
- SC 開關為線性電阻，沒有非重疊時間、本體二極體、閘極驅動上升時間、交錯（多相）與 ESR/ESL；底板與閘極損耗以解析式加上，沒有進入切換模擬。
- PFM 的比較器能量（50 fJ）與 fcmp 是估計；沒有做 PFM/PWM 模式切換或多比例（2:1/3:2）重組。
- 只做 2:1 串並聯一種拓撲（Dickson、梯形、串並聯 3:1 等的 a_c、a_r 向量需另外推）。

## 走向電晶體層級的下一步
1. 在 28 nm 以 Spectre 做單一 PMOS 單元的 I–V 掃描，取代 `gu` 為查表（Vgs、Vds、角落），重跑 droop 與極限環。
2. 依圖 2 的取捨挑 Fclk 與控制器架構（例如粗/細兩段或事件驅動），把 droop 規格（例如 < 30 mV @ 2 mA/ns 階躍）換算成 Iu、N、Cout。
3. 設計 StrongARM 比較器，量測偏移、雜訊與每次比較能量，代回 `cmp_offset`、`cmp_noise`、`e_fixed`。
4. SC：用 PDK 的 MOS/MIM 電容密度與底板比、開關的 Ron·Cg 實際值更新 `alpha_bp`、`ron_cg`，重新找最佳 fsw，再做 transient 驗證 R_out 與效率曲線。
5. 在 Spectre 中以 Verilog-A 版本的控制器加上電晶體開關做閉迴路暫態，與本模型的 droop/漣波數字對照。
