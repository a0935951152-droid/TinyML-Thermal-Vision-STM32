# 🔥 TinyML Thermal Vision on STM32
**基於 STM32 與 PyTorch 的極限邊緣熱成像視覺辨識系統 (TinyML)**

本專案展示了真正的 **End-to-End (端到端) TinyML 落地能力**。
從源頭的熱成像數據採集、Python/PyTorch 模型訓練，一路到將 AI 模型轉換並部署至資源極度受限的 STM32 微控制器 (Bare-metal 環境) 上執行推論。

## 🛠️ 技術堆疊 (Tech Stack)
* **硬體端 (Edge Device):** STM32 微控制器, MLX90640 (32x24 像素熱成像感測器)
* **韌體開發 (Firmware):** C/C++, PlatformIO
* **AI 訓練端 (Training):** Python, PyTorch, OpenCV

## 📂 核心架構與源碼導覽 (Architecture)
本儲存庫專注於核心原始碼，分為「AI 訓練端」與「MCU 推論端」：

### 1. AI 模型訓練管線 (Python)
* `roi_auto.py` / `split_roi_dataset.py`: 自動化熱成像 ROI (感興趣區域) 擷取與資料集建立。
* `train_pytorch_detector.py`: 基於 PyTorch 構建輕量化神經網路，針對 MLX90640 低解析度影像進行特徵萃取與分類訓練。
* `observe_best.py` / `view.py`: 訓練結果視覺化與模型驗證。

### 2. 嵌入式推論實作 (C/C++ on STM32)
* `platformio.ini`: PlatformIO 環境配置與依賴函式庫設定。
* `src/` & `include/`: 包含 MLX90640 I2C 底層驅動、主控邏輯，以及將訓練好之神經網路權重轉譯為 C 陣列進行極限推論 (Inference) 的演算法實作。
* `lib/`: 自定義或移植之硬體驅動函式庫。

## 💡 專案亮點 (Key Highlights)
* **極限算力壓榨：** 在沒有作業系統 (RTOS/Linux) 的裸機 (Bare-metal) 條件下，利用 C 語言實現矩陣運算，成功將 PyTorch 模型塞入僅有幾十/幾百 KB RAM 的微控制器中。
* **軟硬兼施 (Software-Hardware Co-design)：** 完美打通了從「感測器物理訊號 -> Python 資料清洗與深度學習 -> C++ 邊緣推論」的完整 AIoT 數據流。