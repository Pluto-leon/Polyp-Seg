# Polyp-Seg 設計文件（Kvasir-SEG 腸胃息肉 UNet 分割）

> **研究與教育聲明**：本專案僅作為醫學影像分割演算法實作練習與技術展示，不具醫療器材資格，不可用於臨床診斷或治療決策。

---

## 1. 專案目標與架構決策

- **任務定義**：對腸胃內視鏡 RGB 影像進行二元像素級語意分割（Binary Semantic Segmentation），預測每個像素屬於息肉（Polyp）的機率。
- **為何採用 Pretrained ResNet34-UNet？**
  - `Kvasir-SEG` 總計只有 1,000 張成對影像與遮罩；在千張級距的小型醫療資料集上，使用 ImageNet 預訓練的 **ResNet34** 作為 UNet 編碼器進行遷移學習（Transfer Learning），搭配對稱多尺度 Skip-Connection 解碼器，比完全隨機初始化更快收斂且邊界精準。
  - 所有影像與遮罩統一縮放至 `256×256`（`ResNet34` 總下採樣倍率 32 倍，輸出特徵為 `8×8`，各層級解析度整除對齊）。

---

## 2. 資料集與防洩漏切分設計

- **資料來源**：Hugging Face `kowndinya23/Kvasir-SEG`（共 1,000 筆；原始資料集為 `train: 880`、`validation: 120`，欄位為 `name`、`image`、`annotation`）。
- **嚴格三向切分（`train / val / test`）**：
  - 將原始 `train (880)` 以固定隨機種子 `seed = 42` 切分為 **`train (780)`** 與 **`val (100)`**（用於訓練過程挑選最佳 `best.pt`）。
  - 將原始 `validation (120)` 完整保留為未參與訓練與調參的獨立 **`test (120)`** 測試集，最終指標以該測試集為準。
- **JPEG 遮罩二值化處理**：
  - 該資料集的 `annotation` 欄位採 JPEG 格式儲存，邊界處可能出現壓縮灰階中間值（`0..255`）。前處理先以 `bilinear`（或 `nearest`）縮放遮罩至 `256×256` 灰階後，固定以 **`>= 128`** 二值化為 `{0, 255}` 乾淨遮罩，避免將壓縮雜訊當作軟標籤。

---

## 3. 訓練策略（針對小資料集與不平衡前景）

- **資料增強（空間同步）**：對 `(image, mask)` 同步套用隨機水平翻轉、垂直翻轉與 90° 倍數旋轉（內視鏡鏡頭無固定朝向，旋轉與翻轉皆具幾何合理性），並僅對影像本身施加輕微亮度／對比度擾動。
- **混合損失函數**：`0.5 × BCEWithLogitsLoss + 0.5 × SoftDiceLoss`
  - 息肉常僅佔整張影像的小部分面積，加入 Soft Dice Loss 可直接優化前後景重疊率，防止模型只靠預測全黑背景衝高 pixel accuracy。
- **評估指標**：以像素閾值 `0.5` 計算每張影像平均 **Dice（F1）**、**IoU（Jaccard）**、**Precision** 與 **Recall（Sensitivity）**。
- **RTX 3060 12GB 友善設計**：
  - 資料前處理後以 PNG 存於 `data/kvasir_seg/`（僅數十 MB），訓練時預設預載進 32GB 系統記憶體中（`num_workers = 0`），避免 Windows 多進程啟動開銷與硬碟 I/O 瓶頸。
  - 支援 `bf16` 混合精度（Ampere 原生）與自動預覽圖輸出（原圖、醫師標註、AI 預測疊圖並排）。
