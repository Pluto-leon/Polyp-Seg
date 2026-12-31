# Polyp-Seg（腸胃鏡息肉 UNet 醫學影像分割）

> **重要免責聲明（使用前必讀）**
> 本專案僅供深度學習演算法學習與研究實驗展示使用，**不具備任何醫療器材認證或臨床診斷效力，嚴禁將模型輸出用於真實醫療判斷、篩檢結論或治療決策**。

一個針對消費級 GPU（RTX 3060 12GB + 32GB RAM）設計的二元醫學影像分割小專案：以 ImageNet 預訓練 **ResNet34** 作為 **U-Net** 編碼器，搭配對稱 Skip-Connection 解碼器與 `BCE + Soft Dice` 混合損失，在公開的 `kowndinya23/Kvasir-SEG` 腸胃鏡息肉資料集上學習框出息肉區域。

---

## 專案特色

- **透明清晰的 PyTorch U-Net 實作**：不使用不透明的第三方模型黑箱封裝，完整呈現 ResNet34 多尺度編碼器、雙線性上採樣與 Skip Connection 解碼器（`src/polyp_seg/model.py`）。
- **嚴格切分 `train / val / test`**：將原始 `train (880)` 切為 `train (780)` + `val (100)` 用於挑選最佳 `best.pt`，並將原始 `validation (120)` 完整保留作為未參與訓練／調參的獨立 `test (120)` 測試集。
- **處理醫療資料常見坑點**：
  - 將 JPEG 壓縮邊界遮罩以閾值 `>= 128` 清洗為二值 `{0, 255}` 遮罩；
  - 空間同步資料增強（水平／垂直翻轉、90° 旋轉）與混合 `BCE + Soft Dice` 損失應對小前景面積不平衡；
  - 評估時同時報告 **Dice、IoU、Precision 與 Recall（Sensitivity）**，並輸出最佳／最差案例對比圖供錯誤分析。
- **Windows 本機訓練友善**：全資料集預先存為 `256×256` PNG（數十 MB），訓練時直接預載進 RAM（`num_workers = 0`），無多進程卡頓。

---

## 實測結果與限制（RTX 3060 12GB）

使用 `configs/resnet34_unet.toml`（`256×256`、`40 epochs`、`threshold = 0.5`）訓練後，於未參與訓練與調參的 **`test` 測試集（`n = 120`）** 實測結果如下：

| 評估指標 | Test Set (`n = 120`) |
|---|---|
| **Dice (F1)** | `0.8818` |
| **IoU (Jaccard)** | `0.8149` |
| **Precision** | `0.8956` |
| **Recall (Sensitivity)** | `0.9107` |

**已知限制：**
- 目前僅於單一資料集（`Kvasir-SEG`）內部切分測試，尚未進行跨院、跨內視鏡設備的外部泛化驗證。
- 從 `outputs/eval/test_worst_cases.png` 誤差檢查可見，遇強反光區域、極小扁平息肉或邊界模糊處仍可能發生誤判或漏判。

---

## 專案結構

```text
polyp-seg/
├── DESIGN.md                     # 架構、切分與損失設計文件
├── configs/
│   ├── smoke_test.toml           # 幾分鐘快速驗證管線設定
│   └── resnet34_unet.toml        # RTX 3060 正式訓練設定（40 epochs）
├── src/polyp_seg/
│   ├── config.py                 # TOML 設定讀取與驗證
│   ├── transforms.py             # 確定性切分、遮罩二值化清洗與同步增強
│   ├── dataset.py                # PNG 清單驗證與 RAM 預載 Dataset
│   ├── model.py                  # ResNet34-UNet 模型實作
│   ├── metrics.py                # 混淆矩陣、Dice / IoU / Precision / Recall 與 BCE+Dice 損失
│   ├── visualize.py              # 半透明輪廓疊圖與 3 格對比圖輸出
│   └── inference.py              # CLI 與 WebUI 共用推論封裝
├── scripts/
│   ├── prepare_data.py           # 下載 kowndinya23/Kvasir-SEG 並匯出 train/val/test
│   ├── train.py                  # 訓練主程式（BF16、存 best.pt/latest.pt 與每幾輪對比預覽）
│   ├── evaluate.py               # 獨立 test 集評估與 best/worst 錯誤案例圖
│   └── predict.py                # 單張或資料夾影像推論腳本
├── app.py                        # 本機 Gradio 介面（支援上傳圖片 & Test 集與醫師標註同框對比）
└── tests/                        # 單元測試
```

---

## 快速開始（Windows / Linux 本機）

### 1. 建立虛擬環境並安裝依賴

先依本機 CUDA 版本安裝成對的 `torch` 與 `torchvision`（例如 CUDA 12.4）：

```powershell
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Windows cmd:        .venv\Scripts\activate.bat
# Linux / macOS:      source .venv/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
```

### 2. 執行單元測試（先確認環境與張量流程正常）

```powershell
python -m unittest discover -s tests -v
```

### 3. 準備 Kvasir-SEG 資料集並開始訓練

全量下載與匯出 1,000 張 `256×256` PNG 通常只需 1～2 分鐘：

```powershell
python scripts/prepare_data.py --config configs/resnet34_unet.toml
python scripts/train.py --config configs/resnet34_unet.toml
```

訓練期間會在 `checkpoints/resnet34_unet/previews/` 定期輸出 `原圖 | 醫師標註(綠) | AI 預測(紅)` 三格對比圖；若需中斷後接續，可用：

```powershell
python scripts/train.py --config configs/resnet34_unet.toml --resume auto
```

### 4. 在獨立測試集評估並檢視最差案例

```powershell
python scripts/evaluate.py --checkpoint checkpoints/resnet34_unet/best.pt --config configs/resnet34_unet.toml
```

輸出結果與 `test_best_cases.png` / `test_worst_cases.png` 會存於 `outputs/eval/`。

### 5. 開啟互動介面或單張推論

```powershell
# 啟動本機 Gradio 介面（支援直接切換 120 張測試圖對照醫師標註並算 Dice/IoU）
python app.py --checkpoint checkpoints/resnet34_unet/best.pt

# 或 CLI 對單張圖／資料夾預測
python scripts/predict.py --checkpoint checkpoints/resnet34_unet/best.pt --input path/to/image.jpg
```

---

## 資料來源、引用與授權說明

### 1. 本專案程式碼與倉庫內容
- 本倉庫僅包含專案原始碼、設定檔、測試與文件（透過 `.gitignore` 排除 `data/`、`checkpoints/`、`outputs/` 與 `.venv/`，**不包含資料集影像檔與訓練後權重**）。
- 本倉庫目前尚未於根目錄附加 `LICENSE` 檔（依預設保留著作權利）；若希望將自行撰寫之程式以開源形式釋出，可於 GitHub 根目錄補上 `MIT` 或 `Apache-2.0` 授權檔（需留意即使程式碼採 MIT，下方資料集條款仍獨立適用）。

### 2. 資料集使用條款與強制引用（Kvasir-SEG）
- 本專案透過 Hugging Face `kowndinya23/Kvasir-SEG` 取得 **Kvasir-SEG** 息肉分割資料集（由 Simula Research Laboratory 等研究機構釋出）。
- **授權限制**：依據原資料集授權條款，Kvasir-SEG **僅限於研究與教育用途（Research & Educational Purposes）**；未經原版權方事前書面許可，**禁止用於任何商業用途**。若後續將此資料集訓練之權重或實驗結果公開發布，均須遵守相同限制並正式引用原論文：

```bibtex
@inproceedings{jha2020kvasir,
  title={Kvasir-seg: A segmented polyp dataset},
  author={Jha, Debesh and Smedsrud, Pia H and Riegler, Michael A and Halvorsen, P{\aa}l and de Lange, Thomas and Johansen, Dag and Johansen, H{\aa}vard D},
  booktitle={MultiMedia Modeling: 26th International Conference, MMM 2020, Daejeon, South Korea, January 5--8, 2020, Proceedings, Part II 26},
  pages={451--462},
  year={2020},
  publisher={Springer}
}
```

### 3. 預訓練編碼器與第三方套件
- **預訓練權重**：`ResNet34` 編碼器初始權重由 `torchvision` 於執行訓練時從官方來源載入，遵循 `torchvision` / PyTorch（BSD-3-Clause）與對應預訓練模型授權條款；ImageNet 權重僅供研究／一般特徵遷移使用。
- **第三方 Python 套件**：`torch`、`torchvision`、`datasets`、`numpy`、`pillow`、`tqdm`、`gradio` 皆由使用者透過 `requirements.txt` 自行安裝，各自遵循其所屬開源授權。
