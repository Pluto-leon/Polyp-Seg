#!/usr/bin/env python3
"""Local Gradio UI for Kvasir-SEG polyp segmentation inspection and test-set comparison."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polyp_seg.dataset import load_manifest
from polyp_seg.inference import SegInferenceBundle, load_seg_bundle, predict_polyp_mask
from polyp_seg.metrics import compute_binary_counts_python, metrics_from_counts
from polyp_seg.visualize import GT_COLOR, render_mask_overlay


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt or latest.pt")
    parser.add_argument("--config", type=Path, default=None, help="Optional TOML config override")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "kvasir_seg")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args(argv)


def _load_test_choices(data_dir: Path) -> list[str]:
    manifest_file = data_dir / "manifest.json"
    if not manifest_file.is_file():
        return []
    manifest = load_manifest(data_dir)
    return [f"{idx:03d}: {rec.name}" for idx, rec in enumerate(manifest.test)]


def _build_upload_tab(gr: Any, bundle: SegInferenceBundle) -> None:
    with gr.Tab("上傳影像預測"):
        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(label="內視鏡影像", type="pil")
                thresh_in = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="二值化閾值 (Threshold)")
                run_btn = gr.Button("開始分割", variant="primary")
                info_out = gr.Textbox(label="偵測結果摘要", interactive=False)
            with gr.Column(scale=1):
                overlay_out = gr.Image(label="AI 預測疊圖（紅色邊界）", type="pil")
                mask_out = gr.Image(label="二值化遮罩（白=息肉）", type="pil")

        def _on_predict(data: dict[Any, Any]) -> tuple[Any, Any, str]:
            pil_img = data[img_in]
            if pil_img is None:
                return None, None, "請先上傳一張內視鏡影像。"
            pred = predict_polyp_mask(bundle, pil_img, threshold=float(data[thresh_in]))
            summary = f"預估息肉區域佔比：{pred.area_percent:.2f}%（閾值={float(data[thresh_in]):.2f}）"
            return pred.overlay_pil, pred.mask_pil, summary

        run_btn.click(
            fn=_on_predict,
            inputs={img_in, thresh_in},
            outputs=[overlay_out, mask_out, info_out],
        )


def _build_testset_tab(gr: Any, bundle: SegInferenceBundle, *, data_dir: Path) -> None:
    choices = _load_test_choices(data_dir)
    with gr.Tab("測試集對照（原圖 vs 醫師標註 vs AI）"):
        if not choices:
            gr.Markdown(f"在 `{data_dir}` 找不到測試集 manifest，請先執行 `prepare_data.py` 或切換至「上傳影像預測」分頁。")
            return

        with gr.Row():
            sample_dd = gr.Dropdown(choices=choices, value=choices[0], label="選擇 Test 樣本（未參與訓練）")
            thresh_dd = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="閾值 (Threshold)")
            eval_btn = gr.Button("對比此樣本", variant="primary")

        metrics_box = gr.Textbox(label="單張客觀指標（對照醫師標註）", interactive=False)
        with gr.Row():
            orig_view = gr.Image(label="原圖", type="pil")
            gt_view = gr.Image(label="醫師真實標註（綠色）", type="pil")
            pred_view = gr.Image(label="AI 預測結果（紅色）", type="pil")

        def _on_compare(data: dict[Any, Any]) -> tuple[Any, Any, Any, str]:
            import numpy as np
            from PIL import Image

            selected = str(data[sample_dd])
            idx = int(selected.split(":", 1)[0])
            manifest = load_manifest(data_dir)
            rec = manifest.test[idx]
            with Image.open(data_dir / rec.image_rel) as img_f:
                rgb_pil = img_f.convert("RGB")
            with Image.open(data_dir / rec.mask_rel) as mask_f:
                gt_bool = np.asarray(mask_f.convert("L"), dtype=np.uint8) >= 128

            pred = predict_polyp_mask(bundle, rgb_pil, threshold=float(data[thresh_dd]))
            tp, fp, fn = compute_binary_counts_python(
                pred.mask_bool.astype(int).ravel().tolist(),
                gt_bool.astype(int).ravel().tolist(),
            )
            m = metrics_from_counts(tp, fp, fn)
            gt_overlay = render_mask_overlay(
                np.asarray(rgb_pil, dtype=np.uint8),
                gt_bool,
                color=GT_COLOR,
                alpha=0.40,
            )
            summary = (
                f"樣本 {rec.name} | Dice={m.dice:.4f} | IoU={m.iou:.4f} | "
                f"Precision={m.precision:.4f} | Recall={m.recall:.4f} | AI 佔比={pred.area_percent:.2f}%"
            )
            return rgb_pil, gt_overlay, pred.overlay_pil, summary

        eval_btn.click(
            fn=_on_compare,
            inputs={sample_dd, thresh_dd},
            outputs=[orig_view, gt_view, pred_view, metrics_box],
        )


def build_gradio_app(bundle: SegInferenceBundle, *, data_dir: Path) -> Any:
    """Construct two-tab Gradio interface with clinical disclaimer."""
    import gradio as gr

    with gr.Blocks(title="Polyp-Seg (Kvasir-SEG)") as demo:
        gr.Markdown(
            "# Polyp-Seg 腸胃息肉 UNet 影像分割展示\n"
            "> **研究與教學免責聲明**：本系統僅供醫學影像演算法練習與技術研究展示，**不具醫療器材資格，不可作為臨床診斷或治療依據**。"
        )
        _build_upload_tab(gr, bundle)
        _build_testset_tab(gr, bundle, data_dir=data_dir)
    return demo


def main(argv: list[str] | None = None) -> int:
    """Launch local Gradio interface."""
    args = _parse_args(argv)
    bundle = load_seg_bundle(
        args.checkpoint,
        config_path=args.config,
        device=args.device,
    )
    demo = build_gradio_app(bundle, data_dir=args.data_dir)
    demo.launch(server_name="127.0.0.1", server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
