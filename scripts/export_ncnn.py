"""Export YOLO11n PyTorch weights to NCNN format for Raspberry Pi 5 deployment.

Run on the Windows RTX 3050 development machine inside the `voice-control`
Conda environment:

    python scripts/export_ncnn.py

This exports `yolo11n.pt` with `imgsz=416` and `half=True` and places the
resulting NCNN model directory at `models/yolo11n_ncnn_model`.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("export_ncnn")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "yolo11n_ncnn_model"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export YOLO11n (.pt) to NCNN format for Raspberry Pi 5."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolo11n.pt",
        help="Path or Ultralytics model name for source PyTorch weights (default: yolo11n.pt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination directory for NCNN model (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="Square input image size for NCNN export (default: 416).",
    )
    parser.add_argument(
        "--half",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable FP16 half-precision export (default: True).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run a dummy inference pass on the exported NCNN model to verify loadability.",
    )
    return parser.parse_args()


def export_to_ncnn(
    weights: str,
    output_dir: Path,
    imgsz: int,
    half: bool,
    verify: bool = False,
) -> Path:
    """Export YOLO weights to NCNN and move them to `output_dir`."""
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependencies. Activate the 'voice-control' Conda environment "
            "and ensure 'ultralytics', 'torch', and 'ncnn' are installed."
        ) from exc

    device_info = (
        f"CUDA ({torch.cuda.get_device_name(0)})"
        if torch.cuda.is_available()
        else "CPU"
    )
    logger.info("Export environment: %s", device_info)
    logger.info(
        "Loading weights=%s | imgsz=%d | half=%s",
        weights,
        imgsz,
        half,
    )

    model = YOLO(weights)
    exported_path = Path(
        model.export(
            format="ncnn",
            imgsz=imgsz,
            half=half,
        )
    ).resolve()

    if not exported_path.exists():
        raise FileNotFoundError(
            f"Ultralytics export reported success, but '{exported_path}' does not exist."
        )

    output_dir = output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    if exported_path != output_dir:
        if output_dir.exists():
            logger.warning("Removing existing NCNN directory at %s", output_dir)
            shutil.rmtree(output_dir)
        shutil.move(str(exported_path), str(output_dir))
        logger.info("Moved exported NCNN model to %s", output_dir)
    else:
        logger.info("Exported NCNN model is already at %s", output_dir)

    if verify:
        logger.info("Verifying exported NCNN model at %s...", output_dir)
        import numpy as np

        ncnn_model = YOLO(str(output_dir), task="detect")
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        ncnn_model.predict(dummy, imgsz=imgsz, classes=[0], verbose=False)
        logger.info("Verification inference succeeded.")

    return output_dir


def main() -> None:
    args = parse_args()
    dest = export_to_ncnn(
        weights=args.weights,
        output_dir=args.output,
        imgsz=args.imgsz,
        half=args.half,
        verify=args.verify,
    )
    logger.info("NCNN export complete: %s", dest)


if __name__ == "__main__":
    main()
