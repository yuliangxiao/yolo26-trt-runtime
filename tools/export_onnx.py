import argparse
from pathlib import Path

from inspect_onnx import inspect_onnx_file, print_report, validate_yolo26_end2end
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="Path to YOLO26 .pt model")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--opset", type=int, default=None)
    return parser.parse_args()


def resolve_exported_path(exported, weights):
    if isinstance(exported, (list, tuple)):
        exported = exported[0] if exported else None
    return Path(exported if exported is not None else Path(weights).with_suffix(".onnx"))


def main():
    args = parse_args()

    model = YOLO(args.weights)

    export_kwargs = {
        "format": "onnx",
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "dynamic": args.dynamic,
        "end2end": True,
        "nms": False,
    }

    if args.opset is not None:
        export_kwargs["opset"] = args.opset

    exported = model.export(**export_kwargs)
    onnx_path = resolve_exported_path(exported, args.weights)

    info = inspect_onnx_file(onnx_path)
    print_report(info)
    errors = validate_yolo26_end2end(info)
    if errors:
        details = "\n".join(f"  - {error}" for error in errors)
        raise RuntimeError(
            "exported ONNX is not a YOLO26 Detect end-to-end model:\n" + details
        )


if __name__ == "__main__":
    main()
