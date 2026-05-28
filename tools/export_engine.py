from ultralytics import YOLO
import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="Path to YOLO26 .pt model")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default=0)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--workspace", type=float, default=None)
    parser.add_argument("--data", default=None, help="Dataset yaml for INT8 calibration")
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.weights)

    export_kwargs = {
        "format": "engine",
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "half": args.half,
        "int8": args.int8,
        "dynamic": args.dynamic,
        "workspace": args.workspace,
        "end2end": True,
        "nms": False,
    }

    if args.data:
        export_kwargs["data"] = args.data

    model.export(**export_kwargs)


if __name__ == "__main__":
    main()
