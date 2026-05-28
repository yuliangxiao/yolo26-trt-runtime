import argparse
import ast
from pathlib import Path
import sys


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True, help="Path to exported ONNX model")
    parser.add_argument(
        "--require-yolo26-end2end",
        action="store_true",
        help="Fail unless the ONNX is a YOLO26 Detect end-to-end export",
    )
    return parser.parse_args()


def shape_to_string(shape):
    return "[" + ", ".join(str(dim) for dim in shape) + "]"


def import_onnx():
    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError("onnx package is required. Install it with: python -m pip install onnx") from exc
    return onnx


def tensor_shape(value_info):
    tensor_type = value_info.type.tensor_type
    return [
        dim.dim_value if dim.dim_value > 0 else dim.dim_param if dim.dim_param else "?"
        for dim in tensor_type.shape.dim
    ]


def tensor_dtype(onnx, value_info):
    elem_type = value_info.type.tensor_type.elem_type
    return onnx.TensorProto.DataType.Name(elem_type)


def graph_inputs(model):
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    return [value_info for value_info in model.graph.input if value_info.name not in initializer_names]


def metadata_dict(model):
    return {item.key: item.value for item in model.metadata_props}


def parse_export_args(metadata):
    args_text = metadata.get("args", "")
    if not args_text:
        return {}
    try:
        parsed = ast.literal_eval(args_text)
    except (SyntaxError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def is_valid_end2end_output_shape(shape):
    if len(shape) == 2:
        return shape == [300, 6]
    if len(shape) != 3:
        return False
    batch, rows, cols = shape
    return (batch == 1 or isinstance(batch, str)) and rows == 300 and cols == 6


def inspect_onnx_file(path):
    onnx = import_onnx()
    model = onnx.load(str(path))
    metadata = metadata_dict(model)

    inputs = [
        {
            "name": value_info.name,
            "shape": tensor_shape(value_info),
            "dtype": tensor_dtype(onnx, value_info),
        }
        for value_info in graph_inputs(model)
    ]
    outputs = [
        {
            "name": value_info.name,
            "shape": tensor_shape(value_info),
            "dtype": tensor_dtype(onnx, value_info),
        }
        for value_info in model.graph.output
    ]

    return {
        "metadata": metadata,
        "export_args": parse_export_args(metadata),
        "inputs": inputs,
        "outputs": outputs,
    }


def print_report(info):
    metadata = info["metadata"]
    print("metadata:")
    for key in ("description", "task", "end2end", "args"):
        print(f"  {key}: {metadata.get(key, '')}")

    print("inputs:")
    for item in info["inputs"]:
        print(f"  name: {item['name']}")
        print(f"  shape: {shape_to_string(item['shape'])}")
        print(f"  dtype: {item['dtype']}")

    print("outputs:")
    for item in info["outputs"]:
        print(f"  name: {item['name']}")
        print(f"  shape: {shape_to_string(item['shape'])}")
        print(f"  dtype: {item['dtype']}")


def validate_yolo26_end2end(info):
    metadata = info["metadata"]
    export_args = info["export_args"]
    outputs = info["outputs"]
    errors = []

    description = metadata.get("description", "")
    if "yolo26" not in description.lower():
        errors.append(f"metadata description is not YOLO26: {description or '<empty>'}")

    task = metadata.get("task", "")
    if task != "detect":
        errors.append(f"metadata task is not detect: {task or '<empty>'}")

    end2end = metadata.get("end2end", "")
    if end2end.strip().lower() != "true":
        errors.append(f"metadata end2end is not True: {end2end or '<empty>'}")

    if export_args.get("nms") is True:
        errors.append("export args contain nms=True; YOLO26 end-to-end should use nms=False")

    if len(outputs) != 1:
        errors.append(f"expected exactly one output tensor, got {len(outputs)}")
    elif not is_valid_end2end_output_shape(outputs[0]["shape"]):
        errors.append(
            "expected YOLO26 end-to-end output shape [1, 300, 6], "
            f"got {shape_to_string(outputs[0]['shape'])}"
        )

    return errors


def main():
    args = parse_args()
    path = Path(args.onnx)
    if not path.exists():
        raise RuntimeError(f"ONNX file not found: {path}")

    info = inspect_onnx_file(path)
    print_report(info)

    if args.require_yolo26_end2end:
        errors = validate_yolo26_end2end(info)
        if errors:
            print("validation: failed")
            for error in errors:
                print(f"  - {error}")
            return 1
        print("validation: passed")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
