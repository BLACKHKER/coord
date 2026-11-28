from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from world.pixel_pick_test import load_params

WINDOW_NAME = "World calibration check"


def project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def draw_axes(image, intrinsic, distortion, rotation, translation, length):
    """使用 X_camera = R @ X_world + T 及原始畸变模型绘制坐标轴。"""
    points = np.array([
        [0, 0, 0],
        [length, 0, 0],
        [0, length, 0],
        [0, 0, length],
    ], dtype=np.float64)
    camera_points = (rotation @ points.T + translation).T
    if np.any(camera_points[:, 2] <= 0):
        raise ValueError("Origin or axis endpoint is behind the camera; check R/T or reduce --axis-length-cm")

    # 采样每根轴，使畸变明显时的轴线也符合原始图像上的投影。
    distances = np.linspace(0, length, 64)
    canvas = image.copy()
    for axis, (label, color) in enumerate([
        ("X", (0, 0, 255)),
        ("Y", (0, 255, 0)),
        ("Z", (255, 0, 0)),
    ]):
        world_line = np.zeros((len(distances), 3), dtype=np.float64)
        world_line[:, axis] = distances
        pixels, _ = cv2.projectPoints(
            world_line, rotation, translation, intrinsic, distortion
        )
        if not np.isfinite(pixels).all() or np.abs(pixels).max() > 1e8:
            raise ValueError("Axis projection is out of range; check calibration and axis length")
        line = np.rint(pixels).astype(np.int32).reshape(-1, 2)
        cv2.polylines(canvas, [line], False, color, 3, cv2.LINE_AA)
        endpoint = tuple(int(value) for value in line[-1])
        cv2.circle(canvas, endpoint, 4, color, -1, cv2.LINE_AA)
        cv2.putText(canvas, label, (endpoint[0] + 6, endpoint[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    origin = tuple(int(value) for value in line[0])
    cv2.circle(canvas, origin, 5, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, "O", (origin[0] + 6, origin[1] + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def save_image(path: Path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Cannot save image to {path}")
    print(f"Saved {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", default="csv/world_params.csv", help="9x3 CSV containing K, distortion, R and T")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", help="Original image at calibration resolution")
    source.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--width", type=int, default=640, help="Camera calibration width (default 640)")
    parser.add_argument("--height", type=int, default=480, help="Camera calibration height (default 480)")
    parser.add_argument("--axis-length-cm", type=float, default=50, help="Length of each axis in cm (default 50)")
    parser.add_argument("--unit", choices=["mm", "cm", "m"], default="mm", help="World coordinate / T unit in CSV (default mm)")
    parser.add_argument("--output", default="image/world_axes.jpg", help="Annotated image output, also used by S in live preview")
    parser.add_argument("--no-display", action="store_true", help="Save image without opening a window (requires --image)")
    args = parser.parse_args()
    if not np.isfinite(args.axis_length_cm) or args.axis_length_cm <= 0:
        parser.error("--axis-length-cm must be finite and positive")
    if min(args.width, args.height) <= 0:
        parser.error("--width and --height must be positive")
    if args.no_display and not args.image:
        parser.error("--no-display requires --image")

    params_path = project_path(args.params)
    if not params_path.is_file():
        raise FileNotFoundError(f"Calibration CSV does not exist: {params_path}. Use --params to select an existing file.")
    try:
        intrinsic, distortion, rotation, translation = load_params(str(params_path))
    except (IndexError, ValueError) as error:
        raise ValueError("Expected a world_params CSV with 9 rows and 3 columns (K, distortion, R, T)") from error
    if not all(np.isfinite(values).all() for values in (intrinsic, distortion, rotation, translation)):
        raise ValueError("Calibration contains non-finite values")
    if intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
        raise ValueError("Calibration focal lengths must be positive")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-3):
        raise ValueError("CSV R must be a valid world-to-camera rotation matrix")
    length = args.axis_length_cm * {"mm": 10, "cm": 1, "m": 0.01}[args.unit]
    output = project_path(args.output)
    print(f"Axes X=red Y=green Z=blue; length={args.axis_length_cm:g} cm ({length:g} {args.unit})")
    print("Use the original calibration resolution and camera pose. Q/Esc exits; S saves.")

    capture = None
    try:
        if args.image:
            image = cv2.imread(str(project_path(args.image)))
            if image is None:
                raise FileNotFoundError(f"Cannot read image: {project_path(args.image)}")
        else:
            capture = cv2.VideoCapture(args.camera)
            if not capture.isOpened():
                raise RuntimeError(f"Cannot open camera {args.camera}")
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

        if not args.no_display:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        while True:
            if capture is not None:
                success, image = capture.read()
                if not success:
                    raise RuntimeError("Cannot read camera frame")
                if image.shape[:2] != (args.height, args.width):
                    raise RuntimeError(f"Camera returned {image.shape[1]}x{image.shape[0]}, expected {args.width}x{args.height}")
            canvas = draw_axes(image, intrinsic, distortion, rotation, translation, length)
            if args.no_display:
                save_image(output, canvas)
                break
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("s"):
                save_image(output, canvas)
    finally:
        if capture is not None:
            capture.release()
        if not args.no_display:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)
