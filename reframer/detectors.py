"""Face and object subject detection using MediaPipe, OpenCV, and YOLOv8."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from ultralytics import YOLO

from reframer.config import DEFAULT_MODELS_DIR, Detection, ReframeConfig


class FaceDetectorWrapper:
    """Detects faces via MediaPipe FaceDetector with OpenCV Haar fallback."""

    def __init__(
        self,
        models_dir: Path = DEFAULT_MODELS_DIR,
        min_confidence: float = 0.45,
    ) -> None:
        self.min_confidence = min_confidence
        self._mp_detector: Optional[vision.FaceDetector] = None
        self._haar = None

        model_path = Path(models_dir) / "blaze_face_short_range.tflite"
        if model_path.exists():
            options = vision.FaceDetectorOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                min_detection_confidence=min_confidence,
            )
            self._mp_detector = vision.FaceDetector.create_from_options(options)
        else:
            haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if haar_path.exists():
                self._haar = cv2.CascadeClassifier(str(haar_path))

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Return face Detection objects in pixel coordinates."""
        h, w = frame_bgr.shape[:2]
        detections: list[Detection] = []

        if self._mp_detector is not None:
            rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._mp_detector.detect(mp_image)
            for det in result.detections:
                bbox = det.bounding_box
                x1 = float(max(0, bbox.origin_x))
                y1 = float(max(0, bbox.origin_y))
                x2 = float(min(w, bbox.origin_x + bbox.width))
                y2 = float(min(h, bbox.origin_y + bbox.height))
                if x2 <= x1 or y2 <= y1:
                    continue
                score = float(det.categories[0].score) if det.categories else 0.8
                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        label="face",
                        category="face",
                        confidence=score,
                    )
                )
            return detections

        if self._haar is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = self._haar.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24)
            )
            for fx, fy, fw, fh in faces:
                detections.append(
                    Detection(
                        bbox=(float(fx), float(fy), float(fx + fw), float(fy + fh)),
                        label="face",
                        category="face",
                        confidence=0.75,
                    )
                )
        return detections

    def close(self) -> None:
        if self._mp_detector is not None:
            self._mp_detector.close()
            self._mp_detector = None


class ObjectDetectorWrapper:
    """Detects people and salient objects using Ultralytics YOLOv8 (PyTorch)."""

    def __init__(
        self,
        models_dir: Path = DEFAULT_MODELS_DIR,
        min_confidence: float = 0.35,
        class_weights: Optional[dict[str, float]] = None,
    ) -> None:
        self.min_confidence = min_confidence
        self.class_weights = class_weights or {"person": 1.0}
        model_path = Path(models_dir) / "yolov8n.pt"
        self.model = YOLO(str(model_path) if model_path.exists() else "yolov8n.pt")

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run YOLO inference and return filtered person/object detections."""
        results = self.model(frame_bgr, conf=self.min_confidence, verbose=False)
        if not results:
            return []

        res = results[0]
        names = res.names
        detections: list[Detection] = []
        if res.boxes is None:
            return detections

        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        cls_ids = res.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(xyxy, confs, cls_ids):
            label = str(names.get(int(cls_id), f"class_{cls_id}"))
            if label != "person" and label not in self.class_weights:
                continue
            category = "person" if label == "person" else "object"
            detections.append(
                Detection(
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    label=label,
                    category=category,
                    confidence=float(conf),
                )
            )
        return detections


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-6 else 0.0


class SubjectDetector:
    """Unified multi-modal subject detector combining face and object detectors."""

    def __init__(self, config: ReframeConfig) -> None:
        self.config = config
        self.face_detector = FaceDetectorWrapper(
            models_dir=config.models_dir,
            min_confidence=config.face_confidence,
        )
        self.object_detector: Optional[ObjectDetectorWrapper] = None
        if config.enable_yolo:
            self.object_detector = ObjectDetectorWrapper(
                models_dir=config.models_dir,
                min_confidence=config.yolo_confidence,
                class_weights=config.class_weights,
            )

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Detect faces, people, and salient objects in a single BGR frame."""
        face_dets = self.face_detector.detect(frame_bgr)
        obj_dets: list[Detection] = []
        if self.object_detector is not None:
            obj_dets = self.object_detector.detect(frame_bgr)

            h, w = frame_bgr.shape[:2]
            for p_det in obj_dets:
                if p_det.category != "person":
                    continue
                px1, py1, px2, py2 = p_det.bbox
                pw, ph = px2 - px1, py2 - py1
                if pw < 32 or ph < 48:
                    continue
                rx1 = max(0, int(px1 - 0.1 * pw))
                ry1 = max(0, int(py1 - 0.1 * ph))
                rx2 = min(w, int(px2 + 0.1 * pw))
                ry2 = min(h, int(py1 + 0.55 * ph))
                if rx2 - rx1 < 24 or ry2 - ry1 < 24:
                    continue

                already_has_face = any(
                    rx1 <= fd.center[0] <= rx2 and ry1 <= fd.center[1] <= ry2
                    for fd in face_dets
                )
                if already_has_face:
                    continue

                roi_faces = self.face_detector.detect(frame_bgr[ry1:ry2, rx1:rx2])
                for rf in roi_faces:
                    gx1, gy1, gx2, gy2 = (
                        rf.bbox[0] + rx1,
                        rf.bbox[1] + ry1,
                        rf.bbox[2] + rx1,
                        rf.bbox[3] + ry1,
                    )
                    cand_box = (gx1, gy1, gx2, gy2)
                    if not any(_box_iou(cand_box, existing.bbox) > 0.35 for existing in face_dets):
                        face_dets.append(
                            Detection(
                                bbox=cand_box,
                                label="face",
                                category="face",
                                confidence=rf.confidence,
                            )
                        )

        return face_dets + obj_dets

    def close(self) -> None:
        self.face_detector.close()
