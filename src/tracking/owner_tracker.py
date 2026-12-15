"""BoT-SORT tracking, owner enrollment, and appearance Re-Identification.""" 

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TrackedPerson:
    """Single tracked person from BoT-SORT."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    is_owner: bool = False

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center_x(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def center_y(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    def contains_point(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass(slots=True)
class TrackingResult:
    """Frame-level tracking output including owner lock state."""

    tracks: list[TrackedPerson]
    owner: TrackedPerson | None
    owner_track_id: int | None
    state: str  # "SEARCHING" | "ENROLLING" | "LOCKED" | "OCCLUDED"
    enrollment_progress: float
    time_since_owner_seen_s: float


def _compute_appearance_embedding(
    frame: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> np.ndarray | None:
    """Compute a normalized upper/lower-body HSV color histogram descriptor."""
    h_img, w_img = frame.shape[:2]
    ix1 = max(0, min(w_img - 1, int(x1)))
    iy1 = max(0, min(h_img - 1, int(y1)))
    ix2 = max(ix1 + 1, min(w_img, int(x2)))
    iy2 = max(iy1 + 1, min(h_img, int(y2)))

    crop = frame[iy1:iy2, ix1:ix2]
    if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
        return None

    # Trim outer 15% horizontally to reduce background bleed
    cw = crop.shape[1]
    margin = int(cw * 0.15)
    if cw - 2 * margin >= 4:
        crop = crop[:, margin : cw - margin]

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mid_y = hsv.shape[0] // 2
    upper = hsv[:mid_y, :]
    lower = hsv[mid_y:, :]

    hist_upper = cv2.calcHist([upper], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
    hist_lower = cv2.calcHist([lower], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()

    vec = np.concatenate([hist_upper, hist_lower]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return vec / norm


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


class OwnerTracker:
    """Tracks people with BoT-SORT, enrolls the owner, and re-acquires across occlusions."""

    def __init__(
        self,
        model_path: str | Path = "models/yolo11n_ncnn_model",
        tracker_config: str | Path = "config/botsort_reid.yaml",
        imgsz: int = 416,
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        enrollment_mode: str = "center_zone",
        center_zone_radius_norm: float = 0.20,
        enrollment_hold_s: float = 2.0,
        reid_similarity_threshold: float = 0.65,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed in the active Python environment."
            ) from exc

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model path '{self.model_path}' not found. "
                "Run 'python scripts/export_ncnn.py' first."
            )

        self.tracker_config = Path(tracker_config)
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.enrollment_mode = enrollment_mode
        self.center_zone_radius_norm = center_zone_radius_norm
        self.enrollment_hold_s = enrollment_hold_s
        self.reid_similarity_threshold = reid_similarity_threshold

        logger.info(
            "Loading YOLO tracker (model=%s, tracker=%s)",
            self.model_path,
            self.tracker_config,
        )
        self._model = YOLO(str(self.model_path), task="detect")

        self._owner_track_id: int | None = None
        self._owner_embedding: np.ndarray | None = None
        self._owner_last_seen_t: float = 0.0

        self._candidate_id: int | None = None
        self._candidate_start_t: float = 0.0
        self._last_tracks: list[TrackedPerson] = []
        self._last_frame: np.ndarray | None = None

    @classmethod
    def from_config(
        cls, config_path: str | Path = "config/settings.yaml"
    ) -> OwnerTracker:
        """Instantiate OwnerTracker from settings.yaml."""
        with Path(config_path).open("r", encoding="utf-8") as fh:
            cfg: dict[str, Any] = yaml.safe_load(fh)

        p_cfg = cfg["perception"]
        t_cfg = cfg["tracking"]
        tracker_yaml = (
            "config/botsort_reid.yaml"
            if t_cfg.get("with_reid", True)
            else "botsort.yaml"
        )
        return cls(
            model_path=p_cfg["model_path"],
            tracker_config=tracker_yaml,
            imgsz=int(p_cfg.get("imgsz", 416)),
            conf_threshold=float(p_cfg.get("conf_threshold", 0.45)),
            iou_threshold=float(p_cfg.get("iou_threshold", 0.45)),
            enrollment_mode=str(t_cfg.get("enrollment_mode", "center_zone")),
            center_zone_radius_norm=float(t_cfg.get("center_zone_radius_norm", 0.20)),
            enrollment_hold_s=float(t_cfg.get("enrollment_hold_s", 2.0)),
            reid_similarity_threshold=float(t_cfg.get("reid_similarity_threshold", 0.65)),
        )

    @property
    def owner_track_id(self) -> int | None:
        return self._owner_track_id

    def reset_enrollment(self) -> None:
        """Clear the locked owner and return to SEARCHING state."""
        self._owner_track_id = None
        self._owner_embedding = None
        self._owner_last_seen_t = 0.0
        self._candidate_id = None
        self._candidate_start_t = 0.0
        logger.info("Owner enrollment reset.")

    def enroll_by_point(self, x: float, y: float) -> bool:
        """Manually lock onto the person whose bounding box contains (x, y)."""
        for track in self._last_tracks:
            if track.contains_point(x, y):
                self._owner_track_id = track.track_id
                self._owner_last_seen_t = time.monotonic()
                if self._last_frame is not None:
                    self._owner_embedding = _compute_appearance_embedding(
                        self._last_frame, track.x1, track.y1, track.x2, track.y2
                    )
                logger.info("Manually enrolled owner track_id=%d", track.track_id)
                return True
        return False

    def update(self, frame: np.ndarray) -> TrackingResult:
        """Run BoT-SORT tracking on `frame` and update owner lock-on/Re-ID."""
        now = time.monotonic()
        self._last_frame = frame

        tracker_arg = (
            str(self.tracker_config)
            if self.tracker_config.exists()
            else "botsort.yaml"
        )
        results = self._model.track(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=[0],
            tracker=tracker_arg,
            persist=True,
            verbose=False,
        )

        tracks = self._extract_tracks(results)
        self._last_tracks = tracks

        # Case 1: No owner enrolled yet
        if self._owner_track_id is None:
            progress = 0.0
            state = "SEARCHING"
            if self.enrollment_mode == "center_zone" and tracks:
                state, progress = self._update_center_enrollment(frame, tracks, now)

            if self._owner_track_id is not None:
                owner = self._mark_owner(tracks, self._owner_track_id)
                return TrackingResult(
                    tracks=tracks,
                    owner=owner,
                    owner_track_id=self._owner_track_id,
                    state="LOCKED",
                    enrollment_progress=1.0,
                    time_since_owner_seen_s=0.0,
                )

            return TrackingResult(
                tracks=tracks,
                owner=None,
                owner_track_id=None,
                state=state,
                enrollment_progress=progress,
                time_since_owner_seen_s=0.0,
            )

        # Case 2: Owner already enrolled — find by track_id
        owner = self._mark_owner(tracks, self._owner_track_id)
        if owner is not None:
            self._owner_last_seen_t = now
            self._refresh_embedding(frame, owner)
            return TrackingResult(
                tracks=tracks,
                owner=owner,
                owner_track_id=self._owner_track_id,
                state="LOCKED",
                enrollment_progress=1.0,
                time_since_owner_seen_s=0.0,
            )

        # Case 3: Owner track_id missing — attempt Re-ID re-acquisition
        reacquired = self._attempt_reid(frame, tracks)
        if reacquired is not None:
            self._owner_track_id = reacquired.track_id
            reacquired.is_owner = True
            self._owner_last_seen_t = now
            logger.info("Re-acquired owner via Re-ID as track_id=%d", reacquired.track_id)
            return TrackingResult(
                tracks=tracks,
                owner=reacquired,
                owner_track_id=self._owner_track_id,
                state="LOCKED",
                enrollment_progress=1.0,
                time_since_owner_seen_s=0.0,
            )

        lost_for_s = max(0.0, now - self._owner_last_seen_t)
        return TrackingResult(
            tracks=tracks,
            owner=None,
            owner_track_id=self._owner_track_id,
            state="OCCLUDED",
            enrollment_progress=1.0,
            time_since_owner_seen_s=lost_for_s,
        )

    def _extract_tracks(self, results: list[Any]) -> list[TrackedPerson]:
        tracks: list[TrackedPerson] = []
        if not results:
            return tracks

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return tracks

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        id_arr = boxes.id.int().cpu().numpy()

        for (x1, y1, x2, y2), conf, tid in zip(xyxy_arr, conf_arr, id_arr):
            tracks.append(
                TrackedPerson(
                    track_id=int(tid),
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    confidence=float(conf),
                )
            )
        return tracks

    def _update_center_enrollment(
        self,
        frame: np.ndarray,
        tracks: list[TrackedPerson],
        now: float,
    ) -> tuple[str, float]:
        h, w = frame.shape[:2]
        cx_img, cy_img = w * 0.5, h * 0.5
        max_dist = self.center_zone_radius_norm * min(w, h)

        best_track: TrackedPerson | None = None
        best_dist = float("inf")
        for tr in tracks:
            dist = float(np.hypot(tr.center_x - cx_img, tr.center_y - cy_img))
            if dist <= max_dist and dist < best_dist:
                best_dist = dist
                best_track = tr

        if best_track is None:
            self._candidate_id = None
            return "SEARCHING", 0.0

        if best_track.track_id != self._candidate_id:
            self._candidate_id = best_track.track_id
            self._candidate_start_t = now
            return "ENROLLING", 0.0

        elapsed = now - self._candidate_start_t
        progress = min(1.0, elapsed / max(0.1, self.enrollment_hold_s))
        if elapsed >= self.enrollment_hold_s:
            self._owner_track_id = best_track.track_id
            self._owner_last_seen_t = now
            self._owner_embedding = _compute_appearance_embedding(
                frame, best_track.x1, best_track.y1, best_track.x2, best_track.y2
            )
            logger.info("Enrolled owner via center-zone: track_id=%d", best_track.track_id)
            return "LOCKED", 1.0

        return "ENROLLING", progress

    @staticmethod
    def _mark_owner(tracks: list[TrackedPerson], owner_id: int) -> TrackedPerson | None:
        for tr in tracks:
            if tr.track_id == owner_id:
                tr.is_owner = True
                return tr
        return None

    def _refresh_embedding(self, frame: np.ndarray, owner: TrackedPerson) -> None:
        emb = _compute_appearance_embedding(
            frame, owner.x1, owner.y1, owner.x2, owner.y2
        )
        if emb is None:
            return
        if self._owner_embedding is None:
            self._owner_embedding = emb
            return
        blended = 0.9 * self._owner_embedding + 0.1 * emb
        norm = float(np.linalg.norm(blended))
        if norm > 1e-6:
            self._owner_embedding = blended / norm

    def _attempt_reid(
        self, frame: np.ndarray, tracks: list[TrackedPerson]
    ) -> TrackedPerson | None:
        if self._owner_embedding is None or not tracks:
            return None

        best_track: TrackedPerson | None = None
        best_sim = -1.0
        for tr in tracks:
            emb = _compute_appearance_embedding(frame, tr.x1, tr.y1, tr.x2, tr.y2)
            if emb is None:
                continue
            sim = _cosine_similarity(self._owner_embedding, emb)
            if sim > best_sim:
                best_sim = sim
                best_track = tr

        if best_track is not None and best_sim >= self.reid_similarity_threshold:
            return best_track
        return None


def _smoke_test() -> None:
    """Interactive Stage 3 preview: center-zone enrollment, click lock-on, and Re-ID."""
    from src.perception.camera import LatestFrameGrabber

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    tracker = OwnerTracker.from_config("config/settings.yaml")
    window_name = "Stage 3 - BoT-SORT Owner Tracker (click person to lock, 'r' reset, 'q' quit)"
    cv2.namedWindow(window_name)

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            tracker.enroll_by_point(float(x), float(y))

    cv2.setMouseCallback(window_name, on_mouse)
    last_frame_id = -1

    with LatestFrameGrabber.from_config("config/settings.yaml") as cam:
        while True:
            packet = cam.read_latest()
            if packet is None or packet.frame_id == last_frame_id:
                time.sleep(0.005)
                continue
            last_frame_id = packet.frame_id

            t0 = time.monotonic()
            res = tracker.update(packet.frame)
            fps = 1.0 / max(1e-6, time.monotonic() - t0)

            vis = packet.frame.copy()
            h, w = vis.shape[:2]

            if res.state in ("SEARCHING", "ENROLLING"):
                radius = int(tracker.center_zone_radius_norm * min(w, h))
                cv2.circle(vis, (w // 2, h // 2), radius, (255, 255, 0), 2)

            for tr in res.tracks:
                p1, p2 = (int(tr.x1), int(tr.y1)), (int(tr.x2), int(tr.y2))
                color = (0, 255, 0) if tr.is_owner else (0, 165, 255)
                tag = f"OWNER ID:{tr.track_id}" if tr.is_owner else f"ID:{tr.track_id}"
                cv2.rectangle(vis, p1, p2, color, 3 if tr.is_owner else 2)
                cv2.putText(
                    vis,
                    f"{tag} ({tr.confidence:.2f})",
                    (p1[0], max(18, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            status = f"State: {res.state}"
            if res.state == "ENROLLING":
                status += f" {int(res.enrollment_progress * 100)}%"
            elif res.state == "OCCLUDED":
                status += f" ({res.time_since_owner_seen_s:.1f}s)"

            cv2.putText(
                vis,
                f"{status} | FPS: {fps:.1f}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            cv2.imshow(window_name, vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                tracker.reset_enrollment()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    _smoke_test()
