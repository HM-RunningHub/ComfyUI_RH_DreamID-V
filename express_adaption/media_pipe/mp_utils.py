# Copyright 2024-2025 Bytedance Ltd. and/or its affiliates. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# NOTE: adapted for mediapipe >= 0.10.21 (framework/face_geometry layer removed).
# The old bundled fork of mediapipe's tasks `face_landmarker` (face_landmark.py)
# relied on the removed `_framework_bindings` / `face_geometry` protos. We now use
# the public `mediapipe.tasks.python.vision.FaceLandmarker` API directly, and supply
# the canonical 3D face mesh (canonical_face_model.obj, vendored locally) to replace
# the per-frame `mesh3d` that the old face_geometry pipeline used to emit. The canonical
# mesh is constant; the per-frame pose lives in `facial_transformation_matrixes`.
import os
import numpy as np
import cv2
import time
import multiprocessing
import glob

import mediapipe as mp
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    FaceDetector,
    FaceDetectorOptions,
)
from mediapipe.tasks.python.core import base_options as bo
from mediapipe.tasks.python.vision.core import vision_task_running_mode as vtrm

BaseOptions = bo.BaseOptions
VisionTaskRunningMode = vtrm.VisionTaskRunningMode

import insightface
from insightface.app import FaceAnalysis

CUR_DIR = os.path.dirname(__file__)
import folder_paths

# ---------------------------------------------------------------------------
# Canonical face model (constant 3D mesh). Vendored from mediapipe v0.10.33
# (mediapipe/modules/face_geometry/data/canonical_face_model.obj). This replaces
# the `mesh3d` (face_geometry Mesh.vertex_buffer) that the old framework-based
# pipeline produced. Vertices are in canonical metric space; `faces` are the
# triangulation (1-indexed, matching the original `index_buffer + 1`).
# ---------------------------------------------------------------------------
_CANONICAL_MODEL = None


def _load_canonical_model():
    global _CANONICAL_MODEL
    if _CANONICAL_MODEL is not None:
        return _CANONICAL_MODEL
    obj_path = os.path.join(CUR_DIR, "canonical_face_model.obj")
    verts = []
    faces = []
    with open(obj_path) as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                faces.append([int(t.split("/")[0]) for t in line.split()[1:4]])
    verts = np.array(verts, dtype=np.float32)  # (468, 3) metric canonical
    faces = np.array(faces, dtype=np.int64)      # (N, 3) 1-indexed (OBJ)
    _CANONICAL_MODEL = (verts, faces)
    return _CANONICAL_MODEL


class LMKExtractor():
    def __init__(self, FPS=25):
        self.mode = VisionTaskRunningMode.IMAGE
        # FaceLandmarker (new tasks API)
        base_options = BaseOptions(
            model_asset_path=os.path.join(CUR_DIR, "mp_models/face_landmarker_v2_with_blendshapes.task")
        )
        options = FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=self.mode,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )
        self.detector = FaceLandmarker.create_from_options(options)
        self.last_ts = 0
        self.frame_ms = int(1000 / FPS)

        # FaceDetector (used only in VIDEO mode; kept for API parity)
        det_base_options = BaseOptions(
            model_asset_path=os.path.join(CUR_DIR, "mp_models/blaze_face_short_range.tflite")
        )
        det_options = FaceDetectorOptions(
            base_options=det_base_options, running_mode=self.mode
        )
        self.det_detector = FaceDetector.create_from_options(det_options)

        # insightface fallback detector (lazy + fault-tolerant). Only initialized
        # on demand inside the fallback branch, so a missing/corrupt insightface
        # model pack no longer crashes construction and breaks the main mediapipe
        # detection path.
        self.handler = None

        # Constant canonical 3D mesh (replaces face_geometry mesh3d.vertex_buffer)
        canon_xyz, faces = _load_canonical_model()
        self.lmks3d = canon_xyz  # (468, 3)
        self.faces = faces       # (N, 3) 1-indexed

    def _ensure_handler(self):
        """Lazily build the insightface fallback detector.

        Returns the FaceAnalysis instance, or None if it cannot be initialized
        (e.g. the insightface model pack is missing/corrupt). A failing init is
        cached so we don't retry on every frame.
        """
        if self.handler is None:
            try:
                handler = FaceAnalysis(
                    allowed_modules=["detection"],
                    providers=["CPUExecutionProvider"],
                    root=os.path.join(folder_paths.models_dir, "insightface"),
                )
                handler.prepare(ctx_id=0, det_size=(640, 640))
                self.handler = handler
            except Exception as e:  # noqa: BLE001 - degrade gracefully
                print("insightface init failed:", e)
                self.handler = False  # sentinel: do not retry
        return self.handler if self.handler else None

    def __call__(self, img, det_thresh=0.5):
        frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        t0 = time.time()

        do_insightface = False

        if self.mode == VisionTaskRunningMode.VIDEO:
            det_result = self.det_detector.detect(image)
            if len(det_result.detections) != 1:
                return None
            self.last_ts += self.frame_ms
            try:
                detection_result = self.detector.detect_for_video(
                    image, timestamp_ms=self.last_ts
                )
            except Exception:
                return None
        elif self.mode == VisionTaskRunningMode.IMAGE:
            # det_result = self.det_detector.detect(image)
            # if len(det_result.detections) != 1:
            #     return None
            try:
                detection_result = self.detector.detect(image)
                # Check if detection failed (no face landmarks)
                if not detection_result.face_landmarks:
                    raise Exception("No face detected by mediapipe")
            except Exception:
                # mediapipe direct detection failed -> try insightface fallback
                handler = self._ensure_handler()
                if handler is None:
                    print("insightface unavailable, cannot use fallback detector")
                    return None
                # Set detection threshold for insightface
                if hasattr(handler, "det_model") and handler.det_model is not None:
                    handler.det_model.det_thresh = det_thresh
                faces = handler.get(frame)
                if len(faces) < 1:
                    return None
                h_orig, w_orig = frame.shape[:2]
                face = sorted(
                    faces,
                    key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]),
                    reverse=True,
                )[0]
                x1, y1, x2, y2 = face.bbox.astype(int)
                box_w = x2 - x1
                box_h = y2 - y1
                padding = 0.4

                cx1 = max(0, int(x1 - box_w * padding))
                cy1 = max(0, int(y1 - box_h * padding))
                cx2 = min(w_orig, int(x2 + box_w * padding))
                cy2 = min(h_orig, int(y2 + box_h * padding))

                roi_img = frame[cy1:cy2, cx1:cx2]
                roi_h, roi_w = roi_img.shape[:2]
                roi_img_contiguous = np.ascontiguousarray(roi_img)

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=roi_img_contiguous)
                try:
                    do_insightface = True
                    detection_result = self.detector.detect(mp_image)
                    # Check if detection failed (no face landmarks)
                    if not detection_result.face_landmarks:
                        raise Exception("No face detected in ROI by mediapipe")
                    # rescale 2D landmarks from ROI coords back to full-image coords
                    for landmark in detection_result.face_landmarks[0]:
                        landmark.x = (landmark.x * roi_w + cx1) / w_orig
                        landmark.y = (landmark.y * roi_h + cy1) / h_orig
                except Exception:
                    print("still can not detect face")
                    return None

        bs_list = detection_result.face_blendshapes
        if len(bs_list) == 1:
            bs = bs_list[0]
            bs_values = []
            for index in range(len(bs)):
                bs_values.append(bs[index].score)
            bs_values = bs_values[1:]  # remove neutral
            trans_mat = detection_result.facial_transformation_matrixes[0]
            face_landmarks_list = detection_result.face_landmarks
            face_landmarks = face_landmarks_list[0]
            lmks = []
            for index in range(len(face_landmarks)):
                x = face_landmarks[index].x
                y = face_landmarks[index].y
                z = face_landmarks[index].z
                lmks.append([x, y, z])
            lmks = np.array(lmks)

            # lmks3d / faces come from the constant canonical model (see note above).
            # The per-frame pose is carried by `trans_mat` and applied downstream
            # in project_points_with_trans().
            return {
                "lmks": lmks,
                "lmks3d": self.lmks3d,
                "trans_mat": trans_mat,
                "faces": self.faces,
                "bs": bs_values,
            }
        else:
            print("multiple faces in the image")
            return None
