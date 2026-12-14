import argparse
import dataclasses
import glob
import math
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Mapping, Optional, Tuple, Union

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.framework.formats import landmark_pb2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from landmark_topology import FACEMESH_CONNECTION as FACEMESH_FULL
from landmark_topology import all_landmarks_idx as all_landmark_idx
from landmark_topology import content_landmark_idx, pose_landmark_idx

parser = argparse.ArgumentParser()
parser.add_argument("--process_num", type=int, default=6)
parser.add_argument("--dataset_video_root", type=str, required=True)
parser.add_argument("--output_sketch_root", type=str, default="data/sketches")
parser.add_argument("--output_face_root", type=str, default="data/faces")
parser.add_argument("--output_landmark_root", type=str, default="data/landmarks")

args = parser.parse_args()

input_mp4_root = args.dataset_video_root
output_sketch_root = args.output_sketch_root
output_face_root = args.output_face_root
output_landmark_root = args.output_landmark_root


_PRESENCE_THRESHOLD = 0.5
_VISIBILITY_THRESHOLD = 0.5
_BGR_CHANNELS = 3

WHITE_COLOR = (224, 224, 224)
RED_COLOR = (0, 0, 255)


@dataclasses.dataclass
class DrawingSpec:
    color: Tuple[int, int, int] = WHITE_COLOR
    thickness: int = 2
    circle_radius: int = 2


def _normalized_to_pixel_coordinates(
    normalized_x: float, normalized_y: float, image_width: int, image_height: int
) -> Union[None, Tuple[int, int]]:
    """Converts normalized value pair to pixel coordinates."""

    def is_valid_normalized_value(value: float) -> bool:
        return (value > 0 or math.isclose(0, value)) and (value < 1 or math.isclose(1, value))

    if not (is_valid_normalized_value(normalized_x) and is_valid_normalized_value(normalized_y)):
        return None
    x_px = min(math.floor(normalized_x * image_width), image_width - 1)
    y_px = min(math.floor(normalized_y * image_height), image_height - 1)
    return x_px, y_px


def draw_landmarks(
    image: np.ndarray,
    landmark_list: landmark_pb2.NormalizedLandmarkList,
    connections: Optional[List[Tuple[int, int]]] = None,
    landmark_drawing_spec: Union[DrawingSpec, Mapping[int, DrawingSpec]] = DrawingSpec(color=RED_COLOR),
    connection_drawing_spec: Union[DrawingSpec, Mapping[Tuple[int, int], DrawingSpec]] = DrawingSpec(),
):
    """Draw visible connections in place using MediaPipe landmark indices."""
    if not landmark_list:
        return
    if image.shape[2] != _BGR_CHANNELS:
        raise ValueError("Input image must contain three channel bgr data.")
    image_rows, image_cols, _ = image.shape
    idx_to_coordinates = {}
    for idx, landmark in enumerate(landmark_list.landmark):
        if (landmark.HasField("visibility") and landmark.visibility < _VISIBILITY_THRESHOLD) or (
            landmark.HasField("presence") and landmark.presence < _PRESENCE_THRESHOLD
        ):
            continue
        landmark_px = _normalized_to_pixel_coordinates(landmark.x, landmark.y, image_cols, image_rows)
        if landmark_px:
            idx_to_coordinates[idx] = landmark_px
    if connections:
        num_landmarks = len(landmark_list.landmark)
        for connection in connections:
            start_idx = connection[0]
            end_idx = connection[1]
            if not (0 <= start_idx < num_landmarks and 0 <= end_idx < num_landmarks):
                raise ValueError(
                    f"Landmark index is out of range. Invalid connection "
                    f"from landmark #{start_idx} to landmark #{end_idx}."
                )
            if start_idx in idx_to_coordinates and end_idx in idx_to_coordinates:
                drawing_spec = (
                    connection_drawing_spec[connection]
                    if isinstance(connection_drawing_spec, Mapping)
                    else connection_drawing_spec
                )
                cv2.line(
                    image,
                    idx_to_coordinates[start_idx],
                    idx_to_coordinates[end_idx],
                    drawing_spec.color,
                    drawing_spec.thickness,
                )


mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh
drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)


def process_video_file(mp4_path):
    with mp_face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5
    ) as face_mesh:
        video_stream = cv2.VideoCapture(mp4_path)
        fps = round(video_stream.get(cv2.CAP_PROP_FPS))
        if fps != 25:
            print(mp4_path, " fps is not 25!!!")
            exit()
        frames = []
        while 1:
            still_reading, frame = video_stream.read()
            if not still_reading:
                video_stream.release()
                break
            frames.append(frame)

        for frame_idx, full_frame in enumerate(frames):
            h, w = full_frame.shape[0], full_frame.shape[1]
            results = face_mesh.process(cv2.cvtColor(full_frame, cv2.COLOR_BGR2RGB))
            if not results.multi_face_landmarks:
                continue
            face_landmarks = results.multi_face_landmarks[0]

            x_min = 999
            x_max = -999
            y_min = 999
            y_max = -999
            pose_landmarks, content_landmarks = [], []
            for idx, landmark in enumerate(face_landmarks.landmark):
                if idx in all_landmark_idx:
                    if landmark.x < x_min:
                        x_min = landmark.x
                    if landmark.x > x_max:
                        x_max = landmark.x

                    if landmark.y < y_min:
                        y_min = landmark.y
                    if landmark.y > y_max:
                        y_max = landmark.y
                if idx in pose_landmark_idx:
                    pose_landmarks.append((idx, landmark.x, landmark.y))
                if idx in content_landmark_idx:
                    content_landmarks.append((idx, landmark.x, landmark.y))
            x_min = max(x_min - 5 / w, 0)
            x_max = min(x_max + 5 / w, 1)
            y_min = max(y_min - 5 / h, 0)
            y_max = min(y_max + 5 / h, 1)
            face_frame = cv2.resize(
                full_frame[int(y_min * h) : int(y_max * h), int(x_min * w) : int(x_max * w)], (128, 128)
            )

            pose_landmarks = [
                (idx, (x - x_min) / (x_max - x_min), (y - y_min) / (y_max - y_min))
                for idx, x, y in pose_landmarks
            ]
            content_landmarks = [
                (idx, (x - x_min) / (x_max - x_min), (y - y_min) / (y_max - y_min))
                for idx, x, y in content_landmarks
            ]
            for idx, x, y in pose_landmarks + content_landmarks:
                face_landmarks.landmark[idx].x = x
                face_landmarks.landmark[idx].y = y
            result_dict = {}
            result_dict["pose_landmarks"] = pose_landmarks
            result_dict["content_landmarks"] = content_landmarks
            out_dir = os.path.join(output_landmark_root, "/".join(mp4_path[:-4].split("/")[-2:]))
            os.makedirs(out_dir, exist_ok=True)
            np.save(os.path.join(out_dir, str(frame_idx)), result_dict)

            h_new = (y_max - y_min) * h
            w_new = (x_max - x_min) * w
            annotated_image = np.zeros(
                (int(h_new * 128 / min(h_new, w_new)), int(w_new * 128 / min(h_new, w_new)), 3)
            )
            draw_landmarks(
                image=annotated_image,
                landmark_list=face_landmarks,
                connections=FACEMESH_FULL,
                connection_drawing_spec=drawing_spec,
            )
            annotated_image = cv2.resize(annotated_image, (128, 128))

            out_dir = os.path.join(output_sketch_root, "/".join(mp4_path[:-4].split("/")[-2:]))
            os.makedirs(out_dir, exist_ok=True)
            cv2.imwrite(os.path.join(out_dir, str(frame_idx) + ".png"), annotated_image)

            out_dir = os.path.join(output_face_root, "/".join(mp4_path[:-4].split("/")[-2:]))
            os.makedirs(out_dir, exist_ok=True)
            cv2.imwrite(os.path.join(out_dir, str(frame_idx) + ".png"), face_frame)


def mp_handler(mp4_path):
    try:
        process_video_file(mp4_path)
    except KeyboardInterrupt:
        exit(0)
    except:
        traceback.print_exc()


def main():
    print("looking up videos.... ")
    mp4_list = glob.glob(input_mp4_root + "/*/*.mp4")
    print("total videos :", len(mp4_list))

    process_num = args.process_num
    print("process_num: ", process_num)
    p_frames = ThreadPoolExecutor(process_num)
    futures_frames = [p_frames.submit(mp_handler, mp4_path) for mp4_path in mp4_list]
    _ = [r.result() for r in tqdm(as_completed(futures_frames), total=len(futures_frames))]
    print("complete task!")


if __name__ == "__main__":
    main()
