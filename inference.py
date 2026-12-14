import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import face_alignment
import mediapipe as mp
import numpy as np
import torch
from tqdm import tqdm

from draw_landmark import draw_landmarks
from landmark_topology import (
    FACEMESH_CONNECTION,
    all_landmarks_idx,
    content_landmark_idx,
    ori_sequence_idx,
    pose_landmark_idx,
)
from models import Landmark_generator_mamba as Landmark_transformer
from models import Renderer, audio


def get_ffmpeg_bin():
    env_ffmpeg = os.path.join(os.path.dirname(sys.executable), "ffmpeg")
    if os.path.isfile(env_ffmpeg):
        return env_ffmpeg
    return shutil.which("ffmpeg") or "ffmpeg"


FFMPEG_BIN = get_ffmpeg_bin()


def run_ffmpeg(args):
    try:
        subprocess.run([FFMPEG_BIN, *args], check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as e:
        output = e.stdout.decode("utf-8", errors="replace") if e.stdout else ""
        raise RuntimeError("ffmpeg failed:\n{}".format(output)) from e


parser = argparse.ArgumentParser()
parser.add_argument("--input", "--input_template_video", required=True)
parser.add_argument("--audio", required=True)
parser.add_argument("--output_dir", default="outputs")
parser.add_argument("--static", type=bool, default=False, help=argparse.SUPPRESS)
parser.add_argument("--landmark_gen_checkpoint_path", "--stage1", required=True)
parser.add_argument("--renderer_checkpoint_path", "--stage2", required=True)
parser.add_argument("--output_path_file", help="Optional text file for the generated video path")
device = "cuda" if torch.cuda.is_available() else "cpu"
args = parser.parse_args()
if not os.path.isfile(args.landmark_gen_checkpoint_path):
    raise FileNotFoundError("landmark checkpoint does not exist: {}".format(args.landmark_gen_checkpoint_path))
if not os.path.isfile(args.renderer_checkpoint_path):
    raise FileNotFoundError("renderer checkpoint does not exist: {}".format(args.renderer_checkpoint_path))
if not torch.cuda.is_available():
    raise RuntimeError("Inference requires CUDA.")

ref_img_N = 25
Nl = 15
T = 5
mel_step_size = 16
img_size = 128

mp_face_mesh = mp.solutions.face_mesh
drawing_spec = mp.solutions.drawing_utils.DrawingSpec(thickness=1, circle_radius=1)
fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, device=device)
lip_index = [0, 17]
landmark_gen_checkpoint_path = args.landmark_gen_checkpoint_path
renderer_checkpoint_path = args.renderer_checkpoint_path
output_dir = args.output_dir
workspace = tempfile.TemporaryDirectory(prefix="gmhm_")
temp_dir = workspace.name
os.makedirs(output_dir, exist_ok=True)
input_video_path = args.input
input_audio_path = args.audio

print(
    "landmark_Path:"
    + landmark_gen_checkpoint_path
    + "\n"
    + "render_Path:"
    + renderer_checkpoint_path
    + "\n"
    + "video_Path:"
    + input_video_path
    + "\n"
    + "audio_Path:"
    + input_audio_path
    + "\n"
)

full_face_landmark_sequence = [
    *list(range(0, 4)),
    *list(range(21, 25)),
    *list(range(25, 91)),
    *list(range(4, 21)),
    *list(range(91, 131)),
]


outfile_path = os.path.join(output_dir, f"{Path(args.input).stem}_{Path(args.audio).stem}.mp4")


def swap_masked_region(target_img, src_img, mask):
    """Blend the generated face into the frame with a softened contour mask."""
    mask_img = cv2.GaussianBlur(mask, (21, 21), 11)
    mask1 = mask_img / 255
    mask1 = np.tile(np.expand_dims(mask1, axis=2), (1, 1, 3))
    img = src_img * mask1 + target_img * (1 - mask1)
    return img.astype(np.uint8)


def merge_face_contour_only(src_frame, generated_frame, face_region_coord, fa):
    input_img = src_frame
    y1, y2, x1, x2 = 0, 0, 0, 0
    if face_region_coord is not None:
        y1, y2, x1, x2 = face_region_coord
        input_img = src_frame[y1:y2, x1:x2]
    preds = fa.get_landmarks(input_img)[0]
    if face_region_coord is not None:
        preds += np.array([x1, y1])
    lm_pts = preds.astype(int)
    contour_idx = list(range(0, 17)) + list(range(17, 27))[::-1]
    contour_pts = lm_pts[contour_idx]
    mask_img = np.zeros((src_frame.shape[0], src_frame.shape[1], 1), np.uint8)
    cv2.fillConvexPoly(mask_img, contour_pts, 255)
    img = swap_masked_region(src_frame, generated_frame, mask=mask_img)
    return img


def _load(checkpoint_path):
    if device == "cuda":
        checkpoint = torch.load(checkpoint_path)
    else:
        checkpoint = torch.load(checkpoint_path, map_location=lambda storage, loc: storage)
    return checkpoint


def load_model(model, path):
    print("Load checkpoint from: {}".format(path))
    checkpoint = _load(path)
    s = checkpoint["state_dict"]
    new_s = {}
    for k, v in s.items():
        if k[:6] == "module":
            new_k = k[len("module.") :] if k.startswith("module.") else k
        else:
            new_k = k
        new_s[new_k] = v
    model.load_state_dict(new_s)
    model = model.to(device)
    return model.eval()


class LandmarkDict(dict):
    def __init__(self, idx, x, y):
        self["idx"] = idx
        self["x"] = x
        self["y"] = y

    def __getattr__(self, name):
        try:
            return self[name]
        except:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self[name] = value


print(" landmark_generator_model loaded from : ", landmark_gen_checkpoint_path)
print(" renderer loaded from : ", renderer_checkpoint_path)
landmark_generator_model = load_model(
    model=Landmark_transformer(
        T=T,
        d_model=512,
        nlayers=4,
        nhead=4,
        dim_feedforward=1024,
        dropout=0.1,
        graph_hidden=256,
        graph_depth=3,
        graph_dropout=0.05,
        mamba_d_state=32,
        mamba_d_conv=4,
        mamba_expand=2,
        head_dropout=0.05,
        residual_scale=0.25,
        use_ref_residual=True,
        attn_gate_init=-2.0,
    ),
    path=landmark_gen_checkpoint_path,
)
renderer = load_model(model=Renderer(), path=renderer_checkpoint_path)

print("Reading video frames ... from", input_video_path)
if not os.path.isfile(input_video_path):
    raise ValueError("the input video file does not exist")
elif Path(input_video_path).suffix.lower() in [".jpg", ".png", ".jpeg"]:
    fps = 25
    ori_background_frames = [cv2.imread(input_video_path)]
else:
    video_stream = cv2.VideoCapture(input_video_path)
    fps = video_stream.get(cv2.CAP_PROP_FPS)
    if fps != 25:
        print(" input video fps:", fps, ",converting to 25fps...")
        run_ffmpeg(["-y", "-i", input_video_path, "-r", "25", "{}/temp_25fps.avi".format(temp_dir)])
        input_video_path = "{}/temp_25fps.avi".format(temp_dir)
        video_stream.release()
        video_stream = cv2.VideoCapture(input_video_path)
        fps = video_stream.get(cv2.CAP_PROP_FPS)
    assert fps == 25

    ori_background_frames = []
    while 1:
        still_reading, frame = video_stream.read()
        if not still_reading:
            video_stream.release()
            break
        ori_background_frames.append(frame)
input_vid_len = len(ori_background_frames)

if not input_audio_path.endswith(".wav"):
    run_ffmpeg(["-y", "-i", input_audio_path, "-strict", "-2", "{}/temp.wav".format(temp_dir)])
    input_audio_path = "{}/temp.wav".format(temp_dir)
wav = audio.load_wav(input_audio_path, 16000)
mel = audio.melspectrogram(wav)
mel_chunks = []
mel_idx_multiplier = 80.0 / fps
mel_chunk_idx = 0
while 1:
    start_idx = int(mel_chunk_idx * mel_idx_multiplier)
    if start_idx + mel_step_size > len(mel[0]):
        break
    mel_chunks.append(mel[:, start_idx : start_idx + mel_step_size])
    mel_chunk_idx += 1

boxes = []
lip_dists = []
face_crop_results = []
all_pose_landmarks, all_content_landmarks = [], []
with mp_face_mesh.FaceMesh(
    static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5
) as face_mesh:
    for frame_idx, full_frame in enumerate(ori_background_frames):
        h, w = full_frame.shape[0], full_frame.shape[1]
        results = face_mesh.process(cv2.cvtColor(full_frame, cv2.COLOR_BGR2RGB))
        if not results.multi_face_landmarks:
            raise NotImplementedError
        face_landmarks = results.multi_face_landmarks[0]

        dx = face_landmarks.landmark[lip_index[0]].x - face_landmarks.landmark[lip_index[1]].x
        dy = face_landmarks.landmark[lip_index[0]].y - face_landmarks.landmark[lip_index[1]].y
        dist = np.linalg.norm((dx, dy))
        lip_dists.append((frame_idx, dist))

        x_min, x_max, y_min, y_max = 999, -999, 999, -999
        for idx, landmark in enumerate(face_landmarks.landmark):
            if idx in all_landmarks_idx:
                if landmark.x < x_min:
                    x_min = landmark.x
                if landmark.x > x_max:
                    x_max = landmark.x
                if landmark.y < y_min:
                    y_min = landmark.y
                if landmark.y > y_max:
                    y_max = landmark.y
        plus_pixel = 5
        x_min = max(x_min - plus_pixel / w, 0)
        x_max = min(x_max + plus_pixel / w, 1)

        y_min = max(y_min - plus_pixel / h, 0)
        y_max = min(y_max + plus_pixel / h, 1)
        y1, y2, x1, x2 = int(y_min * h), int(y_max * h), int(x_min * w), int(x_max * w)
        boxes.append([y1, y2, x1, x2])
    boxes = np.array(boxes)

    face_crop_results = [
        [image[y1:y2, x1:x2], (y1, y2, x1, x2)] for image, (y1, y2, x1, x2) in zip(ori_background_frames, boxes)
    ]

    for frame_idx, full_frame in enumerate(ori_background_frames):
        h, w = full_frame.shape[0], full_frame.shape[1]
        results = face_mesh.process(cv2.cvtColor(full_frame, cv2.COLOR_BGR2RGB))
        if not results.multi_face_landmarks:
            raise ValueError("not detect face in some frame!")
        face_landmarks = results.multi_face_landmarks[0]

        pose_landmarks, content_landmarks = [], []
        for idx, landmark in enumerate(face_landmarks.landmark):
            if idx in pose_landmark_idx:
                pose_landmarks.append((idx, w * landmark.x, h * landmark.y))
            if idx in content_landmark_idx:
                content_landmarks.append((idx, w * landmark.x, h * landmark.y))

        y_min, y_max, x_min, x_max = face_crop_results[frame_idx][1]
        pose_landmarks = [
            [idx, (x - x_min) / (x_max - x_min), (y - y_min) / (y_max - y_min)] for idx, x, y in pose_landmarks
        ]
        content_landmarks = [
            [idx, (x - x_min) / (x_max - x_min), (y - y_min) / (y_max - y_min)]
            for idx, x, y in content_landmarks
        ]
        all_pose_landmarks.append(pose_landmarks)
        all_content_landmarks.append(content_landmarks)


def get_smoothened_landmarks(all_landmarks, windows_T=1):
    for i in range(len(all_landmarks)):
        if i + windows_T > len(all_landmarks):
            window = all_landmarks[len(all_landmarks) - windows_T :]
        else:
            window = all_landmarks[i : i + windows_T]
        for j in range(len(all_landmarks[i])):
            all_landmarks[i][j][1] = np.mean([frame_landmarks[j][1] for frame_landmarks in window])
            all_landmarks[i][j][2] = np.mean([frame_landmarks[j][2] for frame_landmarks in window])
    return all_landmarks


all_pose_landmarks = get_smoothened_landmarks(all_pose_landmarks, windows_T=1)
all_content_landmarks = get_smoothened_landmarks(all_content_landmarks, windows_T=1)


# Sample references across the observed range of lip openings.
dists_sorted = sorted(lip_dists, key=lambda x: x[1])
lip_dist_idx = np.asarray([idx for idx, dist in dists_sorted])

Nl_idxs = [lip_dist_idx[int(i)] for i in torch.linspace(0, input_vid_len - 1, steps=Nl)]
Nl_pose_landmarks, Nl_content_landmarks = [], []
for reference_idx in Nl_idxs:
    frame_pose_landmarks = all_pose_landmarks[reference_idx]
    frame_content_landmarks = all_content_landmarks[reference_idx]
    Nl_pose_landmarks.append(frame_pose_landmarks)
    Nl_content_landmarks.append(frame_content_landmarks)

Nl_pose = torch.zeros((Nl, 2, 74))
Nl_content = torch.zeros((Nl, 2, 57))
for idx in range(Nl):
    Nl_pose_landmarks[idx] = sorted(
        Nl_pose_landmarks[idx], key=lambda land_tuple: ori_sequence_idx.index(land_tuple[0])
    )
    Nl_content_landmarks[idx] = sorted(
        Nl_content_landmarks[idx], key=lambda land_tuple: ori_sequence_idx.index(land_tuple[0])
    )

    Nl_pose[idx, 0, :] = torch.FloatTensor(
        [Nl_pose_landmarks[idx][i][1] for i in range(len(Nl_pose_landmarks[idx]))]
    )
    Nl_pose[idx, 1, :] = torch.FloatTensor(
        [Nl_pose_landmarks[idx][i][2] for i in range(len(Nl_pose_landmarks[idx]))]
    )
    Nl_content[idx, 0, :] = torch.FloatTensor(
        [Nl_content_landmarks[idx][i][1] for i in range(len(Nl_content_landmarks[idx]))]
    )
    Nl_content[idx, 1, :] = torch.FloatTensor(
        [Nl_content_landmarks[idx][i][2] for i in range(len(Nl_content_landmarks[idx]))]
    )
Nl_content = Nl_content.unsqueeze(0)
Nl_pose = Nl_pose.unsqueeze(0)

ref_img_idx = [int(lip_dist_idx[int(i)]) for i in torch.linspace(0, input_vid_len - 1, steps=ref_img_N)]
ref_imgs = [face_crop_results[idx][0] for idx in ref_img_idx]
ref_img_pose_landmarks, ref_img_content_landmarks = [], []
for idx in ref_img_idx:
    ref_img_pose_landmarks.append(all_pose_landmarks[idx])
    ref_img_content_landmarks.append(all_content_landmarks[idx])

ref_img_pose = torch.zeros((ref_img_N, 2, 74))
ref_img_content = torch.zeros((ref_img_N, 2, 57))

for idx in range(ref_img_N):
    ref_img_pose_landmarks[idx] = sorted(
        ref_img_pose_landmarks[idx], key=lambda land_tuple: ori_sequence_idx.index(land_tuple[0])
    )
    ref_img_content_landmarks[idx] = sorted(
        ref_img_content_landmarks[idx], key=lambda land_tuple: ori_sequence_idx.index(land_tuple[0])
    )
    ref_img_pose[idx, 0, :] = torch.FloatTensor(
        [ref_img_pose_landmarks[idx][i][1] for i in range(len(ref_img_pose_landmarks[idx]))]
    )
    ref_img_pose[idx, 1, :] = torch.FloatTensor(
        [ref_img_pose_landmarks[idx][i][2] for i in range(len(ref_img_pose_landmarks[idx]))]
    )

    ref_img_content[idx, 0, :] = torch.FloatTensor(
        [ref_img_content_landmarks[idx][i][1] for i in range(len(ref_img_content_landmarks[idx]))]
    )
    ref_img_content[idx, 1, :] = torch.FloatTensor(
        [ref_img_content_landmarks[idx][i][2] for i in range(len(ref_img_content_landmarks[idx]))]
    )

ref_img_full_face_landmarks = torch.cat([ref_img_pose, ref_img_content], dim=2).cpu().numpy()
ref_img_sketches = []
for frame_idx in range(ref_img_full_face_landmarks.shape[0]):
    full_landmarks = ref_img_full_face_landmarks[frame_idx]
    h, w = ref_imgs[frame_idx].shape[0], ref_imgs[frame_idx].shape[1]
    drawn_sketech = np.zeros((int(h * img_size / min(h, w)), int(w * img_size / min(h, w)), 3))
    mediapipe_format_landmarks = [
        LandmarkDict(
            ori_sequence_idx[full_face_landmark_sequence[idx]], full_landmarks[0, idx], full_landmarks[1, idx]
        )
        for idx in range(full_landmarks.shape[1])
    ]
    drawn_sketech = draw_landmarks(
        drawn_sketech,
        mediapipe_format_landmarks,
        connections=FACEMESH_CONNECTION,
        connection_drawing_spec=drawing_spec,
    )
    drawn_sketech = cv2.resize(drawn_sketech, (img_size, img_size))
    ref_img_sketches.append(drawn_sketech)
ref_img_sketches = (
    torch.FloatTensor(np.asarray(ref_img_sketches) / 255.0).cuda().unsqueeze(0).permute(0, 1, 4, 2, 3)
)
ref_imgs = [cv2.resize(face.copy(), (img_size, img_size)) for face in ref_imgs]
ref_imgs = torch.FloatTensor(np.asarray(ref_imgs) / 255.0).unsqueeze(0).permute(0, 1, 4, 2, 3).cuda()

frame_h, frame_w = ori_background_frames[0].shape[:-1]
out_stream = cv2.VideoWriter(
    "{}/result.avi".format(temp_dir), cv2.VideoWriter_fourcc(*"DIVX"), fps, (frame_w * 2, frame_h)
)


input_mel_chunks_len = len(mel_chunks)
input_frame_sequence = torch.arange(input_vid_len).tolist()
# Alternate playback directions when the audio outlasts the template.
num_of_repeat = input_mel_chunks_len // input_vid_len + 1
input_frame_sequence = input_frame_sequence + list(reversed(input_frame_sequence))
input_frame_sequence = input_frame_sequence * ((num_of_repeat + 1) // 2)


for batch_idx, batch_start_idx in tqdm(
    enumerate(range(0, input_mel_chunks_len - 2, 1)), total=len(range(0, input_mel_chunks_len - 2, 1))
):
    T_input_frame, T_ori_face_coordinates = [], []
    T_mel_batch, T_crop_face, T_pose_landmarks = [], [], []

    for mel_chunk_idx in range(batch_start_idx, batch_start_idx + T):
        T_mel_batch.append(mel_chunks[max(0, mel_chunk_idx - 2)])

        input_frame_idx = int(input_frame_sequence[mel_chunk_idx])
        face, coords = face_crop_results[input_frame_idx]
        T_crop_face.append(face)
        T_ori_face_coordinates.append((face, coords))
        T_pose_landmarks.append(all_pose_landmarks[input_frame_idx])
        T_input_frame.append(ori_background_frames[input_frame_idx].copy())
    T_mels = torch.FloatTensor(np.asarray(T_mel_batch)).unsqueeze(1).unsqueeze(0)
    T_pose = torch.zeros((T, 2, 74))
    for idx in range(T):
        T_pose_landmarks[idx] = sorted(
            T_pose_landmarks[idx], key=lambda land_tuple: ori_sequence_idx.index(land_tuple[0])
        )
        T_pose[idx, 0, :] = torch.FloatTensor(
            [T_pose_landmarks[idx][i][1] for i in range(len(T_pose_landmarks[idx]))]
        )
        T_pose[idx, 1, :] = torch.FloatTensor(
            [T_pose_landmarks[idx][i][2] for i in range(len(T_pose_landmarks[idx]))]
        )
    T_pose = T_pose.unsqueeze(0)

    Nl_pose, Nl_content = Nl_pose.cuda(), Nl_content.cuda()
    T_mels, T_pose = T_mels.cuda(), T_pose.cuda()
    with torch.no_grad():
        predict_content = landmark_generator_model(T_mels, T_pose, Nl_pose, Nl_content)
    T_pose = torch.cat([T_pose[i] for i in range(T_pose.size(0))], dim=0)
    T_predict_full_landmarks = torch.cat([T_pose, predict_content], dim=2).cpu().numpy()

    T_target_sketches = []
    for frame_idx in range(T):
        full_landmarks = T_predict_full_landmarks[frame_idx]
        h, w = T_crop_face[frame_idx].shape[0], T_crop_face[frame_idx].shape[1]
        drawn_sketech = np.zeros((int(h * img_size / min(h, w)), int(w * img_size / min(h, w)), 3))
        mediapipe_format_landmarks = [
            LandmarkDict(
                ori_sequence_idx[full_face_landmark_sequence[idx]],
                full_landmarks[0, idx],
                full_landmarks[1, idx],
            )
            for idx in range(full_landmarks.shape[1])
        ]
        drawn_sketech = draw_landmarks(
            drawn_sketech,
            mediapipe_format_landmarks,
            connections=FACEMESH_CONNECTION,
            connection_drawing_spec=drawing_spec,
        )
        drawn_sketech = cv2.resize(drawn_sketech, (img_size, img_size))
        if frame_idx == 2:
            show_sketch = cv2.resize(drawn_sketech, (frame_w, frame_h)).astype(np.uint8)
        T_target_sketches.append(torch.FloatTensor(drawn_sketech) / 255)
    T_target_sketches = torch.stack(T_target_sketches, dim=0).permute(0, 3, 1, 2)
    target_sketches = T_target_sketches.unsqueeze(0).cuda()

    ori_face_img = (
        torch.FloatTensor(cv2.resize(T_crop_face[2], (img_size, img_size)) / 255)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .unsqueeze(0)
        .cuda()
    )

    with torch.no_grad():
        generated_face, _, _, _ = renderer(
            ori_face_img, target_sketches, ref_imgs, ref_img_sketches, T_mels[:, 2].unsqueeze(0)
        )
    gen_face = (generated_face.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    y1, y2, x1, x2 = T_ori_face_coordinates[2][1]
    original_background = T_input_frame[2].copy()
    T_input_frame[2][y1:y2, x1:x2] = cv2.resize(gen_face, (x2 - x1, y2 - y1))
    full = merge_face_contour_only(original_background, T_input_frame[2], T_ori_face_coordinates[2][1], fa)
    full = np.concatenate([show_sketch, full], axis=1)
    out_stream.write(full)
    # Repeat the first prediction to account for the two-frame context.
    if batch_idx == 0:
        out_stream.write(full)
        out_stream.write(full)
out_stream.release()
run_ffmpeg(
    [
        "-y",
        "-i",
        input_audio_path,
        "-i",
        "{}/result.avi".format(temp_dir),
        "-strict",
        "-2",
        "-q:v",
        "1",
        outfile_path,
    ]
)
print("succeed output results to:", outfile_path)

workspace.cleanup()
if args.output_path_file:
    Path(args.output_path_file).write_text(outfile_path, encoding="utf-8")
