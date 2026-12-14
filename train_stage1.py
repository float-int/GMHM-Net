import argparse
import os
import random
from glob import glob
from os.path import isfile, join

import numpy as np
import torch
from tensorboardX import SummaryWriter
from tqdm import tqdm

from landmark_topology import ori_sequence_idx
from models import Landmark_generator_mamba as Landmark_transformer

parser = argparse.ArgumentParser()
parser.add_argument("--pre_audio_root", required=True, help="root path for preprocessed  audio")
parser.add_argument("--landmarks_root", required=True, help="root path for preprocessed  landmarks")
parser.add_argument("--finetune_checkpoint", default=None, help="checkpoint for fine-tuning")
parser.add_argument("--dataset_name", required=True, help="dataset directory under filelists")
parser.add_argument(
    "--train_split", default="train", help="filelists/<dataset_name>/<train_split>.txt used for training"
)
parser.add_argument(
    "--val_split",
    default="test",
    help="filelists/<dataset_name>/<val_split>.txt used for validation during training",
)
parser.add_argument(
    "--checkpoint_root", default="./checkpoints/stage1", help="root path for landmark checkpoints"
)
parser.add_argument("--project_suffix", default="", help="suffix for tensorboard/checkpoint experiment name")
parser.add_argument("--tensorboard_root", default="./logs", help="directory for TensorBoard logs")
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--batch_size", type=int, default=512)
parser.add_argument("--batch_size_val", type=int, default=512)
parser.add_argument("--num_workers", type=int, default=8)
parser.add_argument("--evaluate_interval", type=int, default=10000)
parser.add_argument("--checkpoint_interval", type=int, default=0, help="0 means use evaluate_interval")
parser.add_argument("--d_model", type=int, default=512)
parser.add_argument("--dim_feedforward", type=int, default=1024)
parser.add_argument("--nlayers", type=int, default=4)
parser.add_argument("--nhead", type=int, default=4)
parser.add_argument("--dropout", type=float, default=0.1)
parser.add_argument("--graph_hidden", type=int, default=256)
parser.add_argument("--graph_depth", type=int, default=3)
parser.add_argument("--graph_dropout", type=float, default=0.05)
parser.add_argument("--mamba_d_state", type=int, default=32)
parser.add_argument("--mamba_d_conv", type=int, default=4)
parser.add_argument("--mamba_expand", type=int, default=2)
parser.add_argument("--head_dropout", type=float, default=0.05)
parser.add_argument("--residual_scale", type=float, default=0.25)
parser.add_argument("--disable_ref_residual", action="store_true")
parser.add_argument("--attn_gate_init", type=float, default=-2.0)
parser.add_argument("--l1_weight", type=float, default=1.0)
parser.add_argument("--velocity_weight", type=float, default=1.0)
# Accept inactive options in existing launch commands.
for flag in (
    "accel_weight",
    "lip_edge_weight",
    "mouth_open_weight",
    "sync_margin_weight",
    "sync_margin",
    "jaw_weight",
    "lip_weight",
    "smooth_l1_beta",
):
    parser.add_argument("--" + flag, type=float, help=argparse.SUPPRESS)
parser.add_argument("--loss_type", choices=["l1", "smooth_l1"], help=argparse.SUPPRESS)
parser.add_argument(
    "--max_steps", type=int, default=0, help="additional optimizer steps to run; 0 means unlimited"
)
parser.add_argument("--max_epochs", type=int, default=0, help="additional epochs to run; 0 means unlimited")
parser.add_argument(
    "--reset_global_step", action="store_true", help="when finetuning, start logging/checkpoints from step 0"
)
parser.add_argument("--shuffle", action="store_true")
parser.add_argument(
    "--skip_final_eval",
    action="store_true",
    help="skip final evaluation when max_steps/max_epochs stops training",
)
parser.add_argument("--eval_epochs", type=int, default=25)
args = parser.parse_args()
d_model = args.d_model
dim_feedforward = args.dim_feedforward
nlayers = args.nlayers
nhead = args.nhead
dropout = args.dropout
Nl = 15
T = 5
Project_name = "stage1_" + args.dataset_name + args.project_suffix
print("Project_name:", Project_name)
finetune_path = args.finetune_checkpoint
num_workers = args.num_workers
batch_size = args.batch_size
batch_size_val = args.batch_size_val
evaluate_interval = args.evaluate_interval
checkpoint_interval = args.checkpoint_interval or evaluate_interval
mel_step_size = 16
fps = 25
lr = args.lr
global_step, global_epoch = 0, 0
last_saved_step = None
landmark_root = args.landmarks_root
filelist_name = args.dataset_name
checkpoint_root = args.checkpoint_root
checkpoint_dir = os.path.join(checkpoint_root, "Pro_" + Project_name)
save_optimizer_state = True
tensorboard_dir = os.path.join(args.tensorboard_root, "Project_{}".format(Project_name))
os.makedirs(tensorboard_dir, exist_ok=True)
writer = SummaryWriter(tensorboard_dir)


class Dataset(object):
    def get_vidname_list(self, split):
        vid_name_list = []
        filelist_path = "filelists/{}/{}.txt".format(filelist_name, split)
        print("[INFO] Loading {} split from {}".format(split, filelist_path))
        with open(filelist_path) as f:
            for line in f:
                line = line.strip()
                if " " in line:
                    line = line.split()[0]
                vid_name_list.append(line)
        return vid_name_list

    def __init__(self, split):
        min_len = 25
        vid_name_lists = self.get_vidname_list(split)
        self.all_video_names = []
        print("init dataset,filtering very short videos.....")
        for vid_name in tqdm(vid_name_lists, total=len(vid_name_lists)):
            pkl_paths = list(glob(join(landmark_root, vid_name, "*.npy")))
            vid_len = len(pkl_paths)
            if vid_len >= min_len:
                self.all_video_names.append((vid_name, vid_len))
            else:
                try:
                    with open(join(tensorboard_dir, "skipped_videos.txt"), "a", encoding="utf-8") as file:
                        file.write("{},{}\n".format(vid_name, vid_len))
                except Exception as e:
                    print(f"Could not write dataset log: {e}")
        print("complete,with available vids: ", len(self.all_video_names), "\n")

    def __len__(self):
        return len(self.all_video_names)

    def __getitem__(self, idx):
        while 1:
            vid_idx = random.randint(0, len(self.all_video_names) - 1)
            vid_name = self.all_video_names[vid_idx][0]
            vid_len = self.all_video_names[vid_idx][1]
            random_start_idx = random.randint(2, vid_len - T - 2)
            T_idxs = list(range(random_start_idx, random_start_idx + T))

            all_list = [i for i in range(vid_len) if i not in T_idxs]
            Nl_idxs = random.sample(all_list, Nl)
            Nl_landmarks_paths = [os.path.join(landmark_root, vid_name, str(idx) + ".npy") for idx in Nl_idxs]

            Nl_pose_landmarks, Nl_content_landmarks = [], []
            for frame_landmark_path in Nl_landmarks_paths:
                if not os.path.exists(frame_landmark_path):
                    break
                landmarks = np.load(frame_landmark_path, allow_pickle=True).item()
                Nl_pose_landmarks.append(landmarks["pose_landmarks"])
                Nl_content_landmarks.append(landmarks["content_landmarks"])
            if len(Nl_pose_landmarks) != Nl:
                continue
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
            T_ladnmark_paths = [os.path.join(landmark_root, vid_name, str(idx) + ".npy") for idx in T_idxs]
            T_pose_landmarks, T_content_landmarks = [], []
            for frame_landmark_path in T_ladnmark_paths:
                if not os.path.exists(frame_landmark_path):
                    break
                landmarks = np.load(frame_landmark_path, allow_pickle=True).item()
                T_pose_landmarks.append(landmarks["pose_landmarks"])
                T_content_landmarks.append(landmarks["content_landmarks"])
            if len(T_pose_landmarks) != T:
                continue
            T_pose = torch.zeros((T, 2, 74))
            T_content = torch.zeros((T, 2, 57))
            for idx in range(T):
                T_pose_landmarks[idx] = sorted(
                    T_pose_landmarks[idx], key=lambda land_tuple: ori_sequence_idx.index(land_tuple[0])
                )
                T_content_landmarks[idx] = sorted(
                    T_content_landmarks[idx], key=lambda land_tuple: ori_sequence_idx.index(land_tuple[0])
                )

                T_pose[idx, 0, :] = torch.FloatTensor(
                    [T_pose_landmarks[idx][i][1] for i in range(len(T_pose_landmarks[idx]))]
                )
                T_pose[idx, 1, :] = torch.FloatTensor(
                    [T_pose_landmarks[idx][i][2] for i in range(len(T_pose_landmarks[idx]))]
                )

                T_content[idx, 0, :] = torch.FloatTensor(
                    [T_content_landmarks[idx][i][1] for i in range(len(T_content_landmarks[idx]))]
                )
                T_content[idx, 1, :] = torch.FloatTensor(
                    [T_content_landmarks[idx][i][2] for i in range(len(T_content_landmarks[idx]))]
                )
            try:
                audio_mel = np.load(join(args.pre_audio_root, vid_name, "audio.npy"))
            except Exception:
                continue
            T_mels = []
            for frame_idx in T_idxs:
                mel_start_frame_idx = frame_idx - 2
                if mel_start_frame_idx < 0:
                    break
                start_idx = int(80.0 * (mel_start_frame_idx / float(fps)))
                m = audio_mel[start_idx : start_idx + mel_step_size, :]
                if m.shape[0] != mel_step_size:
                    break
                T_mels.append(m.T)
            if len(T_mels) != T:
                continue
            T_mels = np.asarray(T_mels)
            T_mels = torch.FloatTensor(T_mels).unsqueeze(1)

            return T_mels, T_pose, T_content, Nl_pose, Nl_content


def save_checkpoint(model, optimizer, step, checkpoint_dir, epoch, prefix=""):
    global last_saved_step
    checkpoint_path = join(
        checkpoint_dir, "{}_epoch_{}_checkpoint_step{:09d}.pth".format(prefix, epoch, global_step)
    )
    if isfile(checkpoint_path):
        os.remove(checkpoint_path)
    optimizer_state = optimizer.state_dict() if save_optimizer_state else None
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer": optimizer_state,
            "global_step": step,
            "global_epoch": epoch,
        },
        checkpoint_path,
    )
    last_saved_step = step
    print("Saved checkpoint:", checkpoint_path)


criterion_L1 = torch.nn.L1Loss()


def get_velocity_loss(pred, gt, jaw_weight=1.0, lip_weight=1.0):
    pred = torch.stack(torch.split(pred, T, dim=0), dim=0)
    gt = torch.stack(torch.split(gt, T, dim=0), dim=0)

    pred = torch.cat([pred[:, :, :, i] for i in range(pred.size(3))], dim=2)
    gt = torch.cat([gt[:, :, :, i] for i in range(gt.size(3))], dim=2)
    b, t, c = pred.shape
    pred_spiky = pred[:, 1:, :] - pred[:, :-1, :]
    gt_spiky = gt[:, 1:, :] - gt[:, :-1, :]

    pred_spiky = pred_spiky.view(b * (t - 1), c)
    gt_spiky = gt_spiky.view(b * (t - 1), c)
    pairwise_distance = torch.nn.functional.pairwise_distance(pred_spiky, gt_spiky)
    return torch.mean(pairwise_distance)


def evaluate(model, val_data_loader):
    global global_epoch, global_step
    eval_epochs = args.eval_epochs
    print("Evaluating model for {} epochs".format(eval_epochs))
    eval_L1_loss = 0.0
    eval_velocity_loss = 0.0
    count = 0
    folder = join(checkpoint_dir, "samples_step{:09d}".format(global_step))
    if not os.path.exists(folder):
        os.mkdir(folder)
    for epoch in tqdm(range(eval_epochs), total=eval_epochs):
        prog_bar = enumerate(val_data_loader)
        for step, (T_mels, T_pose, T_content, Nl_pose, Nl_content) in prog_bar:
            model.eval()
            T_mels, T_pose, T_content, Nl_pose, Nl_content = (
                T_mels.cuda(non_blocking=True),
                T_pose.cuda(non_blocking=True),
                T_content.cuda(non_blocking=True),
                Nl_pose.cuda(non_blocking=True),
                Nl_content.cuda(non_blocking=True),
            )
            predict_content = model(T_mels, T_pose, Nl_pose, Nl_content)
            T_content = torch.cat([T_content[i] for i in range(T_content.size(0))], dim=0)

            eval_L1_loss += criterion_L1(predict_content, T_content).item()
            eval_velocity_loss += get_velocity_loss(predict_content, T_content).item()
            count += 1
    if count == 0:
        print(
            "[WARN] Skip evaluation: val_data_loader produced 0 batches. "
            "Use a smaller batch_size_val or set drop_last=False."
        )
        return
    writer.add_scalar("eval_L1_loss", eval_L1_loss / count, global_step)
    print("eval_L1_loss", eval_L1_loss / count, "global_step:", global_step)
    writer.add_scalar("eval_velocity_loss", eval_velocity_loss / count, global_step)
    print("eval_velocity_loss", eval_velocity_loss / count, "global_step:", global_step)


if __name__ == "__main__":
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device("cuda")
    model_kwargs = dict(
        graph_hidden=args.graph_hidden,
        graph_depth=args.graph_depth,
        graph_dropout=args.graph_dropout,
        mamba_d_state=args.mamba_d_state,
        mamba_d_conv=args.mamba_d_conv,
        mamba_expand=args.mamba_expand,
        head_dropout=args.head_dropout,
        residual_scale=args.residual_scale,
        use_ref_residual=not args.disable_ref_residual,
        attn_gate_init=args.attn_gate_init,
    )
    model = Landmark_transformer(T, d_model, nlayers, nhead, dim_feedforward, dropout, **model_kwargs)
    if finetune_path is not None:
        model_dict = model.state_dict()
        print("load module....from :", finetune_path)
        checkpoint = torch.load(finetune_path)
        s = checkpoint["state_dict"]
        new_s = {}
        for k, v in s.items():
            key = k[len("module.") :] if k.startswith("module.") else k
            new_s[key] = v
        state_dict_needed = {
            k: v for k, v in new_s.items() if k in model_dict.keys() and model_dict[k].shape == v.shape
        }
        skipped = [k for k, v in new_s.items() if k in model_dict.keys() and model_dict[k].shape != v.shape]
        print("Loaded compatible tensors:", len(state_dict_needed), "skipped shape-mismatch:", len(skipped))
        model_dict.update(state_dict_needed)
        model.load_state_dict(model_dict)
        if not args.reset_global_step:
            global_step = checkpoint["global_step"]
            global_epoch = checkpoint["global_epoch"]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    model = model.cuda()
    print("[INFO] Training split:", args.train_split)
    print("[INFO] Validation split:", args.val_split)
    train_dataset = Dataset(args.train_split)
    val_dataset = Dataset(args.val_split)
    train_data_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=args.shuffle,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_data_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size_val,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    stop_step = global_step + args.max_steps if args.max_steps > 0 else None
    stop_epoch = global_epoch + args.max_epochs if args.max_epochs > 0 else None
    if stop_step is not None:
        print(
            "[INFO] Auto-stop enabled: start_step={} stop_step={} additional_steps={}".format(
                global_step, stop_step, args.max_steps
            )
        )
    if stop_epoch is not None:
        print(
            "[INFO] Auto-stop enabled: start_epoch={} stop_epoch={} additional_epochs={}".format(
                global_epoch, stop_epoch, args.max_epochs
            )
        )
    stop_training = False
    while global_epoch < 9999999999 and not stop_training:
        if stop_epoch is not None and global_epoch >= stop_epoch:
            break
        if stop_step is not None and global_step >= stop_step:
            break
        prog_bar = tqdm(enumerate(train_data_loader), total=len(train_data_loader))
        running_L1_loss, running_velocity_loss = 0.0, 0.0
        for step, (T_mels, T_pose, T_content, Nl_pose, Nl_content) in prog_bar:
            if global_step % checkpoint_interval == 0:
                save_checkpoint(
                    model, optimizer, global_step, checkpoint_dir, global_epoch, prefix=Project_name
                )
            if global_step % evaluate_interval == 0 or global_step == 100:
                with torch.no_grad():
                    evaluate(model, val_data_loader)
            T_mels, T_pose, T_content, Nl_pose, Nl_content = (
                T_mels.cuda(non_blocking=True),
                T_pose.cuda(non_blocking=True),
                T_content.cuda(non_blocking=True),
                Nl_pose.cuda(non_blocking=True),
                Nl_content.cuda(non_blocking=True),
            )
            model.train()
            optimizer.zero_grad()
            predict_content = model(T_mels, T_pose, Nl_pose, Nl_content)
            T_content = torch.cat([T_content[i] for i in range(T_content.size(0))], dim=0)

            L1_loss = criterion_L1(predict_content, T_content)
            Velocity_loss = get_velocity_loss(predict_content, T_content)

            loss = args.l1_weight * L1_loss + args.velocity_weight * Velocity_loss

            loss.backward()
            optimizer.step()

            running_L1_loss += L1_loss.item()
            running_velocity_loss += Velocity_loss.item()

            prog_bar.set_description(
                "epoch: %d step: %d running_L1_loss: %.4f  running_velocity_loss: %.4f "
                % (global_epoch, global_step, running_L1_loss / (step + 1), running_velocity_loss / (step + 1))
            )

            writer.add_scalar("running_L1_loss", running_L1_loss / (step + 1), global_step)
            writer.add_scalar("running_velocity_loss", running_velocity_loss / (step + 1), global_step)
            writer.add_scalar("running_total_loss", loss.item(), global_step)

            global_step += 1
            if stop_step is not None and global_step >= stop_step:
                print("[STOP] Reached max_steps at global_step={}".format(global_step))
                if last_saved_step != global_step:
                    save_checkpoint(
                        model, optimizer, global_step, checkpoint_dir, global_epoch, prefix=Project_name
                    )
                if not args.skip_final_eval:
                    with torch.no_grad():
                        evaluate(model, val_data_loader)
                stop_training = True
                break
        global_epoch += 1
        if stop_epoch is not None and global_epoch >= stop_epoch:
            print("[STOP] Reached max_epochs at global_epoch={}".format(global_epoch))
            if last_saved_step != global_step:
                save_checkpoint(
                    model, optimizer, global_step, checkpoint_dir, global_epoch, prefix=Project_name
                )
            if not args.skip_final_eval:
                with torch.no_grad():
                    evaluate(model, val_data_loader)
            stop_training = True
    print("end")
