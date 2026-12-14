import argparse
import os
import random
from glob import glob
from os.path import isfile, join

import cv2
import numpy as np
import torch
from piq import FID, psnr, ssim
from piq.feature_extractors import InceptionV3
from tensorboardX import SummaryWriter
from torch import nn, optim
from tqdm import tqdm

from loss import GANLoss
from models import Renderer, define_D

parser = argparse.ArgumentParser()
parser.add_argument("--sketch_root", required=True, help="root path for sketches")
parser.add_argument("--face_img_root", required=True, help="root path for face frame images")
parser.add_argument("--audio_root", required=True, help="root path for audio mel")
parser.add_argument("--finetune_checkpoint", default=None, help="checkpoint for fine-tuning")
parser.add_argument("--dataset_name", required=True, help="dataset directory under filelists")
parser.add_argument("--train_split", default="train")
parser.add_argument("--val_split", default="test")
parser.add_argument(
    "--checkpoint_root", default="./checkpoints/stage2", help="root path for renderer checkpoints"
)
parser.add_argument("--project_suffix", default="", help="suffix for tensorboard/checkpoint experiment name")
parser.add_argument("--tensorboard_root", default="./logs", help="directory for TensorBoard logs")
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--disc_lr", type=float, default=1e-4)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--batch_size_val", type=int, default=32)
parser.add_argument("--num_workers", type=int, default=16)
parser.add_argument("--ref_N", type=int, default=3)
parser.add_argument("--evaluate_interval", type=int, default=5000)
parser.add_argument("--checkpoint_interval", type=int, default=0, help="0 means use evaluate_interval")
parser.add_argument("--warp_weight", type=float, default=2.5)
parser.add_argument("--gen_weight", type=float, default=4.0)
parser.add_argument("--pre_gan_gen_weight", type=float, default=0.0)
parser.add_argument("--gan_weight", type=float, default=0.25)
parser.add_argument("--feat_weight", type=float, default=1.0)
parser.add_argument("--style_weight", type=float, default=250.0)
parser.add_argument("--renderer_flow_sft_scale", type=float, default=1.0)
parser.add_argument("--renderer_translation_sft_scale", type=float, default=1.0)
parser.add_argument("--renderer_deform_offset_scale", type=float, default=1.0)
parser.add_argument("--renderer_delta_flow_scale", type=float, default=1.0)
parser.add_argument("--renderer_delta_weight_scale", type=float, default=1.0)
parser.add_argument("--renderer_cross_attn_scale", type=float, default=1.0)
parser.add_argument("--renderer_ref_attn_scale", type=float, default=1.0)
parser.add_argument("--renderer_audio_gate_scale", type=float, default=1.0)
parser.add_argument(
    "--renderer_use_residual_alpha",
    action="store_true",
    help="enable upper-face copy plus lower-face residual/alpha renderer",
)
parser.add_argument("--renderer_residual_scale", type=float, default=0.25)
parser.add_argument("--renderer_lower_start", type=float, default=0.50)
parser.add_argument("--renderer_lower_blend", type=float, default=0.10)
parser.add_argument(
    "--flow_lr_scale", type=float, default=1.0, help="multiply lr for DenseFlowNetwork parameter group"
)
parser.add_argument("--gan_start_epoch", type=int, default=25)
parser.add_argument("--gan_start_step", type=int, default=0)
parser.add_argument(
    "--disc_start_epoch", type=int, default=-1, help="-1 starts discriminator training at epoch 0"
)
parser.add_argument("--disc_update_interval", type=int, default=1)
parser.add_argument(
    "--freeze_flow_steps",
    type=int,
    default=0,
    help="freeze DenseFlowNetwork for this many additional finetune steps",
)
parser.add_argument("--reset_optimizer", action="store_true")
parser.add_argument(
    "--reset_global_step", action="store_true", help="when finetuning, start logging/checkpoints from step 0"
)
parser.add_argument(
    "--max_steps", type=int, default=0, help="additional optimizer steps to run; 0 means unlimited"
)
parser.add_argument("--max_epochs", type=int, default=0, help="additional epochs to run; 0 means unlimited")
parser.add_argument("--shuffle", action="store_true")
args = parser.parse_args()
num_workers = args.num_workers
Project_name = "stage2_" + args.dataset_name + args.project_suffix
finetune_path = args.finetune_checkpoint
ref_N = args.ref_N
T = 1
print("Project_name:", Project_name)
batch_size = args.batch_size
batch_size_val = args.batch_size_val

mel_step_size = 16
fps = 25
img_size = 128
FID_batch_size = 1024
evaluate_interval = args.evaluate_interval
checkpoint_interval = args.checkpoint_interval or evaluate_interval
lr = args.lr
global_step, global_epoch = 0, 0
sketch_root = args.sketch_root
face_img_root = args.face_img_root
filelist_name = args.dataset_name
audio_root = args.audio_root
checkpoint_root = args.checkpoint_root
checkpoint_dir = os.path.join(checkpoint_root, "Pro_" + Project_name)
reset_optimizer = args.reset_optimizer
save_optimizer_state = True
tensorboard_dir = os.path.join(args.tensorboard_root, "Project_{}".format(Project_name))
os.makedirs(tensorboard_dir, exist_ok=True)
writer = SummaryWriter(tensorboard_dir)

if not torch.cuda.is_available():
    raise RuntimeError("Stage 2 training requires CUDA.")

criterionFeat = torch.nn.L1Loss()


def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def set_module_trainable(module, trainable):
    for p in module.parameters():
        p.requires_grad = trainable


class Dataset(object):
    def get_vid_name_list(self, split):
        filelist = []
        with open("filelists/{}/{}.txt".format(filelist_name, split)) as f:
            for line in f:
                line = line.strip()
                if " " in line:
                    line = line.split()[0]
                filelist.append(line)
        return filelist

    def __init__(self, split):
        min_len = 25
        vid_name_lists = self.get_vid_name_list(split)
        self.available_video_names = []
        print("filter videos with min len of ", min_len, "....")
        for vid_name in tqdm(vid_name_lists, total=len(vid_name_lists)):
            img_paths = list(glob(join(face_img_root, vid_name, "*.png")))
            vid_len = len(img_paths)
            if vid_len >= min_len:
                self.available_video_names.append((vid_name, vid_len))
        print("complete,with available vids: ", len(self.available_video_names), "\n")

    def normalize_and_transpose(self, window):
        x = np.asarray(window) / 255.0
        x = np.transpose(x, (0, 3, 1, 2))
        return torch.FloatTensor(x)

    def __len__(self):
        return len(self.available_video_names)

    def __getitem__(self, idx):
        while 1:
            vid_idx = random.randint(0, len(self.available_video_names) - 1)
            vid_name = self.available_video_names[vid_idx][0]
            vid_len = self.available_video_names[vid_idx][1]
            face_img_paths = list(glob(join(face_img_root, vid_name, "*.png")))

            window_T = 5
            random_start_idx = random.randint(0, vid_len - window_T)
            T_idxs = list(range(random_start_idx, random_start_idx + window_T))

            T_face_paths = [os.path.join(face_img_root, vid_name, str(idx) + ".png") for idx in T_idxs]
            ref_N_fpaths = random.sample(face_img_paths, ref_N)

            T_frame_img = []
            T_frame_sketch = []
            for img_path in T_face_paths:
                sketch_path = os.path.join(sketch_root, "/".join(img_path.split("/")[-3:]))
                if os.path.isfile(img_path) and os.path.isfile(sketch_path):
                    T_frame_img.append(cv2.resize(cv2.imread(img_path), (img_size, img_size)))
                    T_frame_sketch.append(cv2.imread(sketch_path))
                else:
                    break
            if len(T_frame_img) != window_T:
                continue

            ref_N_frame_img, ref_N_frame_sketch = [], []
            for img_path in ref_N_fpaths:
                sketch_path = os.path.join(sketch_root, "/".join(img_path.split("/")[-3:]))
                if os.path.isfile(img_path) and os.path.isfile(sketch_path):
                    ref_N_frame_img.append(cv2.resize(cv2.imread(img_path), (img_size, img_size)))
                    ref_N_frame_sketch.append(cv2.imread(sketch_path))
                else:
                    break
            if len(ref_N_frame_img) != ref_N:
                continue

            T_frame_img = self.normalize_and_transpose(T_frame_img)
            T_frame_sketch = self.normalize_and_transpose(T_frame_sketch)

            ref_N_frame_img = self.normalize_and_transpose(ref_N_frame_img)
            ref_N_frame_sketch = self.normalize_and_transpose(ref_N_frame_sketch)

            try:
                audio_mel = np.load(join(audio_root, vid_name, "audio.npy"))
            except Exception:
                continue
            frame_idx = T_idxs[2]
            mel_start_frame_idx = frame_idx - 2
            if mel_start_frame_idx < 0:
                continue
            start_idx = int(80.0 * (mel_start_frame_idx / float(fps)))
            m = audio_mel[start_idx : start_idx + mel_step_size, :]
            if m.shape[0] != mel_step_size:
                continue
            T_mels = m.T
            T_mels = torch.FloatTensor(T_mels).unsqueeze(0).unsqueeze(0)

            return T_frame_img[2].unsqueeze(0), T_frame_sketch, ref_N_frame_img, ref_N_frame_sketch, T_mels


def load_checkpoint(path, model, optimizer, reset_optimizer=False, overwrite_global_states=True):
    global global_step
    global global_epoch
    print("Load checkpoint from: {}".format(path))
    checkpoint = torch.load(path)
    s = checkpoint["state_dict"]
    new_s = {}
    for k, v in s.items():
        key = k[len("module.") :] if k.startswith("module.") else k
        if key in model.state_dict() and model.state_dict()[key].shape == v.shape:
            new_s[key] = v
    missing, unexpected = model.load_state_dict(new_s, strict=False)
    print(
        "Loaded model tensors: {} missing: {} unexpected: {}".format(len(new_s), len(missing), len(unexpected))
    )
    if not reset_optimizer:
        optimizer_state = checkpoint["optimizer"]
        if optimizer_state is not None:
            print("Load optimizer state from {}".format(path))
            optimizer.load_state_dict(checkpoint["optimizer"])
    if overwrite_global_states:
        global_step = checkpoint["global_step"]
        global_epoch = checkpoint["global_epoch"]
    return model


def save_checkpoint(model, optimizer, step, checkpoint_dir, epoch, prefix=""):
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
    print("Saved checkpoint:", checkpoint_path)


n_layers_D = 3
num_D = 2
disc = define_D(
    input_nc=3,
    ndf=64,
    n_layers_D=n_layers_D,
    norm="instance",
    use_sigmoid=False,
    num_D=num_D,
    getIntermFeat=True,
)
criterionGAN = GANLoss(use_lsgan=True, tensor=torch.cuda.FloatTensor)
fid_metric = FID()
feature_extractor = InceptionV3()


def compute_generation_quality(gt, fake_image):
    global global_step
    psnr_values = []
    ssim_values = []
    psnr_value = psnr(fake_image, gt, reduction="none")
    psnr_values.extend([e.item() for e in psnr_value])
    ssim_value = ssim(fake_image, gt, data_range=1.0, reduction="none")
    ssim_values.extend([e.item() for e in ssim_value])

    B_mul_T = fake_image.size(0)
    total_images = torch.cat((gt, fake_image), 0)
    if len(total_images) > FID_batch_size:
        total_images = torch.split(total_images, FID_batch_size, 0)
    else:
        total_images = [total_images]

    total_feats = []
    for sub_images in total_images:
        sub_images = sub_images.cuda()
        feats = fid_metric.compute_feats(
            [
                {"images": sub_images},
            ],
            feature_extractor=feature_extractor,
        )
        feats = feats.detach()
        total_feats.append(feats)
    total_feats = torch.cat(total_feats, 0)
    gt_feat, pd_feat = torch.split(total_feats, (B_mul_T, B_mul_T), 0)

    gt_feats = gt_feat.cuda()
    pd_feats = pd_feat.cuda()

    fid = fid_metric.compute_metric(pd_feats, gt_feats).item()
    return np.asarray(psnr_values).mean(), np.asarray(ssim_values).mean(), fid


def save_sample_images_gen(
    T_frame_sketch, ref_N_frame_img, wrapped_ref, generated_img, gt, global_step, checkpoint_dir
):
    ref_N_frame_img = ref_N_frame_img.unsqueeze(1).expand(-1, T, -1, -1, -1, -1)
    ref_N_frame_img = (ref_N_frame_img.cpu().numpy().transpose(0, 1, 2, 4, 5, 3) * 255.0).astype(np.uint8)

    fake_image = torch.stack(torch.split(generated_img, T, dim=0), dim=0)
    fake_image = (fake_image.detach().cpu().numpy().transpose(0, 1, 3, 4, 2) * 255.0).astype(np.uint8)

    wrapped_ref = torch.stack(torch.split(wrapped_ref, T, dim=0), dim=0)
    wrapped_ref = (wrapped_ref.detach().cpu().numpy().transpose(0, 1, 3, 4, 2) * 255.0).astype(np.uint8)

    gt = torch.stack(torch.split(gt, T, dim=0), dim=0)
    gt = (gt.cpu().numpy().transpose(0, 1, 3, 4, 2) * 255.0).astype(np.uint8)

    T_frame_sketch = (T_frame_sketch[:, 2].unsqueeze(1).cpu().numpy().transpose(0, 1, 3, 4, 2) * 255.0).astype(
        np.uint8
    )

    folder = join(checkpoint_dir, "samples_step{:09d}".format(global_step))
    if not os.path.exists(folder):
        os.mkdir(folder)
    collage = np.concatenate(
        (
            T_frame_sketch,
            *[ref_N_frame_img[:, :, i] for i in range(ref_N_frame_img.shape[2])],
            wrapped_ref,
            fake_image,
            gt,
        ),
        axis=-2,
    )
    for batch_idx, c in enumerate(collage):
        for t in range(len(c)):
            cv2.imwrite("{}/{}_{}.png".format(folder, batch_idx, t), c[t])


def evaluate(model, val_data_loader):
    global global_epoch, global_step
    eval_epochs = 1
    print("Evaluating model for {} epochs".format(eval_epochs))
    eval_warp_loss, eval_gen_loss = 0.0, 0.0
    count = 0
    psnrs, ssims, fids = [], [], []
    for epoch in range(eval_epochs):
        prog_bar = tqdm(enumerate(val_data_loader), total=len(val_data_loader))
        for step, (T_frame_img, T_frame_sketch, ref_N_frame_img, ref_N_frame_sketch, T_mels) in prog_bar:
            model.eval()
            T_frame_img, T_frame_sketch, ref_N_frame_img, ref_N_frame_sketch, T_mels = (
                T_frame_img.cuda(non_blocking=True),
                T_frame_sketch.cuda(non_blocking=True),
                ref_N_frame_img.cuda(non_blocking=True),
                ref_N_frame_sketch.cuda(non_blocking=True),
                T_mels.cuda(non_blocking=True),
            )

            generated_img, wrapped_ref, perceptual_warp_loss, perceptual_gen_loss = model(
                T_frame_img, T_frame_sketch, ref_N_frame_img, ref_N_frame_sketch, T_mels
            )
            perceptual_warp_loss = perceptual_warp_loss.sum()
            perceptual_gen_loss = perceptual_gen_loss.sum()
            gt = torch.cat([T_frame_img[i] for i in range(T_frame_img.size(0))], dim=0)

            eval_warp_loss += perceptual_warp_loss.item()
            eval_gen_loss += perceptual_gen_loss.item()
            count += 1
            psnr, ssim, fid = compute_generation_quality(gt, generated_img)
            psnrs.append(psnr)
            ssims.append(ssim)
            fids.append(fid)
        save_sample_images_gen(
            T_frame_sketch, ref_N_frame_img, wrapped_ref, generated_img, gt, global_step, checkpoint_dir
        )
    psnr, ssim, fid = np.asarray(psnrs).mean(), np.asarray(ssims).mean(), np.asarray(fids).mean()
    print("psnr %.3f ssim %.3f fid %.3f" % (psnr, ssim, fid))
    writer.add_scalar("psnr", psnr, global_step)
    writer.add_scalar("ssim", ssim, global_step)
    writer.add_scalar("fid", fid, global_step)
    writer.add_scalar("eval_warp_loss", eval_warp_loss / count, global_step)
    writer.add_scalar("eval_gen_loss", eval_gen_loss / count, global_step)
    print(
        "eval_warp_loss :",
        eval_warp_loss / count,
        "eval_gen_loss",
        eval_gen_loss / count,
        "global_step:",
        global_step,
    )


if __name__ == "__main__":
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device("cuda")
    model = Renderer(
        style_weight=args.style_weight,
        flow_sft_scale=args.renderer_flow_sft_scale,
        translation_sft_scale=args.renderer_translation_sft_scale,
        deform_offset_scale=args.renderer_deform_offset_scale,
        delta_flow_scale=args.renderer_delta_flow_scale,
        delta_weight_scale=args.renderer_delta_weight_scale,
        cross_attn_scale=args.renderer_cross_attn_scale,
        ref_attn_scale=args.renderer_ref_attn_scale,
        audio_gate_scale=args.renderer_audio_gate_scale,
        use_residual_alpha=args.renderer_use_residual_alpha,
        residual_scale=args.renderer_residual_scale,
        lower_start_ratio=args.renderer_lower_start,
        lower_blend_ratio=args.renderer_lower_blend,
    ).cuda()
    if args.flow_lr_scale != 1.0:
        flow_params = list(model.flow_module.parameters())
        flow_param_ids = {id(p) for p in flow_params}
        other_params = [p for p in model.parameters() if id(p) not in flow_param_ids]
        optimizer = optim.Adam(
            [
                {"params": other_params, "lr": lr},
                {"params": flow_params, "lr": lr * args.flow_lr_scale},
            ],
            lr=lr,
        )
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    if finetune_path is not None:
        load_checkpoint(
            finetune_path,
            model,
            optimizer,
            reset_optimizer=reset_optimizer,
            overwrite_global_states=not args.reset_global_step,
        )

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
        disc = nn.DataParallel(disc)
    disc = disc.cuda()
    disc_optimizer = torch.optim.Adam(
        [p for p in disc.parameters() if p.requires_grad], lr=args.disc_lr, betas=(0.5, 0.999)
    )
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
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    stop_step = global_step + args.max_steps if args.max_steps > 0 else None
    stop_epoch = global_epoch + args.max_epochs if args.max_epochs > 0 else None
    finetune_start_step = global_step
    flow_frozen = None
    while global_epoch < 9999999999:
        if stop_epoch is not None and global_epoch >= stop_epoch:
            break
        if stop_step is not None and global_step >= stop_step:
            break
        prog_bar = tqdm(enumerate(train_data_loader), total=len(train_data_loader))
        running_warp_loss, running_gen_loss = 0.0, 0.0
        for step, (T_frame_img, T_frame_sketch, ref_N_frame_img, ref_N_frame_sketch, T_mels) in prog_bar:
            model.train()
            disc.train()
            should_freeze_flow = (
                args.freeze_flow_steps > 0 and global_step < finetune_start_step + args.freeze_flow_steps
            )
            if should_freeze_flow != flow_frozen:
                set_module_trainable(_unwrap_model(model).flow_module, not should_freeze_flow)
                flow_frozen = should_freeze_flow
                print("flow_module trainable:", not should_freeze_flow, "global_step:", global_step)
            optimizer.zero_grad()
            disc_optimizer.zero_grad()
            T_frame_img, T_frame_sketch, ref_N_frame_img, ref_N_frame_sketch, T_mels = (
                T_frame_img.cuda(non_blocking=True),
                T_frame_sketch.cuda(non_blocking=True),
                ref_N_frame_img.cuda(non_blocking=True),
                ref_N_frame_sketch.cuda(non_blocking=True),
                T_mels.cuda(non_blocking=True),
            )

            generated_img, wrapped_ref, perceptual_warp_loss, perceptual_gen_loss = model(
                T_frame_img, T_frame_sketch, ref_N_frame_img, ref_N_frame_sketch, T_mels
            )

            perceptual_warp_loss = perceptual_warp_loss.sum()
            perceptual_gen_loss = perceptual_gen_loss.sum()

            gt = torch.cat([T_frame_img[i] for i in range(T_frame_img.size(0))], dim=0)
            pred_fake = disc.forward(generated_img.detach())
            loss_D_fake = criterionGAN(pred_fake, False)
            pred_real = disc.forward(gt.clone().detach())
            loss_D_real = criterionGAN(pred_real, True)
            loss_D = (loss_D_fake + loss_D_real).mean() * 0.5
            pred_fake = disc.forward(generated_img)
            loss_G_GAN = criterionGAN(pred_fake, True).mean()
            loss_G_GAN_Feat = 0
            feat_weights = 4.0 / (n_layers_D + 1)
            D_weights = 1.0 / num_D
            for i in range(num_D):
                for j in range(len(pred_fake[i]) - 1):
                    loss_G_GAN_Feat += (
                        D_weights
                        * feat_weights
                        * criterionFeat(pred_fake[i][j], pred_real[i][j].detach()).mean()
                        * 2.5
                    )
            gan_start_step = max(args.gan_start_step, finetune_start_step)
            gan_active = global_epoch > args.gan_start_epoch and global_step >= gan_start_step
            disc_active = global_epoch > args.disc_start_epoch
            gan_ramp = 1.0 if gan_active else 0.0
            if gan_active:
                loss = (
                    args.warp_weight * perceptual_warp_loss
                    + args.gen_weight * perceptual_gen_loss
                    + args.gan_weight * loss_G_GAN
                    + args.feat_weight * loss_G_GAN_Feat
                )
            else:
                loss = args.warp_weight * perceptual_warp_loss + args.pre_gan_gen_weight * perceptual_gen_loss
            loss.backward()
            optimizer.step()
            if disc_active and args.disc_update_interval > 0 and global_step % args.disc_update_interval == 0:
                loss_D.backward()
                disc_optimizer.step()
            running_warp_loss += perceptual_warp_loss.item()
            running_gen_loss += perceptual_gen_loss.item()
            if global_step % checkpoint_interval == 0:
                save_checkpoint(
                    model, optimizer, global_step, checkpoint_dir, global_epoch, prefix=Project_name
                )
            if global_step % evaluate_interval == 0 or global_step == 100 or global_step == 500:
                with torch.no_grad():
                    evaluate(model, val_data_loader)
            prog_bar.set_description(
                "epoch: %d step: %d running_warp_loss: %.4f running_gen_loss: %.4f"
                % (global_epoch, global_step, running_warp_loss / (step + 1), running_gen_loss / (step + 1))
            )
            writer.add_scalar("running_warp_loss", running_warp_loss / (step + 1), global_step)
            writer.add_scalar("running_gen_loss", running_gen_loss / (step + 1), global_step)
            writer.add_scalar("gan_ramp", gan_ramp, global_step)
            global_step += 1
            if stop_step is not None and global_step >= stop_step:
                break
        global_epoch += 1
    if (args.max_steps > 0 or args.max_epochs > 0) and global_step > finetune_start_step:
        if checkpoint_interval <= 0 or global_step % checkpoint_interval != 0:
            save_checkpoint(model, optimizer, global_step, checkpoint_dir, global_epoch, prefix=Project_name)
print("end")
