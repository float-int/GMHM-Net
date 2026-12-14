# GMHM-Net

Run from the repository root with CUDA-enabled PyTorch, torchvision, FFmpeg and the dependencies in `requirements.txt`.

## Training

Use preprocessed data and place the split lists in `filelists/lrs2/train.txt` and `filelists/lrs2/test.txt`. Each line contains one relative clip ID such as `speaker/clip`, without the file extension.

```bash
python train_stage1.py --dataset_name lrs2 --pre_audio_root data/audio --landmarks_root data/landmarks

python train_stage2.py --dataset_name lrs2 --audio_root data/audio --face_img_root data/faces --sketch_root data/sketches --batch_size 16 --batch_size_val 16
```

## Single-video inference

Supply both trained checkpoints. Weights are not included in this repository.

```bash
python inference.py --input video.mp4 --audio audio.wav --stage1 path/to/landmark.pth --stage2 path/to/renderer.pth --output_dir outputs
```

## Acknowledgments

GMHM-Net is based on IP_LAP. We thank the authors for releasing their code. See the [IP_LAP license](third_party_notices/IP_LAP_LICENSE).
