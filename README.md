# DeepFake-Detector

[![CI](https://github.com/Arnav000/DeepFake-Detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Arnav000/DeepFake-Detector/actions/workflows/ci.yml)

**[Live demo](https://deepfake-detector-000.streamlit.app/)**: recognises StyleGAN faces, but calls almost every SDXL or FLUX.1 face real. The app sleeps after 12 hours without visitors; if it's asleep, click the wake-up button and give it a few minutes to start.

Tells real face photos from GAN-generated ones. A ResNet50 pretrained on ImageNet is fine-tuned on the [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) dataset: real faces from NVIDIA's Flickr-Faces-HQ, generated faces from StyleGAN. A small Streamlit app runs the trained model on uploaded images.

Despite the repository name, this detects **fully generated faces**, not face swaps or edited video. It is near-perfect on StyleGAN faces and **no better than chance on faces from diffusion models**; see [Does it work on other generators?](#does-it-work-on-other-generators) and [Limitations](#limitations).

<img src="docs/app_generated.png" width="49%" alt="The app labelling a generated test face as likely generated, over 99%"> <img src="docs/app_borderline.png" width="49%" alt="The app declining to call a real photo scored at 56%">

## Results

All numbers are for the dataset's `test/` split (10,000 real and 10,000 generated faces), scored once. Checkpoints and the calibration temperature are chosen on `valid/`. Trained on one RTX 4060 Laptop GPU.

### Main model

ResNet50 with `layer4` fine-tuned, full augmentation, all 100,000 training images, 10 epochs (about 45 minutes), seed 0.

| Images | Accuracy | Precision | Recall | F1 | ROC-AUC | ECE |
|---:|---:|---:|---:|---:|---:|---:|
| 20,000 | 99.89% | 99.91% | 99.88% | 0.9989 | 1.0000 | 0.0007 |

- 95% bootstrap interval for accuracy: 99.85% to 99.94%.
- 21 mistakes: 9 real faces flagged as generated, 12 generated faces missed.
- Calibration was already good. Temperature scaling (T = 1.21) leaves ECE below 0.001.

<img src="docs/confusion_matrix.png" width="32%" alt="Confusion matrix"> <img src="docs/roc_curve.png" width="32%" alt="ROC curve"> <img src="docs/reliability.png" width="32%" alt="Reliability diagram before and after temperature scaling">

### Is the test set clean?

The [data audit](#experiments) checks two ways a score this high could be hollow.

- **Near-duplicates across splits.** 2,297 of the 10,000 test fakes (23%) are near-copies of a training image: the same generated face with small pixel differences. Every confirmed copy except one is a generated face.
- **Copies don't inflate the score.** The model catches 99.96% of test fakes that have a training copy and 99.86% of those that don't, and the 95% intervals overlap (99.87–100.00% against 99.78–99.94%). It is recognising generator traces, not memorising faces.
- **No metadata shortcut.** Every image in every split is a 256×256 JPEG, and the average JPEG quantisation is identical across classes. A classifier on file size and JPEG settings alone reaches a test ROC-AUC of 0.55, where 0.5 is chance.

Candidate copies are proposed by a 64-bit difference hash, then confirmed by mean pixel difference. Of the 29,236 hash matches, 6,960 paired a real face with a generated one and so can't be copies. The closest of those differs by 15.5 out of 255, and a pair counts as a copy below 10.

### Ablations

Each configuration trained on a random 20,000-image subset with seeds 0, 1 and 2. Mean ± standard deviation across seeds.

| Config | Test accuracy | Test ROC-AUC | Best valid loss | ECE before → after calibration |
|---|---:|---:|---:|---:|
| Frequency-spectrum baseline | 62.49% | 0.6689 | n/a | 0.0155, not calibrated |
| `head-only` (frozen backbone) | 84.23 ± 0.21% | 0.9235 ± 0.0007 | 0.3934 ± 0.0007 | 0.0928 → 0.0205 |
| `no-augment` | 98.92 ± 0.08% | 0.9994 ± 0.0001 | 0.0284 ± 0.0026 | 0.0053 → 0.0027 |
| `layer4` (default) | 99.29 ± 0.01% | 0.9997 ± 0.0000 | 0.0192 ± 0.0013 | 0.0023 → 0.0017 |
| `no-jpeg-augment` | 99.37 ± 0.02% | 0.9998 ± 0.0000 | 0.0162 ± 0.0015 | 0.0022 → 0.0018 |
| `full-finetune` | 99.76 ± 0.05% | 1.0000 ± 0.0000 | 0.0061 ± 0.0004 | 0.0011 → 0.0009 |

What this shows:

- **ImageNet features alone aren't enough.** A linear head on the frozen backbone reaches 84%. Fine-tuning `layer4` closes almost all of the gap, and fine-tuning everything adds another 0.5 points.
- **There's no easy frequency artefact.** Real and generated faces have nearly identical average spectra (`docs/spectrum.png`), and the spectrum baseline reaches only 62%. The CNN is finding something subtler.
- **Augmentation helps.** Removing it costs 0.4 points and makes the model less calibrated.
- **JPEG augmentation is for robustness.** The test images are pristine dataset JPEGs, so it can't pay off here: removing it is 0.08 points better. It's kept because uploads are recompressed. Measuring that trade-off on recompressed test images is a natural next experiment.
- **Seeds barely matter.** Standard deviations are 0.01 to 0.2 points.

`full-finetune` is best on validation loss too. The main model still uses `layer4`, the cheaper setting; switching is a one-flag change (`--trainable all`).

### Where it fails

All 21 test mistakes of the main model, sorted by how wrong it was:

<img src="docs/test_errors.jpg" alt="Grid of the 21 misclassified test faces, each labelled with its true class and predicted probability of being generated">

The generated faces it misses are clean, photorealistic StyleGAN samples. The real photos it flags are mostly soft-focus or heavily retouched portraits, whose smooth skin resembles generated texture. This is a reading of 21 images, not a measured pattern.

### Does it work on other generators?

No. The same model, unchanged, scored on 256×256 aligned face crops it never saw:

| Source | Label | Images | Correct | Mean P(generated) | ROC-AUC vs original test |
|---|---|---:|---:|---:|---:|
| Original test (StyleGAN) | generated | 10,000 | 99.9% | 0.998 | 1.0000 |
| Original test (FFHQ photos) | real | 10,000 | 99.9% | 0.001 | 1.0000 |
| Stable Diffusion XL | generated | 6,602 | **0.2%** | 0.003 | **0.52** |
| FLUX.1 | generated | 6,105 | **0.1%** | 0.002 | **0.52** |
| CelebA-HQ photos | real | 4,911 | 99.9% | 0.001 | 1.0000 |

Each ROC-AUC swaps one side of the original test: diffusion faces against the FFHQ test photos, CelebA-HQ photos against the StyleGAN test faces.

- **Diffusion faces pass as real.** The model calls over 99.8% of them real, and its scores barely separate them from real photos (ROC-AUC 0.52, where 0.5 is chance).
- **It isn't just flagging anything unfamiliar.** Real photos from a different collection (CelebA-HQ) are still classified correctly 99.9% of the time.
- **It isn't the file format.** The external sets are PNG while the training data is JPEG. Saving 1,000 SDXL and 1,000 FLUX.1 faces as JPEG (quality 75) still leaves 98.9% and 99.7% of them called real (ROC-AUC 0.67 and 0.64).

So the 99.89% measures how well the model recognises StyleGAN's fingerprints, not generated faces in general. Fixing that would mean training on several generators and holding one out to test on.

The external faces come from BitMind's public Hugging Face datasets (one shard each of [SDXL](https://huggingface.co/datasets/bitmind/ffhq-256___stable-diffusion-xl-base-1.0_training_untransformed_faces), [FLUX.1](https://huggingface.co/datasets/bitmind/ffhq-256___FLUX.1-dev_training_faces) and [CelebA-HQ](https://huggingface.co/datasets/bitmind/celeb-a-hq_training_untransformed_faces)). They declare no licence, so no images from them are included here.

## How it works

- **Model.** ResNet50 with its final layer replaced by dropout and a single output. Only the last residual block (`layer4`) and the new head are trained, with a 10x lower learning rate for `layer4`. The frozen layers stay in inference mode, so their BatchNorm statistics keep their ImageNet values.
- **Training.** Binary cross-entropy on the output logit, AdamW with a cosine learning-rate schedule, early stopping on validation loss, and mixed precision on a GPU.
- **Augmentation.** Random crops, flips, blur, slight colour jitter, and random JPEG re-compression. Uploaded images are almost always recompressed, and a detector that relies on pristine pixels breaks on them.
- **Calibration.** After training, a single temperature is fitted on `valid/` so that the predicted probabilities match observed frequencies (temperature scaling). It changes how confident the model is, not which side of 0.5 any image falls on. The app uses it, so "80% generated" means about 80% of such images are generated.
- **Labels.** Fixed as real = 0, fake = 1, whatever order the folders are in. The checkpoint stores the class names, the temperature and the training config.

## Limitations

- **One generator.** Every fake in the training data comes from StyleGAN. On faces from Stable Diffusion XL and FLUX.1 the model is at chance and calls almost all of them real (see [above](#does-it-work-on-other-generators)). Don't use it on images from an unknown generator.
- **Aligned face crops only.** Training images are tightly cropped, centred faces. Group photos, full-body shots, or faces at the edge of the frame are outside what the model has seen.
- **Not a forensic tool.** The output is a probability from one classifier, not evidence. Don't use it to make decisions about real people.

## Setup

Requires Python 3.10 or newer.

```bash
pip install -e ".[app]"
```

For a GPU, install the matching PyTorch build first ([instructions](https://pytorch.org/get-started/locally/)). Use `".[app,dev]"` to include the test and lint tools.

Download the dataset from Kaggle and unzip it into `data/`. Both the archive's own layout (`data/real_vs_fake/real-vs-fake/...`) and the splits placed directly in `data/` work:

```
data/
  train/{real,fake}/
  valid/{real,fake}/
  test/{real,fake}/
```

## Usage

Train, then score the best checkpoint on `test/`:

```bash
deepfake-train --data-dir data --epochs 10
```

This writes `best_deepfake_model.pth` to the current folder, and the test report to `results/`: `results.md`, `metrics.json`, `confusion_matrix.png`, `roc_curve.png`, `reliability.png`, `predictions.csv` (one row per test image) and `history.json` (per-epoch numbers). `--trainable`, `--augment` and `--train-subset` select the ablation settings described under [Experiments](#experiments). Run `deepfake-train --help` for every option.

Score an existing checkpoint on any split:

```bash
deepfake-evaluate --data-dir data --split test --checkpoint best_deepfake_model.pth
```

To skip training, download the trained model (94 MB, the main model in [Results](#results)) from the [v0.2.0 release](https://github.com/Arnav000/DeepFake-Detector/releases/tag/v0.2.0) into the repository root:

```bash
gh release download v0.2.0 --repo Arnav000/DeepFake-Detector --pattern best_deepfake_model.pth
```

Run the app from the repository root. It loads `best_deepfake_model.pth` from there, and downloads the release model if the file is missing:

```bash
streamlit run app.py
```

To host it on [Streamlit Community Cloud](https://share.streamlit.io), create an app from this repository with `app.py` as the main file. Cloud installs `requirements.txt` (CPU-only PyTorch), and the app fetches the release model on first start, checking its SHA-256.

## Experiments

Run these in order. Each writes Markdown you can paste into [Results](#results).

**1. Audit the data** before trusting any score:

```bash
deepfake-audit --data-dir data
```

This writes `results/audit/`. It hashes every image (a 64-bit difference hash) to propose near-duplicates across splits, then confirms each candidate by its mean pixel difference. Real-vs-generated candidates can't be copies, so their pixel differences serve as a control for the threshold (`--pixel-threshold`, default 10 of 255). Confirmed copies go to `twins.csv`.

It also trains a classifier on file metadata alone (file size, resolution, format, JPEG quantisation). If that reaches a ROC-AUC well above 0.5, real and fake files differ in something other than the face, and the CNN may be using it.

After training, check whether copies inflate the score. This compares recall on test fakes that have a training copy against those that don't:

```bash
deepfake-audit --compare-predictions results/predictions.csv
```

**2. Baseline without deep learning:**

```bash
deepfake-baseline --data-dir data
```

This fits logistic regression on each image's radially averaged frequency spectrum, and plots the average spectrum of real and fake images in `spectrum.png`. GAN upsampling often leaves traces at high frequencies. However well this baseline does is the bar the CNN has to clear.

**3. Ablations over several seeds:**

```bash
deepfake-experiments --data-dir data --seeds 0 1 2 --train-subset 20000
```

| Config | What changes from the default |
|---|---|
| `layer4` | nothing (default: fine-tune `layer4` and the head, full augmentation) |
| `head-only` | only the head is trained: a linear probe on frozen ImageNet features |
| `full-finetune` | every layer is trained |
| `no-augment` | no training augmentation |
| `no-jpeg-augment` | every augmentation except JPEG re-compression |

Each run lands in `results/experiments/<config>/seed<n>/`, and `summary.md` reports mean ± standard deviation across seeds, alongside the frequency baseline. Finished runs are skipped, so an interrupted sweep resumes where it stopped. `--train-subset` trains each run on a random subset to keep the sweep affordable (15 runs). Report the subset size with the results. Each test report also includes 95% bootstrap intervals and a reliability diagram (`reliability.png`) before and after calibration.

Every configuration is scored on the same `test/` split, so use the table to report differences, not to choose a configuration. Choose on the validation loss column.

**4. Other generators.** Unpack a Hugging Face parquet shard of face crops into a folder (the image bytes are copied unchanged, since recompressing would alter the traces a detector uses), then score each folder against the original test split:

```bash
pip install -e ".[external]"
deepfake-generalize extract sdxl.parquet data/external/sdxl
deepfake-generalize score "SDXL=data/external/sdxl:fake" "CelebA-HQ photos=data/external/celebahq:real"
```

This writes `results/generalization/`. Include at least one real source from outside the training data as a control, so a drop on generated faces can't be explained by the model rejecting anything unfamiliar.

## Development

```bash
ruff check . && ruff format --check . && pytest
```

The tests build tiny image folders on the fly and use untrained weights, so they run offline in seconds. CI runs the same commands on every push.

```
app.py                         Streamlit app
src/deepfake_detector/
  dataset.py                   data loaders with fixed labels
  transforms.py                augmentations and the preprocessing shared with the app
  model.py                     ResNet50 detector, checkpoint save/load
  train.py                     training loop (deepfake-train)
  evaluate.py                  metrics, calibration, bootstrap intervals, plots (deepfake-evaluate)
  audit.py                     duplicate and metadata-shortcut checks (deepfake-audit)
  baseline.py                  frequency-spectrum logistic regression (deepfake-baseline)
  experiments.py               ablations across seeds (deepfake-experiments)
  generalize.py                scoring on faces from other generators (deepfake-generalize)
tests/                         pytest suite
```

## License

[MIT](LICENSE)
