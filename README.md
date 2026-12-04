# NISP-Former

NISP-Former classifies resting-state fMRI scans using BOLD and an HRF-informed binary prior aligned to every input frame. The model contains a four-stage NR-Extractor with PG-LIF and an eight-block, eight-head TD-Encoder with DP-LIF. Each subject is represented by 48 frames at a spatial size of 64 × 80 × 64.

## Environment

The reference environment uses Python 3.12.14, PyTorch 2.13.0 with CUDA 13, and SpikingJelly 0.0.0.0.14. Select the PyTorch wheel for your device and install the pinned dependencies.

```bash
python -m pip install -r requirements.txt
# Optional CUDA 13 backend for Wiener deconvolution
python -m pip install -r requirements-cuda13.txt
```

## AMRD-ASD five-fold split

Diagnosis and sex classification use separate subject-level five-fold splits. Within each fold, all records from one participant stay in the same partition. The archived test sets are disjoint across folds, and each sex-classification test set has equal numbers of participants from each class. Validation subjects are sampled from the remaining participants with stratification by task label. The rest form the training set.

## Generate a voxelwise HRF-informed prior

Start with preprocessed 4D BOLD in MNI space, for example from DeepPrep. Supply the MNI152 2 mm template brain mask. The program aligns that mask to the scan grid by nearest-neighbor resampling. The filter and voxelwise rsHRF fit use the scan's acquisition TR. The full input time series goes through 0.01–0.08 Hz filtering, local event peak detection, canonical HRF fitting with a time derivative, then iterative Wiener deconvolution. The fitter uses four microtime bins per TR, a 24 s nominal HRF window and an onset delay search of 4–8 s.

For each valid voxel, the code standardizes the recovered signal over the full time series using its sample standard deviation with an offset of 10⁻⁸ in the denominator. A frame is marked as an event when its standardized signal is at least 1. The full binary NIfTI shares the original grid and frame order. The model caches take the same first 48 frames and the same center crop from BOLD and the binary prior.

Name each available scan `<subject>.nii.gz` using the IDs in the selected manifest. The code reads TR in priority order from `--tr`, a same-stem BIDS JSON `RepetitionTime`, the cohort's `acquisition.json` if inputs are in a `native/` directory, or the NIfTI header with declared temporal units. The study's AMRD-ASD and AMRD SZ data use TR 2.50 s and COBRE uses 2.00 s. For PD, use each scan's acquisition metadata.

```bash
python -m nisp_final.preprocess --native-dir datasets/asd/native \
  --manifest splits/asd_diagnosis.json --mask /path/to/MNI152_T1_2mm_brain_mask.nii.gz \
  --tr 2.5 --backend gpu --output processed/asd
```

For a single subject, use `--scan /path/to/bold.nii.gz` instead of `--native-dir` and `--manifest`. Use `--backend cpu` for CPU Wiener deconvolution. The cohort command writes cropped `fmri.npy`, `frame_prior.npy` and the full `event_prior.nii.gz` under `processed/asd/subjects/<subject>/`, and prints the processing time for each scan. The same ASD cache serves both tasks. Repeating the command regenerates the priors.

## Train and test

The default configuration uses 300 epochs, batch size 10, SGD with learning rate 0.005 and momentum 0.9, cosine scheduling, and BF16 autocast for GPU training. Validation and test use FP32. Set `--device cpu --precision fp32` to train on CPU. Folds run sequentially by default. Add `--fold 1` to run one fold.

```bash
python train.py --manifest splits/asd_diagnosis.json --cache processed/asd/subjects \
  --output runs/asd_diagnosis --epochs 300 --batch-size 10

python test.py --manifest splits/asd_diagnosis.json --cache processed/asd/subjects \
  --checkpoint-root runs/asd_diagnosis --output outputs/asd_diagnosis_test
```

For sex classification, use `splits/asd_sex.json` and separate training and test output directories.

`train.py` trains only on the fold's training subjects and evaluates its validation subjects after each epoch. It chooses the highest validation ACC, then higher positive-class F1 on an ACC tie, then the earliest epoch on a complete tie. Each fold saves the selected weights as `checkpoint_best.pt` and the corresponding metrics in `validation.json`. Each invocation starts training from epoch one.

`test.py` loads the validation-selected checkpoint for each requested fold and evaluates only its test subjects. Use the same manifest as for training. Outputs include per-subject predictions, per-fold ACC, SEN, SPE and positive-class F1, the mean across folds, and metrics from the pooled held-out predictions.

## Forward energy estimation

```bash
python power_cost/measure_power.py \
  --checkpoint runs/asd_diagnosis/fold_1/checkpoint_best.pt \
  --subject-dir processed/asd/subjects/sub-0001 --frames 48 \
  --output outputs/asd_energy.json
```

The code traces real batch-one FP32 evaluation forwards with spiking state reset per sample. Dense BOLD convolutions, real-valued products and DP-LIF difference projections use 4.6 pJ per MAC. Products with binary spike operands use 0.9 pJ per estimated AC, weighted by that operand's observed nonzero fraction. The report includes the MAC and AC estimates, spiking rate, input shape, sample count and two energy estimates in mJ/sample.

- `mac_ac_mJ_per_sample` covers MACs and ACs.
- `total_with_gate_mJ_per_sample` adds PG-LIF membrane gating and DP-LIF scalar arithmetic at 3.7 pJ per multiplication and 0.9 pJ per addition or subtraction. The DP-LIF difference projection is already included in the MAC total.

Routing and pooling counts are reported separately. The energy estimate covers the network forward. The preprocessing entry reports its own wall-clock time. Pass multiple subject directories to report their mean. For 12 or 24 frames, run the command with the corresponding `--frames` value.

## Code map

| Path | Implementation |
| --- | --- |
| `model/` | NR-Extractor, TD-Encoder, PG-LIF, DP-LIF and event routing |
| `nisp_final/preprocess.py` | NIfTI input, mask alignment and prior generation |
| `nisp_final/hrf.py`, `hrf_fit.py`, `wiener_cuda.py` | Voxelwise fitting, Wiener deconvolution and thresholding |
| `rsHRF-master/` | Vendored reference computations and [upstream license](rsHRF-master/LICENSE) |
| `nisp_final/splits.py` | Subject-level split generation |
| `train.py`, `test.py` | Release training and independent testing entry points |
| `power_cost/measure_power.py` | Forward energy entry point |
