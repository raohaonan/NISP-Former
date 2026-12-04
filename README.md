# NISP-Former

NISP-Former uses frame-aligned HRF-informed priors for resting-state fMRI classification.

![NISP-Former framework](assets/framework.jpg)

## Install

```bash
python -m pip install -r requirements.txt
# Optional for GPU Wiener deconvolution with CUDA 13
python -m pip install -r requirements-cuda13.txt
```

## Generate the HRF prior

![Voxelwise HRF fitting and Wiener deconvolution](assets/hrf_pipeline.png)

Start with preprocessed BOLD scans named `<subject>.nii.gz` and an MNI152 2 mm brain mask. Use the acquisition TR to fit voxelwise HRFs, perform iterative Wiener deconvolution, and produce binary priors aligned to the BOLD frames.

```bash
python -m nisp_final.preprocess --native-dir datasets/asd/native \
  --manifest splits/asd_diagnosis.json --mask /path/to/MNI152_T1_2mm_brain_mask.nii.gz \
  --tr 2.5 --backend gpu --output processed/asd
```

## Train and test

```bash
python train.py --manifest splits/asd_diagnosis.json --cache processed/asd/subjects \
  --output runs/asd

python test.py --manifest splits/asd_diagnosis.json --cache processed/asd/subjects \
  --checkpoint-root runs/asd --output outputs/asd_test
```

## Estimate forward energy

```bash
python power_cost/measure_power.py --checkpoint runs/asd/fold_1/checkpoint_best.pt \
  --subject-dir processed/asd/subjects/sub-0001 --output outputs/asd_energy.json
```
