# Intracranial Hemorrhage Detection from Head CT

Multi-label deep-learning classifier (any / epidural / intraparenchymal / intraventricular / subarachnoid / subdural) trained on a random subset of the RSNA 2019 Brain CT Hemorrhage dataset, built to run end to end on a free Colab T4 GPU.

> **Research prototype. Not a medical device and not for clinical use.**

## What this project does
- Downloads a random subset of the RSNA dataset from Kaggle (the full set is hundreds of GB)
- Converts DICOM to Hounsfield units and stacks three CT windows as RGB (brain, subdural, bone)
- Splits **by patient** so slices from one patient never appear in more than one split
- Fine-tunes EfficientNet-B0 (pretrained on ImageNet) for 6 labels, with mixed precision
- Evaluates on a held-out test set with bootstrap confidence intervals, PR and calibration curves
- Explains predictions with Grad-CAM and checks for reliance on the image background

## Data
1,476 axial slices from 1,355 patients (about 51% with hemorrhage, enriched on purpose). I sampled 3,994 slices, but the Kaggle download was slow and was stopped after 1,476 files, so all results use those 1,476. "No hemorrhage" means none was labelled; those scans can still show other abnormalities.
Split: 1,033 train / 215 validation / 228 test slices.

## Results (held-out test set, 228 slices)
| Class | Positives | AUC (95% CI) | Average precision |
|---|---|---|---|
| any | 131 | **0.929** (0.894-0.961) | 0.940 |
| epidural | 37 | 0.795 (0.709-0.877) | 0.448 |
| intraparenchymal | 53 | 0.886 (0.832-0.931) | 0.715 |
| intraventricular | 40 | 0.934 (0.898-0.964) | 0.786 |
| subarachnoid | 46 | 0.828 (0.770-0.880) | 0.501 |
| subdural | 44 | 0.801 (0.732-0.859) | 0.471 |

For `any`, at a threshold of 0.583 chosen on the validation set only: **sensitivity 0.84, specificity 0.887** (TP 110, FN 21, FP 11, TN 86).

![ROC, precision-recall and calibration](results/curves.png)
![Grad-CAM examples](results/gradcam.png)

## Background check
Heatmaps sometimes highlighted the scanner table, so I tested it directly by scoring the test set with the background blacked out (head only) and with the head blacked out (background only):

| Input | AUC (any) |
|---|---|
| Original | 0.929 |
| Head only | 0.922 |
| Background only | 0.532 |

Removing the background changed AUC by -0.003 to +0.019 (95% CI), so there was no evidence of reliance on non-anatomical cues. The head mask is a simple threshold, so this is a screening check, not proof.

## Limitations
- **Enriched prevalence.** The sample is about 50% positive versus about 14% in the full dataset. AUC, sensitivity and specificity are unaffected, but precision and average precision are inflated. At 14% prevalence the same sensitivity and specificity give a precision of roughly 55%.
- **Small subset and test set.** 1,476 slices of a dataset with over 750,000. Subtype confidence intervals are wide (37-53 positive test slices each), so differences between subtypes should not be over-interpreted.
- **Weaker on thin or subtle bleeds.** Epidural, subdural and subarachnoid AUCs are lower than intraventricular and intraparenchymal.
- **Probabilities are not well calibrated.** For example, predictions around 0.2-0.3 corresponded to roughly 8% observed hemorrhage, and mid-range predictions were under-confident. The class-weighted loss and the enriched sample both distort probabilities, so treat outputs as ranking scores, not risk estimates.
- **Grad-CAM is coarse** (7x7 feature map upsampled) and was **not validated against lesion annotations**. Some heatmaps highlighted regions unrelated to the labelled bleed, and several false positives showed heat over the ventricles and midline.
- **2D slices only**, with no 3D or series context, and **no external validation** on a different hospital or scanner.
- Results come from one random split and one training run.

## Reproduce
1. Create a Kaggle API token and accept the [competition rules](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection/rules)
2. Open `ich_detection.ipynb` in Google Colab with a GPU runtime
3. Run the cells from the top. The download step is slow (roughly 0.3-0.6 s per file) and resumable, and you can stop it early and continue with the files already downloaded

The notebook is the record of the run that produced the numbers above. Cells share variables with earlier cells, so run them in order within one session. `results/slice_ids.csv` lists the exact 1,476 slices used for the reported results, and `results/best.pt` holds the trained weights.

## Data and citation
Flanders AE et al. The RSNA Brain CT Hemorrhage Dataset. *Radiology: Artificial Intelligence* 2020;2(3). The data is not included in this repository; follow the RSNA and Kaggle terms.
