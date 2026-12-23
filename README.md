# Kidney Disease Prediction with Batch and Incremental Learning

Predicts chronic kidney disease (CKD) from clinical measurements, and compares batch models with models that learn from data as it arrives. A separate experiment applies transfer learning to image classification.

## What’s inside

**CKD prediction**
- Cleans and encodes the raw data, including missing values and inconsistent labels
- Compares ten scikit-learn classifiers (KNN, SVM, tree ensembles, Naive Bayes, LDA, logistic regression and others)
- Trains incrementally with `SGDClassifier`, `GaussianNB` and River
- Explores concept drift by altering the data stream partway through

**Transfer learning**
- Fine-tunes a pretrained ResNet18 on CIFAR-10 with random crop and flip augmentation

## Files

| File | Description |
|---|---|
| `ml_project_updated_(1).py` | All experiments, exported from a Colab notebook |
| `kidney_disease.csv` | 400 patient records (250 CKD, 150 not CKD) |
| `try.csv` | Two unlabeled samples for trying predictions |

## Running it

The script is a notebook export, so it is best run cell by cell in Google Colab. A GPU is recommended for the ResNet18 section, which trains for 50 epochs.

```bash
pip install numpy "pandas<3" matplotlib seaborn scikit-learn torch torchvision river
```

## Known limitations

- The script does not run top to bottom as plain Python. It contains a notebook command (`!pip install river`).
- The later sections need `synthetic_try_data.csv`, which is not in the repository, and use variables that are never defined (`X_full`, `y_full`, `sgd_preds_f1`).
- Some incremental models train on the full dataset, including test rows, so their accuracy is overstated.
- Models trained on unscaled data are later given scaled inputs, so those predictions are unreliable.
