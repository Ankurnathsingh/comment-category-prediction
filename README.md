# Comment Category Prediction Challenge

A two-stage machine learning pipeline for multi-class comment category prediction (`label` ∈ {`0`, `1`, `2`, `3`}), combining metadata-based gradient boosting (Stage 1) with character and word TF-IDF text classification (Stage 2).

## Repository Structure

```text
.
├── comment-category-prediction.ipynb              # Main EDA, modeling, and submission notebook
├── comment-category-prediction-challenge/         # Dataset directory (ignored by git; download from Kaggle)
│   ├── train.csv                                  # Training dataset (198,000 rows, 15 columns)
│   ├── test.csv                                   # Test dataset (102,000 rows, 14 columns)
│   └── Sample.csv                                 # Sample submission format (102,000 rows)
├── .gitignore
└── README.md
```

## Dataset Overview

Dataset source: [Kaggle — Comment Category Prediction Challenge](https://www.kaggle.com/competitions/comment-category-prediction-challenge/data)

- **Training set (`train.csv`)**: `198,000` samples with `15` columns:
  - **Temporal & ID**: `created_date`, `post_id`
  - **Engagement & numeric signals**: `emoticon_1`, `emoticon_2`, `emoticon_3`, `upvote`, `downvote`, `if_1`, `if_2`
  - **Demographic / attribute tags**: `race`, `religion`, `gender` (`145,423` missing in train; `75,269` missing in test), `disability` (`bool`)
  - **Text**: `comment` (`1` missing in train; `0` missing in test)
  - **Target (`label`)**:
    - Class `0`: `114,173`
    - Class `2`: `62,440`
    - Class `1`: `15,918`
    - Class `3`: `5,469`
- **Test set (`test.csv`)**: `102,000` samples with the same feature columns (excluding `label`).

## Modeling Approach

### 1. Exploratory Data Analysis & Feature Engineering
- Numeric interaction features (`emoticon_1..3`, `upvote`, `downvote`, `if_1`, `if_2`) are heavily right-skewed.
- Spearman correlation highlights a strong monotonic relationship between `if_2` and `label` (`0.8316`), compared to linear Pearson correlation (`0.2329`).
- Temporal features extracted from `created_date`: `year`, `month`, `day`, `day_of_week`, `hour`, `minute`, and `is_weekend` (`created_date` and `post_id` are dropped afterward).
- Evaluation uses an 80/20 stratified train/validation split (`random_state=42`: `158,400` training / `39,600` validation samples).

### 2. Stage 1 — Metadata Classifier (`XGBoost`)
- **Preprocessing (`ColumnTransformer`)**:
  - Skewed numeric columns (`emoticon_1`, `emoticon_2`, `emoticon_3`, `upvote`, `downvote`, `if_1`, `if_2`): median imputation → `np.log1p` → `StandardScaler`.
  - Temporal numeric columns (`year`, `month`, `day`, `day_of_week`, `hour`, `minute`): median imputation → `StandardScaler`.
  - Categorical columns (`race`, `religion`, `gender`): constant `"unknown"` imputation → `OneHotEncoder(handle_unknown="ignore")`.
- **5-Fold Cross-Validation (Macro F1)**:
  - Logistic Regression (`class_weight="balanced"`): `0.5599`
  - Decision Tree (`class_weight="balanced"`): `0.5471`
  - Random Forest (`class_weight="balanced"`): `0.6164`
  - XGBoost: `0.6181`
  - Gradient Boosting: `0.6183`
- **Hyperparameter Tuning (`GridSearchCV`, 3-fold)**:
  - Best Macro F1: `0.6199` with `learning_rate=0.01`, `max_depth=5`, `n_estimators=200`, `subsample=0.8`.
- **Stage 1 Validation Performance**: `0.8783` accuracy, `0.6193` Macro F1 (metadata alone fails to separate minority class `3`).

### 3. Stage 2 — Text Classifier (`TF-IDF` + `LogisticRegression`)
- **Text Vectorization (`300,000` sparse features)**:
  - Word TF-IDF: `ngram_range=(1, 3)`, `min_df=3`, `max_df=0.9`, `sublinear_tf=True`, `max_features=200_000`
  - Character TF-IDF: `analyzer="char"`, `ngram_range=(3, 6)`, `min_df=3`, `sublinear_tf=True`, `max_features=100_000`
- **Model**: `LogisticRegression(max_iter=300, class_weight="balanced", n_jobs=-1)` trained on samples with `label != 0`.
- **Stage 2 Validation Macro F1 (on `label != 0` subset)**: `0.8146`.

### 4. Combined Two-Stage Validation Results
For final predictions, comments predicted as `0` by Stage 1 remain `0`, while comments predicted as non-zero (`!= 0`) are re-classified into `{1, 2, 3}` by Stage 2:

| Metric / Class | Precision | Recall | F1-Score | Support |
| --- | :---: | :---: | :---: | ---: |
| Class `0` | 0.96 | 0.95 | 0.96 | 22,835 |
| Class `1` | 0.73 | 0.84 | 0.78 | 3,183 |
| Class `2` | 0.89 | 0.85 | 0.87 | 12,488 |
| Class `3` | 0.58 | 0.74 | 0.65 | 1,094 |
| **Accuracy** | — | — | **0.90** | **39,600** |
| **Macro Avg** | **0.79** | **0.84** | **0.81** (`0.8128`) | **39,600** |
| **Weighted Avg** | **0.91** | **0.90** | **0.90** | **39,600** |

## Local Setup & Usage

1. **Download the dataset**:
   Download and extract the competition files from [Kaggle — Comment Category Prediction Challenge](https://www.kaggle.com/competitions/comment-category-prediction-challenge/data) (or via Kaggle CLI: `kaggle competitions download -c comment-category-prediction-challenge`) into `comment-category-prediction-challenge/` so that `train.csv`, `test.csv`, and `Sample.csv` reside inside that folder.
2. **Install dependencies**:
   ```bash
   pip install numpy pandas scipy scikit-learn xgboost matplotlib seaborn jupyter
   ```
3. **Run the notebook**:
   ```bash
   jupyter notebook comment-category-prediction.ipynb
   ```
   Running all cells generates `submission.csv` in the project root directory.

## Updates Made From the Kaggle Export

- Renamed the exported notebook to `comment-category-prediction.ipynb`.
- Replaced `/kaggle/input/comment-category-prediction-challenge/*.csv` and `/kaggle/working/submission.csv` with local relative paths (`comment-category-prediction-challenge/` and `submission.csv`), keeping a fallback to `/kaggle/input/` if executed on Kaggle.
- Moved `np.log1p` transformation of skewed columns into the `ColumnTransformer` pipeline so it applies consistently across training, validation, and test inference.
- Fixed the XGBoost parameter name in the final Stage 1 pipeline (`model__subsample=0.8` → `subsample=0.8`).
- Added `.fillna("")` for test `comment` text prior to TF-IDF vectorization.
