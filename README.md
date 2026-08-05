# Amazon Product Recommendation System

Building and benchmarking recommendation engines — popularity-based, collaborative filtering, and matrix factorization — on 7.8M+ real Amazon electronics ratings.

![Python](https://img.shields.io/badge/Python-3-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![scikit--surprise](https://img.shields.io/badge/scikit--surprise-Collaborative%20Filtering-orange)
![pandas](https://img.shields.io/badge/pandas-Data%20Wrangling-150458?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-Unspecified-lightgrey)

## Overview

Online retailers carry more inventory than any single customer can browse, and that overload drives decision fatigue and lost sales. This project tackles that problem directly: given a large-scale Amazon electronics ratings dataset, it builds and compares several recommendation strategies to surface products a given user is likely to rate highly.

The work covers the full pipeline — cleaning a ~7.8 million row ratings dataset down to a dense, modelable subset, exploratory data analysis, and progressively more sophisticated recommenders, each evaluated with the same accuracy and ranking metrics so the approaches can be compared head-to-head.

## Approach / Methodology

**Data preparation**
- Loaded the raw `ratings_Electronics` dataset (`user_id`, `prod_id`, `rating`, `timestamp`) and dropped the timestamp column.
- Filtered to users with **at least 50 ratings** and products with **at least 5 ratings**, reducing the working set to a dense subset suitable for modeling.
- Performed exploratory data analysis: dataset shape, dtypes, missing-value checks, rating distribution, summary statistics, and most-active users.

**Model 1 — Rank/Popularity-Based Recommendation**
- Recommends the top-N products ranked by average rating, subject to a minimum interaction-count threshold (tested at 50 and 100 minimum interactions). A non-personalized baseline useful for new/cold-start users.

**Model 2 — Collaborative Filtering (Similarity-Based, via `surprise`)**
- **User-user KNN** (`KNNBasic`) using cosine/MSD similarity to find nearest-neighbor users and predict ratings.
- **Item-item KNN** (`KNNBasic`) using similarity between products instead of users.
- Both variants were hyperparameter-tuned with `GridSearchCV` (`k`, `min_k`, similarity metric, `user_based` flag) and compared against their untuned baselines.

**Model 3 — Model-Based Collaborative Filtering (Matrix Factorization)**
- **SVD** (Singular Value Decomposition) to learn latent user/item factors from the sparse rating matrix.
- Tuned via `GridSearchCV` over `n_epochs`, `lr_all`, and `reg_all`.

**Evaluation**
- Consistent train/test split (80/20, `random_state=42`) across all models via `surprise`'s `train_test_split`.
- Metrics: **RMSE** for rating-prediction accuracy, plus **Precision@k**, **Recall@k**, and **F1-score@k** (k=10, relevance threshold=3.5) for ranking quality — implemented as custom evaluation functions applied uniformly to every model.

## Dataset

- **Source:** Amazon Electronics product ratings (`ratings_Electronics.csv`), user-product-rating-timestamp interactions only — no product metadata or review text, by design, to avoid bias.
- **Raw size:** ~7.82 million ratings.
- **After filtering** (users ≥ 50 ratings, products ≥ 5 ratings): **65,290 ratings** across **1,540 unique users** and **5,689 unique products**.
- Dataset file is tracked with **Git LFS** in this repo.

## Tech Stack

- **Python 3** (Jupyter / Google Colab notebook)
- **pandas**, **numpy** — data loading and wrangling
- **matplotlib**, **seaborn** — exploratory visualization
- **scikit-surprise** (`surprise`) — `KNNBasic`, `SVD`, `Reader`, `Dataset`, `GridSearchCV`, `train_test_split`, `accuracy`
- **scikit-learn** (`sklearn.metrics`) — supporting evaluation utilities

## Key Results

All models evaluated on the same held-out test split (Precision/Recall/F1 @k=10, threshold=3.5):

| Model | RMSE | Precision@10 | Recall@10 | F1@10 |
|---|---|---|---|---|
| User-user KNN (baseline) | 1.0012 | 0.855 | 0.858 | 0.856 |
| User-user KNN (tuned) | 1.0015 | 0.855 | 0.858 | 0.856 |
| Item-item KNN (baseline) | 0.9950 | 0.838 | 0.845 | 0.841 |
| Item-item KNN (tuned) | 0.9659 | 0.836 | 0.867 | 0.851 |
| SVD (baseline) | 0.8882 | 0.853 | 0.880 | 0.866 |
| **SVD (tuned)** | **0.8838** | **0.853** | **0.886** | **0.869** |

The tuned **SVD matrix factorization model performed best overall**, achieving the lowest RMSE and the highest F1-score@10, giving the best balance of rating-prediction accuracy and ranking quality among the models tested. Item-item KNN benefited noticeably from hyperparameter tuning (RMSE improved from 0.995 to 0.966), while the user-user KNN model showed negligible change after tuning.

## How to Run

1. Clone the repository (the ratings CSV is stored via Git LFS, so make sure `git-lfs` is installed):
   ```bash
   git lfs install
   git clone https://github.com/advayiscoding/Amazon_Product_Recomendation_System.git
   cd Amazon_Product_Recomendation_System
   ```
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn scikit-surprise
   ```
3. Open the notebook (`Recommendation_Systems_Learner_Notebook_Full_Code_updated (2).ipynb`) in Jupyter, or upload it to Google Colab (recommended, since `scikit-surprise` can be finicky to install locally).
4. If running in Colab, update the dataset path to wherever `ratings_Electronics.csv` is mounted/uploaded, then run all cells top to bottom.

## Skills Demonstrated

- Large-scale data cleaning and sparsity reduction (7.8M → 65K rows) with justified filtering criteria
- Exploratory data analysis and descriptive statistics on real-world interaction data
- Popularity-based, neighborhood-based (user-user / item-item collaborative filtering), and latent-factor (SVD) recommendation techniques
- Hyperparameter tuning with `GridSearchCV` and rigorous baseline-vs-tuned model comparison
- Recommender-system evaluation: RMSE, Precision@k, Recall@k, F1-score@k
- Building reusable evaluation and top-N recommendation functions with the `surprise` library
