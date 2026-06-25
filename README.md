# A Novel Approach to Improve Prediction Using Machine Learning

### Fake vs Real Social Media Profile Detection using NLP + SVM + Decision Tree

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=flat-square&logo=scikit-learn)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?style=flat-square&logo=jupyter)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## Overview

This project presents a novel machine learning approach to detect **fake social media profiles** from real ones using **NLP-based features** extracted from usernames and bio text. Two models are trained, compared, and evaluated: **Support Vector Machine (SVM)** and **Decision Tree Classifier**.

---

## Problem Statement

Social media platforms face a growing challenge of fake, bot, and spam accounts. Traditional rule-based detection systems are easily bypassed. This project proposes a **data-driven ML approach** using textual and pattern-based features to classify profiles as real or fake with high accuracy.

---

## Key Features

- NLP feature extraction from **bio text** and **username patterns**
- Binary classification: `0 = Real`, `1 = Fake`
- Two ML models: **SVM (RBF Kernel)** and **Decision Tree**
- 5-Fold **Stratified Cross-Validation**
- **ROC-AUC** scoring and confusion matrix analysis
- Feature importance visualization

---

## Features Used

| Feature | Description |
|---|---|
| `bio_length` | Character length of bio |
| `bio_word_count` | Word count in bio |
| `bio_exclamation_count` | Number of `!` in bio |
| `bio_caps_ratio` | Ratio of uppercase letters |
| `bio_emoji_density` | Density of non-ASCII characters (emojis) |
| `bio_has_url` | Bio contains URL/link |
| `bio_has_money_keywords` | Words like "earn", "crypto", "free", "$" |
| `bio_has_follow_keywords` | Words like "follow", "f4f", "promo" |
| `bio_empty` | Bio is completely empty |
| `username_length` | Length of username |
| `username_digit_ratio` | Ratio of digits in username |
| `username_consecutive_digits` | Long digit sequences (e.g. `9843921`) |

---

## Project Structure

```
novel-ml-prediction/
│
├── data/
│   ├── generate_dataset.py       # Synthetic dataset generator
│   └── profiles_dataset.csv      # Generated dataset (500 profiles)
│
├── notebooks/
│   └── fake_profile_detection.ipynb   # Main Jupyter Notebook
│
├── models/
│   ├── eda_distributions.png     # EDA feature plots
│   ├── correlation_heatmap.png   # Feature correlation
│   ├── decision_tree_viz.png     # Decision Tree structure
│   ├── roc_confusion.png         # ROC curves + Confusion matrix
│   └── feature_importance.png   # Top features bar chart
│
├── requirements.txt
└── README.md
```

---

## Results

| Model | Accuracy | ROC-AUC | CV Mean |
|---|---|---|---|
| SVM (RBF Kernel) | ~95% | ~0.98 | ~94% |
| Decision Tree | ~92% | ~0.95 | ~91% |

> SVM outperforms Decision Tree in generalization across cross-validation folds.

---

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/Rapolu-mahanthi/novel-ml-prediction.git
cd novel-ml-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the dataset
python data/generate_dataset.py

# 4. Open the Jupyter Notebook
jupyter notebook notebooks/fake_profile_detection.ipynb
```

---

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
jupyter
nbformat
```

---

## Author

**Rapolu Mahanthi**  
B.Tech — Artificial Intelligence & Data Science  
Hyderabad, Telangana, India  
GitHub: [@Rapolu-mahanthi](https://github.com/Rapolu-mahanthi)

---

## License

This project is licensed under the MIT License.
