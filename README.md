# Fraud Transaction Intelligence System

This is an end-to-end Machine Learning project. The goal is to look at credit card transactions, find patterns that show fraud and build a system that can spot activity.

> **Project Status:** In Progress 🚧

## Overview

Fraud with credit cards is a problem in online payments. Every day, millions of transactions happen. It's not possible to check each one by hand. That’s why this project is important.

The project tries to understand what makes a transaction suspicious. It looks at how fraudulent transactionsre different from normal ones. It builds features from the data and then uses Machine Learning to predict fraud.

The project follows a process. It starts with exploring the data. Then it creates features. After that, it builds models. Checks how well they work.

## Problem Statement

The main task is to create a fraud detection system using Machine Learning. The system must be able to tell the difference between transactions and fake ones.

One challenge is that fraud is rare. In the dataset, about half a percent of the transactions are fraudulent. This makes it hard for models to learn the patterns. The project will deal with this imbalance.

## Dataset Overview

The project uses a real credit card transaction dataset. It has around **1.85 million** records.

Dataset information | Details |

|---|---|

| Total transactions | 1,852,394 |

| Legitimate transactions | 1,842,743 |

| Fraudulent transactions 9,651 |

| Total original columns | 23 |

| Target variable. Is_fraud` |

| Fraud percentage | Approximately 0.52% |

### Target Variable

- `is_fraud = 0`: This is a transaction.

- `is_fraud = 1`: This is a fraudulent transaction.

The dataset is very unbalanced. Only a tiny part of the data shows fraud. This makes the problem harder but also more realistic.

*Note: The original dataset is stored locally. It is not included in the repository.*

## Work Completed So

### 1. Dataset Exploration

- Checked the shape of the data.

- Looked at the types of data in each column.

- Found values.

- Checked for records.

- Looked at statistics like mean, min, max.

- Studied how often fraud appears in the data.

- Found out that fraud is rare. A small percentage.

### 2. Feature Investigation and Selection

The project looked at columns to see if they could help detect fraud.

Features studied include:

- Transaction amount (`amt`)

- Card number (`cc_num`)

- Merchant name (`merchant`)

- Transaction category (`category`)

- Time of transaction

- Cardholder location

- Merchant location

- Customer details

Some features like card number or street addresses were seen as risky. They might cause overfitting. These are considered for removal.

### 3. Feature Engineering

Some new features have been. Explored.

**Transaction Time Features**

- Extracted the day of the week.

- Made a flag for weekends.

- Extracted the month and year.

- Created cyclical features using sine and cosine for days of the week.

- Grouped hours into time slots:

Early Morning

Daytime

Evening

Night

**Transaction Category**

- Looked at types of transactions.

- Applied one-hot encoding to turn categories into numbers.

**Transaction Amount**

- Studied the distribution of amounts.

- Found that most amounts are small but a few are very large.

- Used log transformation (`log1p`) to reduce skewness.

**Location Features**

- Looked at street, city, state and ZIP code.

- Checked how locations relate to cardholders.

- Chose state as a feature. Street, city and ZIP were dropped to avoid overfitting.

## Technologies Used

- **Python** – Used to write the code.

- **Pandas** – Used for data handling and analysis.

- **NumPy** – Used for calculations.

- **Matplotlib** – Used for plots.

- **Seaborn** – Used for looking graphs.

- **Scikit-learn** – Used for building Machine Learning models (planned).

## Project Structure

```text

fraud-transaction-intelligence/

│

├── data/

│ └── raw/ # Raw dataset stored

│

├── notebooks/

│ └── # Jupyter notebooks for experiments

│

├── src/

│ ├── __init__.py

│ ├── data_processing.py

│ ├── feature_engineering.py

│ ├── model_training.py

│ └── evaluation.py

│

├── README.md

├── requirements.txt

├── LICENSE

└──.gitignore

```

## Current Challenges

- The data is very unbalanced. Models may ignore fraud.

- Need to pick the features without using information that should not be known.

- High-cardinality features like card numbers can cause overfitting.

- Choosing the way to transform data.

- Designing a way to test the model.

## Upcoming Work

- Finish all feature engineering.

- Select the set of features.

- Prepare the data for training (encoding, scaling).

- Split the data into training and test sets.

- Train Machine Learning models.

- Handle the class imbalance properly.

- Evaluate models using precision, recall, F1-score, confusion matrix and PR-AUC.

- Pick the model.

- Build the fraud detection system.

## Evaluation Metrics

Accuracy is not enough. Since fraud is rare, a model that guesses "not fraud" every time will still have accuracy.

The following metrics will be used:

- Precision – How many flagged transactions are actually fraud?

- Recall – How frauds did we catch?

- F1-score – Balance between precision and recall.

- Confusion Matrix – Shows true and false positives/negatives.

- Precision-Recall AUC (PR-AUC) – Good for imbalanced data.

## Project Goal

The aim is to build a fraud detection system. It should catch fraudulent transactions. At the time, it should avoid flagging too many real transactions as fraud. The system must be accurate, stable and effective.
**Project Status:** Feature Investigation and Engineering

*This project is part of my journey to become an AI Engineer.*
