# GTIP-Estimation-ML
Machine Learning Model for GTIP (Customs Tariff Statistical Position) Code Prediction

## Overview
This project focuses on predicting GTIP codes based on product attributes using machine learning techniques.  
The workflow includes data preprocessing, feature encoding, text embedding with Word2Vec, class balancing with SMOTE, and model training with XGBoost.  

The goal is to develop an efficient model capable of classifying products into correct GTIP codes based on their characteristics such as product name, material type, and fabric composition.

---

## Project Workflow

### 1. Data Loading and Preparation
The dataset is loaded from a JSON file (`data.json`) and transformed into a Pandas DataFrame.  
Only relevant columns are selected:
- ProductName  
- FabricMix  
- MerchGroup  
- MainMaterialType  
- MaterialType  
- Gender  
- CustomsAgeCode  
- GTIP (target variable)

### 2. Feature Engineering and Encoding
Several preprocessing techniques are applied to prepare the dataset for model training:

- **One-Hot Encoding**: Applied to categorical features  
  (`Gender`, `CustomsAgeCode`, `MerchGroup`, `MainMaterialType`)
- **Frequency Encoding**: Used for `MaterialType` and `ProductName`
- **Z-Score Standardization**: Scales numerical features using `StandardScaler`

### 3. Text Preprocessing
The `FabricMix` column contains complex text-based material descriptions.  
The following steps are applied to clean and tokenize the text:
- Lowercasing and regex-based cleaning  
- Stopword removal (Turkish stopwords)  
- Lemmatization  
- Tokenization using NLTK  

### 4. Word Embedding (Word2Vec)
Each cleaned fabric description is converted into a numerical vector representation using **Word2Vec**.  
- `vector_size = 100`  
- Mean vector values are used to represent each text sample.  
The resulting embeddings are normalized (L2 norm) before model training.

### 5. Handling Imbalanced Data (SMOTE)
To address the class imbalance problem in GTIP labels, the **SMOTE (Synthetic Minority Over-sampling Technique)** algorithm is used.  
This creates synthetic examples for minority classes to ensure balanced training.

### 6. Model Training (XGBoost)
An **XGBoost Classifier** is trained on the processed data:
```python
xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
