# 📊 Segmentify

**Customer Segmentation & Spam Classification Suite**

An interactive machine learning suite combining unsupervised and supervised learning — built with Python, Scikit-learn, and Streamlit.

## What it does

**1. Customer Segmentation (Unsupervised Learning)**
Groups customers into distinct segments based on annual income and spending score using K-Means clustering, helping businesses identify high-value customer groups for targeted marketing.

**2. Spam Message Detector (Supervised Learning)**
Classifies SMS messages as spam or not-spam using TF-IDF vectorization and Logistic Regression, trained on the SMS Spam Collection dataset.

## Tech Stack
- **Language:** Python
- **ML:** Scikit-learn (KMeans, Logistic Regression, TF-IDF)
- **Data Processing:** Pandas, NumPy
- **App/UI:** Streamlit
- **Model Persistence:** Joblib

## Results

| Model | Metric | Score |
|-------|--------|-------|
| Spam Classifier | Accuracy | 97.2% |
| Spam Classifier | Precision | 100% |
| Spam Classifier | Recall | 79.2% |
| Customer Segmentation | Clusters | 5 (via Elbow Method) |

## Project Structure
```
segmentify/
├── data/                       # Datasets (Mall Customers, SMS Spam)
├── models/                     # Saved trained models (.pkl)
├── train_segmentation.py       # K-Means training script
├── train_spam.py                # Spam classifier training script
├── app.py                      # Streamlit web app
└── README.md
```

## Setup & Run

```bash
# Clone the repo
git clone https://github.com/Sanket-Hatti/segmentify.git
cd segmentify

# Create virtual environment
python -m venv venv
venv\Scripts\activate   # Windows

# Install dependencies
pip install pandas numpy scikit-learn streamlit matplotlib seaborn joblib

# Train models (optional — pre-trained models included)
python train_segmentation.py
python train_spam.py

# Run the app
streamlit run app.py
```

## Datasets
- [Mall Customer Segmentation Dataset](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
- [SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

---
Built by [Sanket Hatti](https://github.com/Sanket-Hatti)