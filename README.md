# Spam Message Detector

A machine learning web app that classifies SMS messages as spam or not spam.

## Tech Stack
- Python, Pandas, scikit-learn
- TF-IDF vectorizer + Multinomial Naive Bayes
- Streamlit (web interface)

## Dataset
SMS Spam Collection Dataset (Kaggle)

## How to run
1. Install libraries: `pip install pandas scikit-learn streamlit`
2. Train the model: `python train.py`
3. Start the app: `python -m streamlit run app.py`

## Result
The model reaches about 97% accuracy on the test set.
