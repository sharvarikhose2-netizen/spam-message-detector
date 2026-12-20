import pandas as pd, pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "text"]
df["label"] = df["label"].map({"ham": 0, "spam": 1})

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42)

vec = TfidfVectorizer(stop_words="english")
model = MultinomialNB()
model.fit(vec.fit_transform(X_train), y_train)

pred = model.predict(vec.transform(X_test))
print("Accuracy:", accuracy_score(y_test, pred))

pickle.dump((vec, model), open("model.pkl", "wb"))