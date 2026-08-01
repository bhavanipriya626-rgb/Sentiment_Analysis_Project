# ==============================
# SENTIMENT ANALYSIS PROJECT
# ==============================

# Import Libraries
import pandas as pd
import re
import nltk
import pickle

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download stopwords (Only first time)
nltk.download('stopwords')

# ==============================
# STEP 1: LOAD DATASET
# ==============================

data = pd.read_csv("dataset/reviews.csv")

print("\n========== FIRST 5 ROWS ==========")
print(data.head())

print("\n========== DATASET INFO ==========")
print(data.info())

print("\n========== DATASET SHAPE ==========")
print(data.shape)

print("\n========== COLUMN NAMES ==========")
print(data.columns)

print("\n========== MISSING VALUES ==========")
print(data.isnull().sum())

# ==============================
# STEP 2: TEXT PREPROCESSING
# ==============================

ps = PorterStemmer()

stop_words = set(stopwords.words('english'))

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()

    words = [ps.stem(word) for word in words if word not in stop_words]

    return " ".join(words)

data["clean_review"] = data["review"].apply(clean_text)

print("\n========== CLEANED REVIEWS ==========")
print(data[["review","clean_review"]].head())

# ==============================
# STEP 3: TF-IDF
# ==============================

tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(data["clean_review"]).toarray()

y = data["sentiment"]

print("\nFeature Matrix Shape :", X.shape)

print("Target Shape :", y.shape)

# ==============================
# STEP 4: TRAIN TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data :", X_train.shape)

print("Testing Data :", X_test.shape)

# ==============================
# STEP 5: TRAIN MODEL
# ==============================

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# ==============================
# STEP 6: PREDICTION
# ==============================

y_pred = model.predict(X_test)

# ==============================
# STEP 7: EVALUATION
# ==============================

accuracy = accuracy_score(y_test, y_pred)

print("\n========== RESULTS ==========")

print("Accuracy :", accuracy)

print("\nClassification Report\n")

print(classification_report(y_test, y_pred))

print("\nConfusion Matrix\n")

print(confusion_matrix(y_test, y_pred))

# ==============================
# STEP 8: SAVE MODEL
# ==============================

with open("model/sentiment_model.pkl","wb") as file:
    pickle.dump(model,file)

print("\nModel Saved Successfully!")

# ==============================
# STEP 9: USER INPUT
# ==============================

print("\n==============================")
print(" SENTIMENT ANALYSIS ")
print("==============================")

review = input("\nEnter Review : ")

clean_review = clean_text(review)

review_vector = tfidf.transform([clean_review]).toarray()

prediction = model.predict(review_vector)

print("\nPredicted Sentiment :", prediction[0])