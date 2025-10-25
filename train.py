# -----------------------------
# 1️⃣ Import Libraries
# -----------------------------
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# -----------------------------
# 2️⃣ Load Data
# -----------------------------
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

fake['label'] = 'FAKE'
true['label'] = 'REAL'

df = pd.concat([fake, true], axis=0)
df = df.sample(frac=1).reset_index(drop=True)  # shuffle data

# -----------------------------
# 3️⃣ Text Cleaning
# -----------------------------
nltk.download('stopwords')
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

df['clean_text'] = df['text'].apply(clean_text)

# -----------------------------
# 4️⃣ TF-IDF Vectorization
# -----------------------------
tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df['clean_text'])
y = df['label']

# -----------------------------
# 5️⃣ Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# 6️⃣ Model Training
# -----------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# -----------------------------
# 7️⃣ Evaluation
# -----------------------------
y_pred = model.predict(X_test)
print("✅ Accuracy:", accuracy_score(y_test, y_pred))

# -----------------------------
# 8️⃣ Save Model & Vectorizer
# -----------------------------
joblib.dump(model, "model.joblib")
joblib.dump(tfidf, "tfidf_vectorizer.joblib")
print("💾 Model and vectorizer saved successfully!")
