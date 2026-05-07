import pandas as pd
import nltk

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize

# Download tokenizer
nltk.download('punkt')

# ---------------------------------------------------
# SAMPLE TEXT DATA (CORPUS)
# ---------------------------------------------------

corpus = [
    "The cat sat on the mat",
    "The dog sat on the log",
    "Cats and dogs are great pets",
    "I love my pet dog and cat"
]

# ---------------------------------------------------
# 1. BAG OF WORDS
# ---------------------------------------------------

print("\n--- 1. BAG OF WORDS ---\n")

bow_vectorizer = CountVectorizer()

bow_matrix = bow_vectorizer.fit_transform(corpus)

df_bow = pd.DataFrame(
    bow_matrix.toarray(),
    columns=bow_vectorizer.get_feature_names_out()
)

print(df_bow)

# ---------------------------------------------------
# 2. NORMALIZED COUNT OCCURRENCE
# ---------------------------------------------------

print("\n--- 2. NORMALIZED COUNT OCCURRENCE ---\n")

norm_vectorizer = TfidfVectorizer(
    use_idf=False,
    norm='l2'
)

norm_matrix = norm_vectorizer.fit_transform(corpus)

df_norm = pd.DataFrame(
    norm_matrix.toarray(),
    columns=norm_vectorizer.get_feature_names_out()
)

print(df_norm)

# ---------------------------------------------------
# 3. TF-IDF
# ---------------------------------------------------

print("\n--- 3. TF-IDF ---\n")

tfidf_vectorizer = TfidfVectorizer()

tfidf_matrix = tfidf_vectorizer.fit_transform(corpus)

df_tfidf = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=tfidf_vectorizer.get_feature_names_out()
)

print(df_tfidf)

# ---------------------------------------------------
# 4. WORD2VEC
# ---------------------------------------------------

print("\n--- 4. WORD2VEC EMBEDDINGS ---\n")

# Tokenization
tokenized_data = [
    word_tokenize(sentence.lower())
    for sentence in corpus
]

# Train Word2Vec Model
model = Word2Vec(
    sentences=tokenized_data,
    vector_size=10,
    window=2,
    min_count=1,
    workers=4
)

# Word Vector
word = "dog"

if word in model.wv:
    print(f"Vector for '{word}' :")
    print(model.wv[word][:5])

# Similarity
similarity = model.wv.similarity('dog', 'cat')

print(f"\nSimilarity between 'dog' and 'cat' : {similarity:.4f}")