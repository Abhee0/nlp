import nltk

from nltk.tokenize import (
    WhitespaceTokenizer,
    WordPunctTokenizer,
    TreebankWordTokenizer,
    TweetTokenizer,
    MWETokenizer
)

from nltk.stem import (
    PorterStemmer,
    SnowballStemmer,
    WordNetLemmatizer
)

# Download required datasets
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')

# Input text
text = "The programmers are coding @AI_Lab! They're looking forward to the 2026 era. #Python"

words_to_stem = [
    "program",
    "programs",
    "programmer",
    "programming",
    "programmed",
    "feet",
    "was"
]

# ---------------------------------------------------
# TOKENIZATION
# ---------------------------------------------------

print("\n--- TOKENIZATION ---\n")

print("Original Text:")
print(text)

# 1. Whitespace Tokenizer
print("\nWhitespace Tokenizer:")
print(WhitespaceTokenizer().tokenize(text))

# 2. WordPunct Tokenizer
print("\nWordPunct Tokenizer:")
print(WordPunctTokenizer().tokenize(text))

# 3. Treebank Tokenizer
print("\nTreebank Tokenizer:")
print(TreebankWordTokenizer().tokenize(text))

# 4. Tweet Tokenizer
print("\nTweet Tokenizer:")
print(TweetTokenizer().tokenize(text))

# 5. Multi Word Expression Tokenizer
mwe = MWETokenizer([('looking', 'forward')])

base_tokens = TreebankWordTokenizer().tokenize(text)

print("\nMWE Tokenizer:")
print(mwe.tokenize(base_tokens))

# ---------------------------------------------------
# STEMMING & LEMMATIZATION
# ---------------------------------------------------

print("\n--- STEMMING & LEMMATIZATION ---\n")

ps = PorterStemmer()
ss = SnowballStemmer("english")
wnl = WordNetLemmatizer()

for word in words_to_stem:

    porter = ps.stem(word)
    snowball = ss.stem(word)

    # For converting "was" → "be"
    if word == "was":
        lemma = wnl.lemmatize(word, pos='v')
    else:
        lemma = wnl.lemmatize(word)

    print(f"""
Word        : {word}
Porter Stem : {porter}
Snowball    : {snowball}
Lemma       : {lemma}
""")