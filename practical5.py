import pandas as pd

# ---------------------------------------------------
# 1. RULES (Suffix → Delete + Add)
# ---------------------------------------------------

rules = {
    'ies': (3, 'y'),     # Cities → City
    'ing': (3, ''),      # Playing → Play
    'ning': (4, 'n'),    # Running → Run
    'ed': (2, ''),       # Played → Play
    'iness': (5, 'y')    # Happiness → Happy
}

# ---------------------------------------------------
# 2. STEMMER FUNCTION
# ---------------------------------------------------

def manual_stemmer(word):
    word = word.lower()

    for suffix, (delete_len, add_str) in rules.items():

        if word.endswith(suffix):

            # Remove suffix
            root = word[:-delete_len]

            # Add replacement
            stem = root + add_str

            return stem, suffix, f"-{suffix}", f"+{add_str}"

    return word, "None", "0", "0"

# ---------------------------------------------------
# 3. TEST WORDS
# ---------------------------------------------------

test_words = ["Cities", "Running", "Happiness", "Played", "Walking"]

results = []

for w in test_words:
    stem, rule_name, deleted, added = manual_stemmer(w)
    results.append([w, rule_name, deleted, added, stem])

# ---------------------------------------------------
# 4. DISPLAY RESULT
# ---------------------------------------------------

df = pd.DataFrame(
    results,
    columns=["Original Word", "Suffix Rule", "Delete", "Add", "Resulting Stem"]
)

print("\n--- Morphological Add-Delete Practical ---\n")
print(df.to_string(index=False))