"""
Duplicate Listing Finder - beginner-friendly baseline
Dataset: listings.csv

Install:
    pip install pandas numpy scikit-learn

Run:
    python duplicate_listing_finder.py

Keep listings.csv in the same folder as this script.
"""

import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------
# 1. LOAD THE DATA
# ---------------------------------------------------------
df = pd.read_csv("listings.csv")

print("Dataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst five rows:")
print(df.head())


# ---------------------------------------------------------
# 2. BASIC DATA CLEANING
# ---------------------------------------------------------
# Fill missing optional details with empty text.
df["details"] = df["details"].fillna("")

# Keep the original columns. Create cleaned text in new columns.
def clean_text(value):
    """Lowercase text and remove punctuation/extra spaces."""
    value = str(value).lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


df["clean_title"] = df["title"].apply(clean_text)
df["clean_details"] = df["details"].apply(clean_text)
df["clean_brand"] = df["brand"].apply(clean_text)
df["clean_category"] = df["category"].apply(clean_text)

# Combine useful identifying information.
# Seller and price are NOT included: different sellers can set different prices.
df["combined_text"] = (
    df["clean_brand"] + " " +
    df["clean_category"] + " " +
    df["clean_title"] + " " +
    df["clean_details"]
)


# ---------------------------------------------------------
# 3. CONVERT TEXT INTO NUMBERS USING TF-IDF
# ---------------------------------------------------------
# Character n-grams help with small spelling differences,
# for example "smartphone" and "smartphoen".
vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
tfidf_matrix = vectorizer.fit_transform(df["combined_text"])

# Cosine similarity gives a score from 0 to 1.
similarity_matrix = cosine_similarity(tfidf_matrix)


# ---------------------------------------------------------
# 4. COMPARE LISTINGS AND FIND MATCHES
# ---------------------------------------------------------
# This is a starting threshold, not a perfect universal value.
# Increase it to be stricter; decrease it to find more possible matches.
THRESHOLD = 0.62

number_of_rows = len(df)
parent = list(range(number_of_rows))


def find_root(item):
    """Find the main representative of a group."""
    while parent[item] != item:
        parent[item] = parent[parent[item]]
        item = parent[item]
    return item


def join_groups(first, second):
    """Join two listings into the same group."""
    root1 = find_root(first)
    root2 = find_root(second)
    if root1 != root2:
        parent[root2] = root1


# Compare pairs. Brand and category must match before title similarity
# is considered. This reduces incorrect comparisons across products.
matched_pairs = []

for i in range(number_of_rows):
    for j in range(i + 1, number_of_rows):

        same_brand = df.loc[i, "clean_brand"] == df.loc[j, "clean_brand"]
        same_category = df.loc[i, "clean_category"] == df.loc[j, "clean_category"]

        if same_brand and same_category:
            score = similarity_matrix[i, j]

            if score >= THRESHOLD:
                join_groups(i, j)
                matched_pairs.append({
                    "listing_1": df.loc[i, "id"],
                    "title_1": df.loc[i, "title"],
                    "listing_2": df.loc[j, "id"],
                    "title_2": df.loc[j, "title"],
                    "similarity": round(float(score), 3)
                })


# ---------------------------------------------------------
# 5. CREATE GROUP IDs
# ---------------------------------------------------------
roots = [find_root(i) for i in range(number_of_rows)]

# Convert internal group roots into readable IDs: G001, G002, ...
root_to_group = {}
next_group_number = 1
group_ids = []

for root in roots:
    if root not in root_to_group:
        root_to_group[root] = f"G{next_group_number:03d}"
        next_group_number += 1
    group_ids.append(root_to_group[root])

df["group_id"] = group_ids


# ---------------------------------------------------------
# 6. CALCULATE A SIMPLE GROUP CONFIDENCE
# ---------------------------------------------------------
# For each group, use the average similarity of accepted pairs.
# A group with no accepted pair has no duplicate confidence.
pair_df = pd.DataFrame(matched_pairs)

group_confidence = {}

if not pair_df.empty:
    # Map listing IDs to group IDs.
    id_to_group = dict(zip(df["id"], df["group_id"]))
    pair_df["group_id"] = pair_df["listing_1"].map(id_to_group)

    group_confidence = (
        pair_df.groupby("group_id")["similarity"]
        .mean()
        .to_dict()
    )

df["group_confidence"] = df["group_id"].map(group_confidence)
df["group_confidence"] = df["group_confidence"].fillna(0).round(3)


# ---------------------------------------------------------
# 7. CREATE THE FINAL REPORT
# ---------------------------------------------------------
group_sizes = df.groupby("group_id").size()
duplicate_group_ids = group_sizes[group_sizes > 1].index

distinct_products_found = df["group_id"].nunique()
groups_with_multiple_listings = len(duplicate_group_ids)

print("\n========== FINAL REPORT ==========")
print("Total listings:", len(df))
print("Distinct product groups found:", distinct_products_found)
print("Groups with more than one listing:", groups_with_multiple_listings)
print("Potential duplicate pairs:", len(matched_pairs))


# ---------------------------------------------------------
# 8. SAVE RESULTS
# ---------------------------------------------------------
# File 1: every listing with its assigned group.
df.to_csv("listings_with_groups.csv", index=False)

# File 2: only groups containing more than one listing.
duplicates = df[df["group_id"].isin(duplicate_group_ids)].copy()
duplicates = duplicates.sort_values(["group_id", "id"])
duplicates.to_csv("duplicate_groups.csv", index=False)

# File 3: pair-by-pair evidence and similarity scores.
pd.DataFrame(matched_pairs).to_csv("matched_pairs.csv", index=False)

print("\nFiles created:")
print("1. listings_with_groups.csv")
print("2. duplicate_groups.csv")
print("3. matched_pairs.csv")

print("\nSample duplicate groups:")
if duplicates.empty:
    print("No duplicate groups found at this threshold.")
else:
    print(duplicates[["group_id", "id", "brand", "title",
                      "details", "price", "group_confidence"]].head(20).to_string(index=False))

print("\nIMPORTANT:")
print("This is a baseline similarity-based system, not a trained ML classifier.")
print("Review the groups manually and adjust THRESHOLD before relying on results.")
