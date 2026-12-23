DUPLICATE LISTING FINDER
=======================

1. PROJECT OVERVIEW
-------------------
Duplicate Listing Finder identifies product listings that refer to the same
physical product, even when different sellers use slightly different titles.

For example:
- "Nexa P8 5G Smartphone"
- "Nexa P8 Smartphone 5G"

These may refer to the same product and should receive the same group_id.

The goal is to group duplicate listings while avoiding incorrect matches between
different products or variants.

2. DATASET
----------
Input file: listings.csv

The dataset contains 500 product listings from different sellers on an online
marketplace. Each row represents one listing.

Columns:
- id       : Unique listing ID, for example L-001
- seller   : Seller name
- brand    : Brand entered by the seller
- category : Product category entered by the seller
- title    : Product title entered by the seller
- details  : Additional product information; may be empty
- price    : Product price in rupees

The CSV file should be UTF-8 encoded and placed in the same folder as the
Python script.

3. TECHNOLOGIES USED
--------------------
- Python       : Main programming language
- Pandas       : Loading and processing the CSV dataset
- NumPy        : Numerical operations
- Scikit-learn : TF-IDF vectorization and cosine similarity
- Regular expressions (re) : Text cleaning

Matplotlib and Seaborn can be used for optional exploratory data analysis and
visualizations.

4. HOW THE BASELINE MATCHING SYSTEM WORKS
-----------------------------------------
Step 1: Load the listings.csv file using Pandas.

Step 2: Handle missing details by replacing empty values with an empty string.

Step 3: Clean product text:
        - Convert text to lowercase.
        - Remove punctuation and unnecessary symbols.
        - Normalize repeated spaces.

Step 4: Combine useful product information such as brand, category, title,
        and details. Seller name and price are not used as product identity
        fields because different sellers may offer the same product at
        different prices.

Step 5: Convert text into numerical features using TF-IDF with character
        n-grams. Character n-grams can help identify small text and spelling
        variations.

Step 6: Calculate pairwise cosine similarity between listings.

Step 7: Compare listings that have matching brand and category values.
        If their similarity is at or above the configured threshold, treat
        the pair as a potential duplicate.

Step 8: Use connected-component style grouping (Union-Find) so listings
        connected by accepted matches receive the same group_id.

IMPORTANT: This is a baseline similarity-based approach. It is not a trained
supervised machine-learning classifier. Similarity is not proof that two
listings are the same product. Thresholds and grouping results must be
validated, especially for model numbers, storage, RAM, colour, size, and
product variants.

5. SETUP
--------
Install Python 3 and the required libraries.

Open PowerShell or Command Prompt in the project folder and run:

    pip install pandas numpy scikit-learn

If you also plan to create EDA charts, install:

    pip install matplotlib seaborn

6. PROJECT FOLDER STRUCTURE
---------------------------
Keep the files arranged like this:

    Duplicate Listing Finder/
        listings.csv
        duplicate_listing_finder.py
        README.txt

7. HOW TO RUN
-------------
Open a terminal in the project folder and run:

    python duplicate_listing_finder.py

If the script is inside a nested folder, first move into that folder. For
example:

    cd ml2-duplicate-listing-finder
    dir
    python duplicate_listing_finder.py

Make sure that listings.csv is in the same folder as the Python script.

8. REQUIRED OUTPUT
------------------
The dataset instructions require a file named groups.csv with exactly one
row per input listing and these two columns:

    id,group_id

Example:

    id,group_id
    L-001,G001
    L-002,G002
    L-003,G003

Listings that represent the same product must share a group_id. A listing
without a duplicate must still receive its own unique group_id.

To create this required file from the final DataFrame named df, add this
statement after group_id has been assigned:

    df[["id", "group_id"]].to_csv("groups.csv", index=False)

The file will be saved in the current project folder.

The baseline script may also save additional diagnostic files such as:
- listings_with_groups.csv : All original listing columns plus group_id
- duplicate_groups.csv      : Listings in groups containing multiple records
- matched_pairs.csv         : Candidate matching pairs and similarity scores

These additional files do not replace the required groups.csv file.

9. HOW TO READ THE RESULTS
--------------------------
- Each group_id represents one predicted product group.
- If multiple rows have the same group_id, the system predicts that they
  belong to the same product.
- A group containing only one listing is a product with no detected duplicate.
- Similarity scores are matching signals, not guaranteed probabilities.

10. LIMITATIONS AND FUTURE IMPROVEMENTS
---------------------------------------
The baseline system has limitations:
- A single similarity threshold may not work equally well for every category.
- Brand and category text must be consistent for the current matching rule.
- Similar product names can refer to different models or variants.
- Connected grouping can combine records through an incorrect intermediate
  match.
- The confidence score based on similarity should not be interpreted as a
  calibrated probability.

Possible improvements:
- Normalize and compare model numbers, RAM, storage, colour, size, and other
  product attributes separately.
- Use fuzzy string matching and domain-specific text normalization.
- Create a manually labelled set of duplicate and non-duplicate pairs.
- Evaluate precision, recall, and F1-score.
- Tune thresholds by product category and review uncertain matches.
- Use candidate blocking/indexing instead of comparing every pair when
  scaling to millions of listings.
- Process new listings incrementally and monitor matching quality.

11. SCALING DESIGN NOTE
-----------------------
For a marketplace with 20 million existing listings and 100,000 new listings
per day:

1. Store listings and product groups in a scalable database with indexes on
   brand, category, and normalized model attributes.
2. Use blocking/candidate generation to compare each new listing only with
   likely candidates, rather than comparing it with all 20 million listings.
3. Build searchable text or vector indexes to retrieve similar candidates
   efficiently.
4. Process incoming listings in batches or through a queue, and update only
   affected product groups.
5. Use stricter matching checks for important attributes such as model number,
   storage, RAM, colour, and size to reduce false matches.
6. Monitor precision and recall using reviewed examples, log uncertain matches,
   and periodically tune the matching rules or model.

12. FINAL DELIVERABLES
----------------------
- Python source code
- Required groups.csv output
- This README file, including the design note

Build and validate the working core first. Review duplicate groups manually
before using the results in a live marketplace.
