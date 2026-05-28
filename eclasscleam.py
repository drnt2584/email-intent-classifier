"""
eclasscleam.py — strips phishing-warning boilerplate that the corporate
mail gateway prepends to inbound emails, then runs TF-IDF + KMeans
clustering (k=10) to produce a first-pass label.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
import re

# Function to clean unwanted warning messages from the Body text
def clean_text(text):
    if pd.isnull(text):
        return ""
    # Define unwanted text patterns added by the corporate mail gateway
    unwanted_patterns = [
        r":BEWARE:.*?as an attachment\.",
        r"This email originated outside of our organisation.*?as an attachment\.",
        r"=*=*=*=*=*=*=*=*=*=*=*=*=*=*="
    ]
    # Remove unwanted patterns
    for pattern in unwanted_patterns:
        text = re.sub(pattern, "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()

# Load the CSV file — falls back to the synthetic sample if the real data
# is not present.
file_path = "eclass.csv" if os.path.exists("eclass.csv") \
            else "sample_data/sample_emails_raw.csv"
df = pd.read_csv(file_path)

# Clean the Body text
df["Body"] = df["Body"].apply(clean_text)

# Combine Subject and cleaned Body columns
df["combined_text"] = df["Subject"].fillna("") + " " + df["Body"].fillna("")

# Use TF-IDF to convert text to numerical features
vectorizer = TfidfVectorizer(max_features=5000)
embeddings = vectorizer.fit_transform(df["combined_text"]).toarray()

# Split data into training (90%) and validation (10%)
train_embeddings, val_embeddings, train_df, val_df = train_test_split(embeddings, df, test_size=0.1, random_state=42)

# Set number of clusters (k) to 5 for simplicity
k = 10
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(train_embeddings)

# Predict clusters for the entire dataset
df["Recommended_Label"] = kmeans.predict(embeddings)

# Save the updated dataframe with the new label
output_file_path = "textdata.csv"
df.to_csv(output_file_path, index=False)

print(f"Updated file saved as {output_file_path}")
