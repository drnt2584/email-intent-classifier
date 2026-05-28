"""
emailclass.py — unsupervised clustering of inbound emails with TF-IDF +
KMeans (k=15). Useful as a baseline before labelling for supervised models.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

# Load the CSV file — falls back to the synthetic sample if the real data
# is not present.
file_path = "final_cleaned_eclass.csv" if os.path.exists("final_cleaned_eclass.csv") \
            else "sample_data/sample_emails.csv"
df = pd.read_csv(file_path)

# Combine Subject and Body columns
df["combined_text"] = df["Subject"].fillna("") + " " + df["Body"].fillna("")

# Use TF-IDF to convert text to numerical features
vectorizer = TfidfVectorizer(max_features=5000)
embeddings = vectorizer.fit_transform(df["combined_text"]).toarray()

# Split data into training (90%) and validation (10%)
train_embeddings, val_embeddings, train_df, val_df = train_test_split(embeddings, df, test_size=0.1, random_state=42)

# Set number of clusters (k) to 5 for simplicity
k = 15
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(train_embeddings)

# Predict clusters for the entire dataset
df["Recommended_Label"] = kmeans.predict(embeddings)

# Save the updated dataframe with the new label
output_file_path = "text_data_with_labels.csv"
df.to_csv(output_file_path, index=False)

print(f"Updated file saved as {output_file_path}")
