"""
zeroshot.py — labels each email with one of 13 business intents using
Facebook's BART-large-MNLI zero-shot classifier. No training data needed;
the labels themselves become the hypothesis space.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import pipeline

# Predefined labels
labels = [
    "Vendor proposal",
    "Follow up Status",
    "Request Password Reset",
    "Account Login",
    "Attractions Enquiry",
    "Hotel Room Booking Enquiry",
    "Free Complimentary Room",
    "Booking Cancellation",
    "Resort Amenities Enquiry",
    "Event Facilities Inquiry",
    "Membership Related Enquiry",
    "Wayfinding",
    "Unclassified"
]

# Load the CSV file — falls back to the synthetic sample if the real data
# is not present, so the script runs out-of-the-box on a fresh clone.
file_path = "final_cleaned_eclass.csv" if os.path.exists("final_cleaned_eclass.csv") \
            else "sample_data/sample_emails.csv"
df = pd.read_csv(file_path)

# Combine Subject and Body columns
df["combined_text"] = df["Subject"].fillna("") + " " + df["Body"].fillna("")

# Load the zero-shot classification model
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

# Classify each text
def classify_text(text):
    result = classifier(text, labels)
    label = result["labels"][0]  # Get the top label
    return label

# Apply classification to the dataset
df["Recommended_Label"] = df["combined_text"].apply(classify_text)

# Split data into training (90%) and validation (10%)
train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)

# Save the updated dataframe with the new label
output_file_path = "zeroshot.csv"
df.to_csv(output_file_path, index=False)

print(f"Updated file saved as {output_file_path}")
