"""
generate_sample_data.py
-----------------------
Generates a small synthetic email dataset that matches the schema of the
real production data, so the public repo can demonstrate the classifier
end-to-end without exposing any real customer email, name, or account.

Run once after cloning:
    python generate_sample_data.py
"""

import os
import random
import pandas as pd

random.seed(42)
SAMPLE_DIR = "sample_data"
os.makedirs(SAMPLE_DIR, exist_ok=True)

# The 13 intent labels the zero-shot pipeline targets
LABELS = [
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
    "Unclassified",
]

# A few short templates per intent — generic, no real PII
TEMPLATES = {
    "Vendor proposal": [
        ("Proposal for AV equipment supply",
         "Dear Procurement team, please find attached our proposal for "
         "audio-visual equipment supply. Pricing is valid for 30 days."),
        ("Catering services proposal — Q3",
         "We would like to submit our quarterly catering proposal for "
         "your consideration. Looking forward to your feedback."),
    ],
    "Follow up Status": [
        ("Following up on my earlier enquiry",
         "Hi, I sent an enquiry last week and have not received a reply. "
         "Could you please update me on the status?"),
        ("Status update needed — booking reference",
         "Could someone please update me on the booking I made? I have "
         "not heard back since I submitted my request."),
    ],
    "Request Password Reset": [
        ("Password reset request",
         "Hi, I am unable to reset my password through the website. "
         "Could you please help me reset it manually?"),
        ("Forgot my account password",
         "Hello, I have forgotten my password and the reset link is not "
         "arriving in my inbox. Please assist."),
    ],
    "Account Login": [
        ("Cannot log in to my account",
         "I am unable to log in to my member account. It says my "
         "credentials are incorrect even though they are right."),
        ("Account locked after multiple attempts",
         "My account appears to be locked. Could you help unlock it?"),
    ],
    "Attractions Enquiry": [
        ("Enquiry about theme park attractions",
         "Hi, I would like to know the operating hours and ticket "
         "prices for the theme park rides this weekend."),
        ("Are the indoor attractions open during weekdays?",
         "Could you confirm whether the indoor attractions are open "
         "during weekdays and what the entry fee is?"),
    ],
    "Hotel Room Booking Enquiry": [
        ("Room availability for next month",
         "Hi, I would like to enquire about deluxe room availability "
         "for the first weekend of next month, two adults."),
        ("Booking enquiry for a family of four",
         "Could you please advise availability and pricing for a "
         "family suite for three nights?"),
    ],
    "Free Complimentary Room": [
        ("Complimentary stay request — member",
         "As a long-time member I would like to enquire about my "
         "complimentary night entitlement for this quarter."),
        ("Comp room request for upcoming visit",
         "I would like to redeem my complimentary room offer for a "
         "stay in the coming weeks."),
    ],
    "Booking Cancellation": [
        ("Cancellation request for upcoming reservation",
         "I would like to cancel my reservation. Please confirm the "
         "cancellation and any applicable refund."),
        ("Need to cancel my booking",
         "Due to a change of plans I need to cancel my booking. "
         "Kindly process the cancellation."),
    ],
    "Resort Amenities Enquiry": [
        ("Spa and gym facilities enquiry",
         "Could you share the operating hours of the spa, gym, and "
         "swimming pool? Are they free for hotel guests?"),
        ("In-room amenities question",
         "What amenities are included in the deluxe room? Is breakfast "
         "complimentary?"),
    ],
    "Event Facilities Inquiry": [
        ("Conference room hire for a corporate event",
         "We are planning a corporate event for around 50 attendees "
         "and would like to enquire about conference room hire."),
        ("Wedding venue enquiry",
         "I would like to enquire about the ballroom and wedding "
         "packages for a 200 person event."),
    ],
    "Membership Related Enquiry": [
        ("Membership tier upgrade enquiry",
         "I would like to understand the requirements for upgrading "
         "to the next membership tier."),
        ("Membership renewal question",
         "When is my current membership due for renewal and what is "
         "the renewal fee?"),
    ],
    "Wayfinding": [
        ("Directions to the resort from the airport",
         "What is the easiest way to get to the resort from the "
         "international airport?"),
        ("Where is the main lobby entrance?",
         "I am arriving by car — could you tell me where the main "
         "lobby entrance is located?"),
    ],
    "Unclassified": [
        ("Random feedback",
         "Just wanted to say I had a nice time during my visit. "
         "Keep up the good work."),
        ("Misc question",
         "Hi, I have a question that does not seem to fit any "
         "standard category. Could someone get back to me?"),
    ],
}

DOMAINS = ["example.com", "mail.test", "demo.local", "sample.net", "fake.org"]
FIRST   = ["alex", "jordan", "sam", "taylor", "morgan", "casey", "robin",
           "drew", "jamie", "kim", "lee", "pat", "river", "sky", "quinn"]


def fake_email() -> str:
    return f"{random.choice(FIRST)}{random.randint(1, 999)}@{random.choice(DOMAINS)}"


def fake_date() -> str:
    return f"{random.randint(1, 12)}/{random.randint(1, 28)}/{random.randint(2022, 2024)}"


rows = []
for label, templates in TEMPLATES.items():
    # ~6 messages per label → ~78 rows total
    for _ in range(6):
        subj, body = random.choice(templates)
        rows.append({
            "Date":               fake_date(),
            "Subject":            subj,
            "Email":              fake_email(),
            "Body":               body,
            "Recommended_Label":  label,
        })

random.shuffle(rows)
df = pd.DataFrame(rows)
df.to_csv(f"{SAMPLE_DIR}/sample_emails.csv", index=False)

# Cleaned version (same shape) for the cleaning + KMeans demo
df[["Date", "Subject", "Email", "Body"]].to_csv(
    f"{SAMPLE_DIR}/sample_emails_raw.csv", index=False
)

print(f"✅ Generated 2 sample CSVs in ./{SAMPLE_DIR}/")
for f in sorted(os.listdir(SAMPLE_DIR)):
    size = os.path.getsize(f"{SAMPLE_DIR}/{f}") / 1024
    print(f"   {f:30s}  {size:6.1f} KB  ({len(df)} rows)")
