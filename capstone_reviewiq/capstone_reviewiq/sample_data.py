import random
import datetime as dt
import pandas as pd

random.seed(42)

PRODUCTS = [
    ("P001", "AuraSound Wireless Earbuds"),
    ("P002", "NimbusCam 4K Action Camera"),
    ("P003", "VoltEdge Power Bank 20000mAh"),
    ("P004", "PulseFit Smart Watch"),
    ("P005", "GlowHome LED Desk Lamp"),
]

TEMPLATES = [
    ("The camera is amazing but the battery life is terrible.", 3),
    ("Great sound quality and the price was very affordable.", 5),
    ("Delivery was super late and the package arrived damaged.", 2),
    ("Customer service was rude and never resolved my refund.", 1),
    ("Build quality feels premium, very sturdy and well made.", 5),
    ("The charger stopped working after two days, completely defective.", 1),
    ("I got a mild electric shock while charging, this is a serious safety hazard!", 1),
    ("Screen resolution is stunning but it lags during video playback.", 3),
    ("Excellent value for money, exceeded my expectations.", 5),
    ("The box was crushed on arrival but the product itself was fine.", 3),
    ("Battery drains within 3 hours, very disappointing performance.", 2),
    ("Support agent responded within minutes and solved my issue quickly.", 5),
    ("It exploded near the charging port, please investigate urgently.", 1),
    ("Packaging was eco-friendly and neat, loved the unboxing experience.", 4),
    ("Shipping tracking was accurate and it arrived a day early.", 5),
    ("The material feels cheap and flimsy, not worth the price at all.", 2),
    ("Camera photos are crisp in daylight but grainy at night.", 3),
    ("Speaker volume is too low even at max settings.", 2),
    ("This product is a scam do not buy, waste of money.", 1),
    ("Absolutely love it, best purchase this year, highly recommend!", 5),
    ("Refund process took over a month, extremely poor customer support.", 1),
    ("Fast charging works as advertised, very happy with the performance.", 5),
    ("Product stopped working after a week, seems defective from the box.", 1),
    ("Good quality but overpriced compared to competitors.", 3),
    ("Smells like burning plastic when used for long, feels unsafe.", 1),
]

SPAM_TEMPLATES = [
    "Best product ever!!! Buy now!!! Amazing!!!",
    "Good good good good good product good",
    "Nice",
    "Excellent!!!",
]

FIRST_NAMES = ["aditi", "rahul", "meera", "sanjay", "priya", "arjun", "neha", "vikram",
               "kavya", "rohit", "isha", "karan", "tanya", "manish", "pooja"]


def _rand_date(days_back=60):
    base = dt.datetime.now() - dt.timedelta(days=random.randint(0, days_back),
                                             hours=random.randint(0, 23),
                                             minutes=random.randint(0, 59))
    return base


def generate_reviews(n=220):
    rows = []
    user_pool = [f"{name}{random.randint(1,999)}" for name in FIRST_NAMES for _ in range(3)]

    for i in range(n):
        product_id, product_name = random.choice(PRODUCTS)
        text, rating = random.choice(TEMPLATES)
        # occasionally inject spammy near-duplicate content
        is_spam_injection = random.random() < 0.08
        if is_spam_injection:
            text = random.choice(SPAM_TEMPLATES)
            rating = random.choice([1, 5])

        user_id = random.choice(user_pool)
        verified = random.random() < 0.75
        review_date = _rand_date()

        rows.append({
            "review_id": f"R{i+1:04d}",
            "user_id": user_id,
            "product_id": product_id,
            "product_name": product_name,
            "rating": rating,
            "review_text": text,
            "verified_purchase": verified,
            "review_date": review_date,
        })

    # Inject a coordinated review-bombing burst for demo purposes
    burst_user = "bot_user_007"
    burst_time = dt.datetime.now() - dt.timedelta(hours=2)
    for j in range(6):
        rows.append({
            "review_id": f"RBURST{j+1:03d}",
            "user_id": burst_user,
            "product_id": "P002",
            "product_name": "NimbusCam 4K Action Camera",
            "rating": 1,
            "review_text": "Terrible product terrible product do not buy terrible!!!",
            "verified_purchase": False,
            "review_date": burst_time + dt.timedelta(minutes=j * 5),
        })

    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=1).reset_index(drop=True)
