
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducible fictional data
rng = np.random.default_rng(42)

n = 90

dates = pd.date_range(
    start="2025-01-01",
    periods=n,
    freq="D"
)

exercise_yn = rng.choice(
    [0, 1],
    size=n,
    p=[0.55, 0.45]
)

stress = rng.integers(0, 6, size=n)
mood = rng.integers(1, 6, size=n)
energy = rng.integers(1, 6, size=n)

sleep = np.round(
    np.clip(rng.normal(7, 1.2, n), 4, 10),
    1
)

social = rng.integers(0, 4, size=n)
meals = rng.integers(1, 4, size=n)

# Fictional scores, not estimates from the real dataset
productivity = np.clip(
    rng.normal(2.5, 1.0, n),
    0,
    5
).round(1)

deep_work = np.clip(
    rng.normal(2.4, 1.1, n),
    0,
    5
).round(1)

overall_rating = np.clip(
    rng.normal(2.8, 0.9, n),
    0,
    5
).round(1)

exercise = np.where(exercise_yn == 1, "Yes", "No")

social_labels = {
    0: "None",
    1: "Low",
    2: "Moderate",
    3: "High"
}

meal_labels = {
    1: "Poor",
    2: "Average",
    3: "Good"
}

df = pd.DataFrame({
    "date": dates,
    "day_of_week": dates.day_name(),
    "mood": mood,
    "energy": energy,
    "sleep_hours": sleep,
    "exercise": exercise,
    "stress_level": stress,
    "social_contact": [
        social_labels[x] for x in social
    ],
    "meals_quality": [
        meal_labels[x] for x in meals
    ],
    "health_issues": rng.choice(
        ["Yes", "No"],
        size=n,
        p=[0.15, 0.85]
    ),
    "productivity": productivity,
    "deep_work": deep_work,
    "overall_rating": overall_rating,
    "meals_quality_num": meals,
    "social_contact_num": social,
    "exercise_yn": exercise_yn,
    "exercise_type": np.where(
        exercise_yn == 1,
        rng.choice(
            ["Walking", "Gym", "Running"],
            size=n
        ),
        "None"
    )
})

output_path = Path(__file__).parent / "humanos_demo.csv"

df.to_csv(output_path, index=False)

print(f"Created: {output_path}")
print(f"Observations: {len(df)}")
print(f"Columns: {len(df.columns)}")
print("This dataset contains fictional synthetic observations.")
