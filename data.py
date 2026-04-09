import pandas as pd
import numpy as np
import random
from faker import Faker

fake = Faker()

# -----------------------------
# CONFIG
# -----------------------------
NUM_ROWS = 100000
OUTPUT_FILE = "pakistani_car_dataset.csv"

# -----------------------------
# CAR DATA (Model + Engine + Base Price)
# -----------------------------
cars = {
    "Honda City": {"engine": 1500, "min_price": 1500000, "max_price": 6000000},
    "Honda Civic": {"engine": 1800, "min_price": 2500000, "max_price": 10000000},
    "Toyota Corolla": {"engine": 1800, "min_price": 1800000, "max_price": 8000000},
    "Toyota Prius": {"engine": 1800, "min_price": 3000000, "max_price": 7000000},
    "Toyota Passo": {"engine": 1000, "min_price": 1200000, "max_price": 3000000},
    "Toyota Vitz": {"engine": 1000, "min_price": 1500000, "max_price": 3500000},
    "Toyota Aqua": {"engine": 1500, "min_price": 2500000, "max_price": 6000000},
    "Suzuki Alto": {"engine": 660, "min_price": 800000, "max_price": 3000000},
    "Suzuki Cultus": {"engine": 1000, "min_price": 1200000, "max_price": 3500000},
    "Suzuki Mehran": {"engine": 800, "min_price": 500000, "max_price": 1800000},
    "Kia Sportage": {"engine": 2000, "min_price": 5500000, "max_price": 11000000}
}

# -----------------------------
# OTHER FIELDS
# -----------------------------
colors = ["White", "Black", "Silver", "Gray", "Blue", "Red", "Burgundy"]
transmissions = ["Manual", "Automatic"]
fuel_types = ["Petrol", "Hybrid", "Diesel"]

cities = ["Karachi", "Lahore", "Islamabad", "Rawalpindi", "Faisalabad", "Multan", "Peshawar", "Quetta"]

shapes = {
    "Sedan": ["Honda City", "Honda Civic", "Toyota Corolla", "Toyota Yaris"],
    "Hatchback": ["Suzuki Alto", "Suzuki Cultus", "Suzuki Mehran", "Suzuki Swift", "Daihatsu Mira"],
    "SUV": ["Honda Vezel", "Kia Sportage"],
    "Pickup": ["Toyota Hilux"],
    "Mini Van": ["Suzuki Every", "Suzuki Bolan"]
}

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def get_shape(car):
    for shape, car_list in shapes.items():
        if car in car_list:
            return shape
    return "Sedan"

def generate_price(car, year, mileage):
    car_info = cars[car]

    min_p = car_info["min_price"]
    max_p = car_info["max_price"]

    # Normalize year (newer → closer to max price)
    year_factor = (year - 2005) / (2025 - 2005)

    # Mileage impact (higher mileage → lower price)
    mileage_factor = 1 - (mileage / 250000)

    # Combine both
    base_price = min_p + (max_p - min_p) * (0.7 * year_factor + 0.3 * mileage_factor)

    # Add small realistic noise (±5%)
    noise = random.uniform(0.95, 1.05)

    price = base_price * noise

    return int(max(price, min_p))

# -----------------------------
# DATA GENERATION
# -----------------------------
data = []

car_list = list(cars.keys())

for i in range(NUM_ROWS):
    car = random.choice(car_list)
    car_info = cars[car]

    year = random.randint(2005, 2024)
    mileage = random.randint(5000, 200000)

    registered_city = random.choice(cities)
    location = random.choice(cities)

    transmission = random.choice(transmissions)
    fuel = random.choice(fuel_types)

    # Hybrid constraint
    if car in ["Toyota Prius", "Toyota Aqua", "Honda Vezel"]:
        fuel = "Hybrid"

    price = generate_price(car, year, mileage)

    data.append([
        year,
        mileage,
        random.choice(colors),
        transmission,
        registered_city,
        car_info["engine"],
        fuel,
        location,
        price,
        get_shape(car),
        random.randint(2022, 2025),
        car
    ])

# -----------------------------
# CREATE DATAFRAME
# -----------------------------
columns = [
    "Model Year", "Mileage", "Color", "Transmission",
    "Registered City", "Engine Capacity", "Fuel Type",
    "Location", "Price", "Shape", "Upload Date", "Title"
]

df = pd.DataFrame(data, columns=columns)

# -----------------------------
# CLEANING
# -----------------------------
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

# -----------------------------
# SAVE CSV
# -----------------------------
df.to_csv(OUTPUT_FILE, index=False)

print(f"Dataset generated successfully: {OUTPUT_FILE}")
print(f"Total rows: {len(df)}")

