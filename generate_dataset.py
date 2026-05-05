import pandas as pd
import numpy as np

np.random.seed(42)
n = 5000

# ─── Master food database ───────────────────────────────────────────
FOODS = {
    # RAW VEGETABLES
    'tomato':         {'base_days':7,  'category':'vegetable', 'cuisine':'universal', 'perishability':0.7, 'moisture':0.95, 'protein':0.1, 'fat':0.1},
    'spinach':        {'base_days':4,  'category':'vegetable', 'cuisine':'universal', 'perishability':0.9, 'moisture':0.92, 'protein':0.3, 'fat':0.1},
    'potato':         {'base_days':30, 'category':'vegetable', 'cuisine':'universal', 'perishability':0.2, 'moisture':0.80, 'protein':0.2, 'fat':0.1},
    'onion':          {'base_days':30, 'category':'vegetable', 'cuisine':'universal', 'perishability':0.2, 'moisture':0.89, 'protein':0.1, 'fat':0.1},
    'carrot':         {'base_days':21, 'category':'vegetable', 'cuisine':'universal', 'perishability':0.3, 'moisture':0.88, 'protein':0.1, 'fat':0.1},
    'capsicum':       {'base_days':10, 'category':'vegetable', 'cuisine':'universal', 'perishability':0.6, 'moisture':0.92, 'protein':0.1, 'fat':0.1},
    'brinjal':        {'base_days':7,  'category':'vegetable', 'cuisine':'indian',    'perishability':0.6, 'moisture':0.92, 'protein':0.1, 'fat':0.1},
    'cauliflower':    {'base_days':7,  'category':'vegetable', 'cuisine':'universal', 'perishability':0.6, 'moisture':0.92, 'protein':0.2, 'fat':0.1},
    'leafy_greens':   {'base_days':3,  'category':'vegetable', 'cuisine':'universal', 'perishability':0.95,'moisture':0.95, 'protein':0.3, 'fat':0.1},
    'cucumber':       {'base_days':7,  'category':'vegetable', 'cuisine':'universal', 'perishability':0.6, 'moisture':0.96, 'protein':0.1, 'fat':0.1},
    'garlic':         {'base_days':90, 'category':'vegetable', 'cuisine':'universal', 'perishability':0.1, 'moisture':0.63, 'protein':0.2, 'fat':0.1},
    'ginger':         {'base_days':30, 'category':'vegetable', 'cuisine':'universal', 'perishability':0.2, 'moisture':0.80, 'protein':0.2, 'fat':0.1},
    'mushroom':       {'base_days':5,  'category':'vegetable', 'cuisine':'universal', 'perishability':0.8, 'moisture':0.92, 'protein':0.3, 'fat':0.1},
    'corn':           {'base_days':3,  'category':'vegetable', 'cuisine':'universal', 'perishability':0.7, 'moisture':0.76, 'protein':0.3, 'fat':0.1},

    # RAW FRUITS
    'apple':          {'base_days':21, 'category':'fruit', 'cuisine':'universal', 'perishability':0.3, 'moisture':0.86, 'protein':0.0, 'fat':0.0},
    'banana':         {'base_days':5,  'category':'fruit', 'cuisine':'universal', 'perishability':0.8, 'moisture':0.75, 'protein':0.1, 'fat':0.0},
    'mango':          {'base_days':7,  'category':'fruit', 'cuisine':'indian',    'perishability':0.7, 'moisture':0.83, 'protein':0.1, 'fat':0.0},
    'grapes':         {'base_days':7,  'category':'fruit', 'cuisine':'universal', 'perishability':0.7, 'moisture':0.81, 'protein':0.1, 'fat':0.0},
    'orange':         {'base_days':14, 'category':'fruit', 'cuisine':'universal', 'perishability':0.4, 'moisture':0.87, 'protein':0.1, 'fat':0.0},
    'watermelon':     {'base_days':10, 'category':'fruit', 'cuisine':'universal', 'perishability':0.5, 'moisture':0.92, 'protein':0.1, 'fat':0.0},
    'papaya':         {'base_days':5,  'category':'fruit', 'cuisine':'universal', 'perishability':0.8, 'moisture':0.88, 'protein':0.1, 'fat':0.0},
    'strawberry':     {'base_days':3,  'category':'fruit', 'cuisine':'universal', 'perishability':0.9, 'moisture':0.91, 'protein':0.1, 'fat':0.0},
    'pomegranate':    {'base_days':14, 'category':'fruit', 'cuisine':'universal', 'perishability':0.3, 'moisture':0.78, 'protein':0.2, 'fat':0.1},

    # RAW MEAT & SEAFOOD
    'chicken_raw':    {'base_days':2,  'category':'meat', 'cuisine':'universal', 'perishability':0.95,'moisture':0.75, 'protein':0.9, 'fat':0.5},
    'beef_raw':       {'base_days':3,  'category':'meat', 'cuisine':'universal', 'perishability':0.9, 'moisture':0.70, 'protein':0.9, 'fat':0.7},
    'mutton_raw':     {'base_days':2,  'category':'meat', 'cuisine':'indian',    'perishability':0.9, 'moisture':0.72, 'protein':0.9, 'fat':0.6},
    'fish_raw':       {'base_days':1,  'category':'seafood','cuisine':'universal','perishability':0.99,'moisture':0.80, 'protein':0.9, 'fat':0.3},
    'prawn':          {'base_days':1,  'category':'seafood','cuisine':'universal','perishability':0.99,'moisture':0.78, 'protein':0.9, 'fat':0.2},
    'pork_raw':       {'base_days':2,  'category':'meat', 'cuisine':'universal', 'perishability':0.9, 'moisture':0.72, 'protein':0.9, 'fat':0.7},
    'eggs':           {'base_days':28, 'category':'dairy', 'cuisine':'universal', 'perishability':0.2, 'moisture':0.75, 'protein':0.6, 'fat':0.5},

    # DAIRY
    'milk':           {'base_days':7,  'category':'dairy', 'cuisine':'universal', 'perishability':0.8, 'moisture':0.88, 'protein':0.3, 'fat':0.4},
    'yogurt':         {'base_days':10, 'category':'dairy', 'cuisine':'universal', 'perishability':0.5, 'moisture':0.88, 'protein':0.3, 'fat':0.3},
    'cheese':         {'base_days':21, 'category':'dairy', 'cuisine':'universal', 'perishability':0.3, 'moisture':0.40, 'protein':0.5, 'fat':0.8},
    'butter':         {'base_days':30, 'category':'dairy', 'cuisine':'universal', 'perishability':0.2, 'moisture':0.20, 'protein':0.1, 'fat':0.9},
    'paneer':         {'base_days':5,  'category':'dairy', 'cuisine':'indian',    'perishability':0.7, 'moisture':0.55, 'protein':0.6, 'fat':0.6},
    'cream':          {'base_days':7,  'category':'dairy', 'cuisine':'universal', 'perishability':0.6, 'moisture':0.65, 'protein':0.2, 'fat':0.8},

    # COOKED INDIAN DISHES
    'chicken_curry':  {'base_days':2,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.85,'moisture':0.70, 'protein':0.8, 'fat':0.6},
    'dal':            {'base_days':2,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.7, 'moisture':0.80, 'protein':0.5, 'fat':0.2},
    'rice_cooked':    {'base_days':1,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.9, 'moisture':0.70, 'protein':0.2, 'fat':0.1},
    'biryani':        {'base_days':2,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.85,'moisture':0.65, 'protein':0.6, 'fat':0.5},
    'sambar':         {'base_days':1,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.85,'moisture':0.85, 'protein':0.3, 'fat':0.2},
    'chapati':        {'base_days':1,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.8, 'moisture':0.35, 'protein':0.3, 'fat':0.1},
    'sabzi':          {'base_days':2,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.8, 'moisture':0.75, 'protein':0.2, 'fat':0.3},
    'idli':           {'base_days':1,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.85,'moisture':0.60, 'protein':0.3, 'fat':0.1},
    'dosa_batter':    {'base_days':3,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.75,'moisture':0.75, 'protein':0.3, 'fat':0.1},
    'paneer_dish':    {'base_days':2,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.8, 'moisture':0.65, 'protein':0.6, 'fat':0.5},
    'fish_curry':     {'base_days':1,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.95,'moisture':0.75, 'protein':0.8, 'fat':0.4},
    'mutton_curry':   {'base_days':2,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.88,'moisture':0.70, 'protein':0.8, 'fat':0.6},
    'khichdi':        {'base_days':1,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.85,'moisture':0.75, 'protein':0.3, 'fat':0.2},
    'poha':           {'base_days':1,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.8, 'moisture':0.50, 'protein':0.2, 'fat':0.2},
    'upma':           {'base_days':1,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.8, 'moisture':0.55, 'protein':0.2, 'fat':0.2},
    'rasam':          {'base_days':1,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.85,'moisture':0.90, 'protein':0.1, 'fat':0.1},
    'curd_rice':      {'base_days':1,  'category':'cooked_indian', 'cuisine':'indian', 'perishability':0.8, 'moisture':0.75, 'protein':0.3, 'fat':0.2},

    # COOKED GLOBAL DISHES
    'fried_rice':     {'base_days':2,  'category':'cooked_asian',   'cuisine':'chinese',  'perishability':0.8, 'moisture':0.60, 'protein':0.4, 'fat':0.4},
    'noodles':        {'base_days':2,  'category':'cooked_asian',   'cuisine':'chinese',  'perishability':0.75,'moisture':0.65, 'protein':0.3, 'fat':0.3},
    'pasta':          {'base_days':3,  'category':'cooked_italian', 'cuisine':'italian',  'perishability':0.7, 'moisture':0.65, 'protein':0.3, 'fat':0.3},
    'pizza':          {'base_days':2,  'category':'cooked_italian', 'cuisine':'italian',  'perishability':0.6, 'moisture':0.40, 'protein':0.4, 'fat':0.5},
    'burger':         {'base_days':1,  'category':'cooked_western', 'cuisine':'western',  'perishability':0.85,'moisture':0.55, 'protein':0.5, 'fat':0.6},
    'sandwich':       {'base_days':1,  'category':'cooked_western', 'cuisine':'western',  'perishability':0.85,'moisture':0.50, 'protein':0.4, 'fat':0.4},
    'soup':           {'base_days':3,  'category':'cooked_western', 'cuisine':'universal','perishability':0.7, 'moisture':0.90, 'protein':0.3, 'fat':0.2},
    'fried_chicken':  {'base_days':2,  'category':'cooked_western', 'cuisine':'western',  'perishability':0.8, 'moisture':0.50, 'protein':0.7, 'fat':0.6},
    'sushi':          {'base_days':1,  'category':'cooked_asian',   'cuisine':'japanese', 'perishability':0.99,'moisture':0.75, 'protein':0.7, 'fat':0.3},
    'ramen':          {'base_days':2,  'category':'cooked_asian',   'cuisine':'japanese', 'perishability':0.8, 'moisture':0.85, 'protein':0.4, 'fat':0.4},
    'stir_fry':       {'base_days':2,  'category':'cooked_asian',   'cuisine':'chinese',  'perishability':0.75,'moisture':0.70, 'protein':0.4, 'fat':0.3},
    'tacos':          {'base_days':1,  'category':'cooked_mexican', 'cuisine':'mexican',  'perishability':0.85,'moisture':0.55, 'protein':0.5, 'fat':0.5},

    # PACKAGED / PROCESSED
    'bread':          {'base_days':5,  'category':'packaged', 'cuisine':'universal', 'perishability':0.5, 'moisture':0.38, 'protein':0.3, 'fat':0.1},
    'biscuits':       {'base_days':90, 'category':'packaged', 'cuisine':'universal', 'perishability':0.1, 'moisture':0.05, 'protein':0.1, 'fat':0.3},
    'chips':          {'base_days':60, 'category':'packaged', 'cuisine':'universal', 'perishability':0.1, 'moisture':0.02, 'protein':0.1, 'fat':0.5},
    'instant_noodles':{'base_days':180,'category':'packaged', 'cuisine':'universal', 'perishability':0.05,'moisture':0.05, 'protein':0.2, 'fat':0.2},
    'canned_food':    {'base_days':730,'category':'packaged', 'cuisine':'universal', 'perishability':0.01,'moisture':0.70, 'protein':0.3, 'fat':0.2},
    'jam':            {'base_days':180,'category':'packaged', 'cuisine':'universal', 'perishability':0.05,'moisture':0.35, 'protein':0.0, 'fat':0.0},
    'ketchup':        {'base_days':180,'category':'packaged', 'cuisine':'universal', 'perishability':0.05,'moisture':0.70, 'protein':0.0, 'fat':0.0},
    'mayonnaise':     {'base_days':60, 'category':'packaged', 'cuisine':'universal', 'perishability':0.3, 'moisture':0.40, 'protein':0.1, 'fat':0.9},

    # OILS
    'sunflower_oil':  {'base_days':365,'category':'oil', 'cuisine':'universal', 'perishability':0.05,'moisture':0.01, 'protein':0.0, 'fat':1.0},
    'olive_oil':      {'base_days':548,'category':'oil', 'cuisine':'universal', 'perishability':0.03,'moisture':0.01, 'protein':0.0, 'fat':1.0},
    'coconut_oil':    {'base_days':730,'category':'oil', 'cuisine':'indian',    'perishability':0.02,'moisture':0.01, 'protein':0.0, 'fat':1.0},
    'mustard_oil':    {'base_days':365,'category':'oil', 'cuisine':'indian',    'perishability':0.04,'moisture':0.01, 'protein':0.0, 'fat':1.0},
    'sesame_oil':     {'base_days':365,'category':'oil', 'cuisine':'asian',     'perishability':0.04,'moisture':0.01, 'protein':0.0, 'fat':1.0},
    'vegetable_oil':  {'base_days':365,'category':'oil', 'cuisine':'universal', 'perishability':0.04,'moisture':0.01, 'protein':0.0, 'fat':1.0},
    'ghee':           {'base_days':365,'category':'oil', 'cuisine':'indian',    'perishability':0.05,'moisture':0.02, 'protein':0.0, 'fat':1.0},

    # GRAINS & PULSES
    'rice_raw':       {'base_days':365,'category':'grain', 'cuisine':'universal', 'perishability':0.05,'moisture':0.12, 'protein':0.2, 'fat':0.1},
    'flour':          {'base_days':180,'category':'grain', 'cuisine':'universal', 'perishability':0.1, 'moisture':0.14, 'protein':0.3, 'fat':0.1},
    'lentils':        {'base_days':365,'category':'grain', 'cuisine':'indian',    'perishability':0.05,'moisture':0.12, 'protein':0.6, 'fat':0.1},
    'chickpeas':      {'base_days':365,'category':'grain', 'cuisine':'indian',    'perishability':0.05,'moisture':0.12, 'protein':0.5, 'fat':0.1},

    # FERMENTED FOODS
    'pickle':         {'base_days':180,'category':'fermented', 'cuisine':'indian',    'perishability':0.05,'moisture':0.70, 'protein':0.1, 'fat':0.1},
    'kimchi':         {'base_days':90, 'category':'fermented', 'cuisine':'korean',    'perishability':0.1, 'moisture':0.90, 'protein':0.1, 'fat':0.1},
    'sauerkraut':     {'base_days':90, 'category':'fermented', 'cuisine':'western',   'perishability':0.1, 'moisture':0.90, 'protein':0.1, 'fat':0.1},
    'kombucha':       {'base_days':30, 'category':'fermented', 'cuisine':'universal', 'perishability':0.2, 'moisture':0.97, 'protein':0.0, 'fat':0.0},
    'miso':           {'base_days':180,'category':'fermented', 'cuisine':'japanese',  'perishability':0.1, 'moisture':0.50, 'protein':0.4, 'fat':0.2},

    # BEVERAGES
    'fresh_juice':    {'base_days':2,  'category':'beverage', 'cuisine':'universal', 'perishability':0.9, 'moisture':0.95, 'protein':0.1, 'fat':0.0},
    'coconut_water':  {'base_days':1,  'category':'beverage', 'cuisine':'tropical',  'perishability':0.95,'moisture':0.95, 'protein':0.1, 'fat':0.0},
}

records = []
food_list = list(FOODS.keys())

STORAGE_PROFILES = {
    'refrigerator': {'temp_range': (2, 8),    'hum_range': (50, 80)},
    'freezer':      {'temp_range': (-20, -5), 'hum_range': (30, 60)},
    'pantry':       {'temp_range': (15, 25),  'hum_range': (40, 70)},
    'counter':      {'temp_range': (20, 35),  'hum_range': (50, 85)},
    'cellar':       {'temp_range': (10, 18),  'hum_range': (60, 80)},
    'airtight_container': {'temp_range': (20, 30), 'hum_range': (20, 50)},
}

for _ in range(n):
    food = np.random.choice(food_list)
    props = FOODS[food]

    storage = np.random.choice(list(STORAGE_PROFILES.keys()))
    profile = STORAGE_PROFILES[storage]

    temperature = np.random.uniform(*profile['temp_range'])
    humidity    = np.random.uniform(*profile['hum_range'])
    co2_level   = np.random.uniform(400, 2000)

    # Perishability index = weighted combination
    perishability_index = (
        props['perishability'] * 0.5 +
        props['moisture']      * 0.3 +
        props['protein']       * 0.15 +
        props['fat']           * 0.05
    )

    temp_factor     = max(0.01, 1 - 0.025 * max(0, temperature - 4) * perishability_index)
    humidity_factor = max(0.01, 1 - 0.005 * max(0, humidity - 50)   * props['moisture'])
    co2_factor      = max(0.01, 1 - 0.0002 * max(0, co2_level - 400) * perishability_index)

    days = props['base_days'] * temp_factor * humidity_factor * co2_factor
    days = max(0, days + np.random.normal(0, days * 0.05))
    days = round(days, 1)

    if days <= 0:       status = 'expired'
    elif days <= 1:     status = 'critical'
    elif days <= 3:     status = 'warning'
    else:               status = 'fresh'

    records.append({
        'food_item':          food,
        'category':           props['category'],
        'cuisine':            props['cuisine'],
        'temperature':        round(temperature, 1),
        'humidity':           round(humidity, 1),
        'co2_level':          round(co2_level, 1),
        'storage_type':       storage,
        'moisture_content':   props['moisture'],
        'protein_content':    props['protein'],
        'fat_content':        props['fat'],
        'perishability_index':round(perishability_index, 3),
        'days_remaining':     days,
        'status':             status
    })

df = pd.DataFrame(records)
df.to_csv('data/food_expiry_dataset.csv', index=False)
print(f"Dataset: {len(df)} rows | {df['food_item'].nunique()} food types")
print(df['status'].value_counts())
print(df['category'].value_counts())