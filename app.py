from flask import Flask, render_template, request, jsonify
import joblib, json, requests
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load models
regressor   = joblib.load('models/regressor.pkl')
classifier  = joblib.load('models/classifier.pkl')
le_food     = joblib.load('models/le_food.pkl')
le_storage  = joblib.load('models/le_storage.pkl')
le_category = joblib.load('models/le_category.pkl')
le_cuisine  = joblib.load('models/le_cuisine.pkl')
le_status   = joblib.load('models/le_status.pkl')

with open('models/meta.json') as f:
    meta = json.load(f)

# Food property lookup for feature engineering
FOOD_PROPS = {
    'tomato':{'category':'vegetable','cuisine':'universal','moisture':0.95,'protein':0.1,'fat':0.1,'perishability':0.7},
    'spinach':{'category':'vegetable','cuisine':'universal','moisture':0.92,'protein':0.3,'fat':0.1,'perishability':0.9},
    'potato':{'category':'vegetable','cuisine':'universal','moisture':0.80,'protein':0.2,'fat':0.1,'perishability':0.2},
    'onion':{'category':'vegetable','cuisine':'universal','moisture':0.89,'protein':0.1,'fat':0.1,'perishability':0.2},
    'carrot':{'category':'vegetable','cuisine':'universal','moisture':0.88,'protein':0.1,'fat':0.1,'perishability':0.3},
    'capsicum':{'category':'vegetable','cuisine':'universal','moisture':0.92,'protein':0.1,'fat':0.1,'perishability':0.6},
    'brinjal':{'category':'vegetable','cuisine':'indian','moisture':0.92,'protein':0.1,'fat':0.1,'perishability':0.6},
    'cauliflower':{'category':'vegetable','cuisine':'universal','moisture':0.92,'protein':0.2,'fat':0.1,'perishability':0.6},
    'leafy_greens':{'category':'vegetable','cuisine':'universal','moisture':0.95,'protein':0.3,'fat':0.1,'perishability':0.95},
    'cucumber':{'category':'vegetable','cuisine':'universal','moisture':0.96,'protein':0.1,'fat':0.1,'perishability':0.6},
    'garlic':{'category':'vegetable','cuisine':'universal','moisture':0.63,'protein':0.2,'fat':0.1,'perishability':0.1},
    'ginger':{'category':'vegetable','cuisine':'universal','moisture':0.80,'protein':0.2,'fat':0.1,'perishability':0.2},
    'mushroom':{'category':'vegetable','cuisine':'universal','moisture':0.92,'protein':0.3,'fat':0.1,'perishability':0.8},
    'corn':{'category':'vegetable','cuisine':'universal','moisture':0.76,'protein':0.3,'fat':0.1,'perishability':0.7},
    'apple':{'category':'fruit','cuisine':'universal','moisture':0.86,'protein':0.0,'fat':0.0,'perishability':0.3},
    'banana':{'category':'fruit','cuisine':'universal','moisture':0.75,'protein':0.1,'fat':0.0,'perishability':0.8},
    'mango':{'category':'fruit','cuisine':'indian','moisture':0.83,'protein':0.1,'fat':0.0,'perishability':0.7},
    'grapes':{'category':'fruit','cuisine':'universal','moisture':0.81,'protein':0.1,'fat':0.0,'perishability':0.7},
    'orange':{'category':'fruit','cuisine':'universal','moisture':0.87,'protein':0.1,'fat':0.0,'perishability':0.4},
    'watermelon':{'category':'fruit','cuisine':'universal','moisture':0.92,'protein':0.1,'fat':0.0,'perishability':0.5},
    'papaya':{'category':'fruit','cuisine':'universal','moisture':0.88,'protein':0.1,'fat':0.0,'perishability':0.8},
    'strawberry':{'category':'fruit','cuisine':'universal','moisture':0.91,'protein':0.1,'fat':0.0,'perishability':0.9},
    'pomegranate':{'category':'fruit','cuisine':'universal','moisture':0.78,'protein':0.2,'fat':0.1,'perishability':0.3},
    'chicken_raw':{'category':'meat','cuisine':'universal','moisture':0.75,'protein':0.9,'fat':0.5,'perishability':0.95},
    'beef_raw':{'category':'meat','cuisine':'universal','moisture':0.70,'protein':0.9,'fat':0.7,'perishability':0.9},
    'mutton_raw':{'category':'meat','cuisine':'indian','moisture':0.72,'protein':0.9,'fat':0.6,'perishability':0.9},
    'fish_raw':{'category':'seafood','cuisine':'universal','moisture':0.80,'protein':0.9,'fat':0.3,'perishability':0.99},
    'prawn':{'category':'seafood','cuisine':'universal','moisture':0.78,'protein':0.9,'fat':0.2,'perishability':0.99},
    'pork_raw':{'category':'meat','cuisine':'universal','moisture':0.72,'protein':0.9,'fat':0.7,'perishability':0.9},
    'eggs':{'category':'dairy','cuisine':'universal','moisture':0.75,'protein':0.6,'fat':0.5,'perishability':0.2},
    'milk':{'category':'dairy','cuisine':'universal','moisture':0.88,'protein':0.3,'fat':0.4,'perishability':0.8},
    'yogurt':{'category':'dairy','cuisine':'universal','moisture':0.88,'protein':0.3,'fat':0.3,'perishability':0.5},
    'cheese':{'category':'dairy','cuisine':'universal','moisture':0.40,'protein':0.5,'fat':0.8,'perishability':0.3},
    'butter':{'category':'dairy','cuisine':'universal','moisture':0.20,'protein':0.1,'fat':0.9,'perishability':0.2},
    'paneer':{'category':'dairy','cuisine':'indian','moisture':0.55,'protein':0.6,'fat':0.6,'perishability':0.7},
    'cream':{'category':'dairy','cuisine':'universal','moisture':0.65,'protein':0.2,'fat':0.8,'perishability':0.6},
    'chicken_curry':{'category':'cooked_indian','cuisine':'indian','moisture':0.70,'protein':0.8,'fat':0.6,'perishability':0.85},
    'dal':{'category':'cooked_indian','cuisine':'indian','moisture':0.80,'protein':0.5,'fat':0.2,'perishability':0.7},
    'rice_cooked':{'category':'cooked_indian','cuisine':'indian','moisture':0.70,'protein':0.2,'fat':0.1,'perishability':0.9},
    'biryani':{'category':'cooked_indian','cuisine':'indian','moisture':0.65,'protein':0.6,'fat':0.5,'perishability':0.85},
    'sambar':{'category':'cooked_indian','cuisine':'indian','moisture':0.85,'protein':0.3,'fat':0.2,'perishability':0.85},
    'chapati':{'category':'cooked_indian','cuisine':'indian','moisture':0.35,'protein':0.3,'fat':0.1,'perishability':0.8},
    'sabzi':{'category':'cooked_indian','cuisine':'indian','moisture':0.75,'protein':0.2,'fat':0.3,'perishability':0.8},
    'idli':{'category':'cooked_indian','cuisine':'indian','moisture':0.60,'protein':0.3,'fat':0.1,'perishability':0.85},
    'dosa_batter':{'category':'cooked_indian','cuisine':'indian','moisture':0.75,'protein':0.3,'fat':0.1,'perishability':0.75},
    'paneer_dish':{'category':'cooked_indian','cuisine':'indian','moisture':0.65,'protein':0.6,'fat':0.5,'perishability':0.8},
    'fish_curry':{'category':'cooked_indian','cuisine':'indian','moisture':0.75,'protein':0.8,'fat':0.4,'perishability':0.95},
    'mutton_curry':{'category':'cooked_indian','cuisine':'indian','moisture':0.70,'protein':0.8,'fat':0.6,'perishability':0.88},
    'khichdi':{'category':'cooked_indian','cuisine':'indian','moisture':0.75,'protein':0.3,'fat':0.2,'perishability':0.85},
    'poha':{'category':'cooked_indian','cuisine':'indian','moisture':0.50,'protein':0.2,'fat':0.2,'perishability':0.8},
    'upma':{'category':'cooked_indian','cuisine':'indian','moisture':0.55,'protein':0.2,'fat':0.2,'perishability':0.8},
    'rasam':{'category':'cooked_indian','cuisine':'indian','moisture':0.90,'protein':0.1,'fat':0.1,'perishability':0.85},
    'curd_rice':{'category':'cooked_indian','cuisine':'indian','moisture':0.75,'protein':0.3,'fat':0.2,'perishability':0.8},
    'fried_rice':{'category':'cooked_asian','cuisine':'chinese','moisture':0.60,'protein':0.4,'fat':0.4,'perishability':0.8},
    'noodles':{'category':'cooked_asian','cuisine':'chinese','moisture':0.65,'protein':0.3,'fat':0.3,'perishability':0.75},
    'pasta':{'category':'cooked_italian','cuisine':'italian','moisture':0.65,'protein':0.3,'fat':0.3,'perishability':0.7},
    'pizza':{'category':'cooked_italian','cuisine':'italian','moisture':0.40,'protein':0.4,'fat':0.5,'perishability':0.6},
    'burger':{'category':'cooked_western','cuisine':'western','moisture':0.55,'protein':0.5,'fat':0.6,'perishability':0.85},
    'sandwich':{'category':'cooked_western','cuisine':'western','moisture':0.50,'protein':0.4,'fat':0.4,'perishability':0.85},
    'soup':{'category':'cooked_western','cuisine':'universal','moisture':0.90,'protein':0.3,'fat':0.2,'perishability':0.7},
    'fried_chicken':{'category':'cooked_western','cuisine':'western','moisture':0.50,'protein':0.7,'fat':0.6,'perishability':0.8},
    'sushi':{'category':'cooked_asian','cuisine':'japanese','moisture':0.75,'protein':0.7,'fat':0.3,'perishability':0.99},
    'ramen':{'category':'cooked_asian','cuisine':'japanese','moisture':0.85,'protein':0.4,'fat':0.4,'perishability':0.8},
    'stir_fry':{'category':'cooked_asian','cuisine':'chinese','moisture':0.70,'protein':0.4,'fat':0.3,'perishability':0.75},
    'tacos':{'category':'cooked_mexican','cuisine':'mexican','moisture':0.55,'protein':0.5,'fat':0.5,'perishability':0.85},
    'bread':{'category':'packaged','cuisine':'universal','moisture':0.38,'protein':0.3,'fat':0.1,'perishability':0.5},
    'biscuits':{'category':'packaged','cuisine':'universal','moisture':0.05,'protein':0.1,'fat':0.3,'perishability':0.1},
    'chips':{'category':'packaged','cuisine':'universal','moisture':0.02,'protein':0.1,'fat':0.5,'perishability':0.1},
    'instant_noodles':{'category':'packaged','cuisine':'universal','moisture':0.05,'protein':0.2,'fat':0.2,'perishability':0.05},
    'canned_food':{'category':'packaged','cuisine':'universal','moisture':0.70,'protein':0.3,'fat':0.2,'perishability':0.01},
    'jam':{'category':'packaged','cuisine':'universal','moisture':0.35,'protein':0.0,'fat':0.0,'perishability':0.05},
    'ketchup':{'category':'packaged','cuisine':'universal','moisture':0.70,'protein':0.0,'fat':0.0,'perishability':0.05},
    'mayonnaise':{'category':'packaged','cuisine':'universal','moisture':0.40,'protein':0.1,'fat':0.9,'perishability':0.3},
    'sunflower_oil':{'category':'oil','cuisine':'universal','moisture':0.01,'protein':0.0,'fat':1.0,'perishability':0.05},
    'olive_oil':{'category':'oil','cuisine':'universal','moisture':0.01,'protein':0.0,'fat':1.0,'perishability':0.03},
    'coconut_oil':{'category':'oil','cuisine':'indian','moisture':0.01,'protein':0.0,'fat':1.0,'perishability':0.02},
    'mustard_oil':{'category':'oil','cuisine':'indian','moisture':0.01,'protein':0.0,'fat':1.0,'perishability':0.04},
    'sesame_oil':{'category':'oil','cuisine':'asian','moisture':0.01,'protein':0.0,'fat':1.0,'perishability':0.04},
    'vegetable_oil':{'category':'oil','cuisine':'universal','moisture':0.01,'protein':0.0,'fat':1.0,'perishability':0.04},
    'ghee':{'category':'oil','cuisine':'indian','moisture':0.02,'protein':0.0,'fat':1.0,'perishability':0.05},
    'rice_raw':{'category':'grain','cuisine':'universal','moisture':0.12,'protein':0.2,'fat':0.1,'perishability':0.05},
    'flour':{'category':'grain','cuisine':'universal','moisture':0.14,'protein':0.3,'fat':0.1,'perishability':0.1},
    'lentils':{'category':'grain','cuisine':'indian','moisture':0.12,'protein':0.6,'fat':0.1,'perishability':0.05},
    'chickpeas':{'category':'grain','cuisine':'indian','moisture':0.12,'protein':0.5,'fat':0.1,'perishability':0.05},
    'pickle':{'category':'fermented','cuisine':'indian','moisture':0.70,'protein':0.1,'fat':0.1,'perishability':0.05},
    'kimchi':{'category':'fermented','cuisine':'korean','moisture':0.90,'protein':0.1,'fat':0.1,'perishability':0.1},
    'sauerkraut':{'category':'fermented','cuisine':'western','moisture':0.90,'protein':0.1,'fat':0.1,'perishability':0.1},
    'kombucha':{'category':'fermented','cuisine':'universal','moisture':0.97,'protein':0.0,'fat':0.0,'perishability':0.2},
    'miso':{'category':'fermented','cuisine':'japanese','moisture':0.50,'protein':0.4,'fat':0.2,'perishability':0.1},
    'fresh_juice':{'category':'beverage','cuisine':'universal','moisture':0.95,'protein':0.1,'fat':0.0,'perishability':0.9},
    'coconut_water':{'category':'beverage','cuisine':'tropical','moisture':0.95,'protein':0.1,'fat':0.0,'perishability':0.95},
}

NLP_MAP = {
    'chicken biryani':'biryani','veg biryani':'biryani','mutton biryani':'biryani',
    'dal tadka':'dal','dal fry':'dal','dal makhani':'dal',
    'butter chicken':'chicken_curry','chicken tikka masala':'chicken_curry','chicken tikka':'chicken_curry',
    'palak paneer':'paneer_dish','paneer butter masala':'paneer_dish','shahi paneer':'paneer_dish',
    'fish fry':'fish_curry','prawn curry':'fish_curry','fish masala':'fish_curry',
    'aloo gobi':'sabzi','baingan bharta':'sabzi','aloo sabzi':'sabzi','mixed veg':'sabzi',
    'plain rice':'rice_cooked','steamed rice':'rice_cooked','white rice':'rice_cooked',
    'roti':'chapati','naan':'chapati','paratha':'chapati','tandoori roti':'chapati',
    'hakka noodles':'noodles','chow mein':'noodles','egg noodles':'noodles',
    'fried rice':'fried_rice','egg fried rice':'fried_rice','veg fried rice':'fried_rice',
    'grilled chicken':'fried_chicken','chicken wings':'fried_chicken','kfc chicken':'fried_chicken',
    'veggie burger':'burger','cheese burger':'burger','aloo burger':'burger',
    'carbonara':'pasta','bolognese':'pasta','aglio olio':'pasta','penne':'pasta',
    'margherita pizza':'pizza','veg pizza':'pizza','chicken pizza':'pizza',
    'miso soup':'soup','tom yum':'soup','minestrone':'soup','tomato soup':'soup',
    'california roll':'sushi','salmon roll':'sushi','tuna roll':'sushi',
    'raw chicken':'chicken_raw','fresh chicken':'chicken_raw',
    'raw fish':'fish_raw','fresh fish':'fish_raw',
}

STATUS_INFO = {
    'fresh':    {'color':'#22c55e','icon':'✓','message':'Safe to consume','gradient':'from-green'},
    'warning':  {'color':'#f59e0b','icon':'⚠','message':'Consume within 24–48 hrs','gradient':'from-amber'},
    'critical': {'color':'#ef4444','icon':'!','message':'Consume immediately or discard','gradient':'from-red'},
    'expired':  {'color':'#6b7280','icon':'✕','message':'Do not consume — discard safely','gradient':'from-gray'},
}

STORAGE_TIPS = {
    'refrigerator': 'Keep at 2–4°C. Store raw meat on the bottom shelf.',
    'freezer':      'Freeze at -18°C or below. Label with date.',
    'pantry':       'Store in cool, dry place away from sunlight.',
    'counter':      'Keep away from heat sources. Use within hours for cooked food.',
    'cellar':       'Ideal for root vegetables and wine.',
    'airtight_container': 'Reduces oxygen exposure — extends shelf life significantly.',
}

def fetch_weather(lat=15.3647, lon=75.1240):
    try:
        url = (f"https://api.open-meteo.com/v1/forecast"
               f"?latitude={lat}&longitude={lon}"
               f"&current=temperature_2m,relative_humidity_2m&timezone=auto")
        r = requests.get(url, timeout=5)
        d = r.json()['current']
        return {'temperature': d['temperature_2m'], 'humidity': d['relative_humidity_2m'], 'source': 'live'}
    except:
        return {'temperature': 30, 'humidity': 65, 'source': 'default'}

def build_features(food, storage, temp, hum, co2):
    props = FOOD_PROPS.get(food, FOOD_PROPS['tomato'])
    p = props['perishability']
    m = props['moisture']
    pr = props['protein']
    fa = props['fat']
    cat = props['category']
    cuis = props['cuisine']

    pi = p * 0.5 + m * 0.3 + pr * 0.15 + fa * 0.05
    thi = temp * hum / 100
    sri = (pi * temp) / (100 - hum + 1)
    iht = int(temp > 30)
    ihh = int(hum > 75)
    ihc = int(co2 > 1000)
    cs  = iht + ihh + ihc

    food_enc    = le_food.transform([food])[0]
    storage_enc = le_storage.transform([storage])[0]
    cat_enc     = le_category.transform([cat])[0]
    cuis_enc    = le_cuisine.transform([cuis])[0]

    return np.array([[food_enc, storage_enc, cat_enc, cuis_enc,
                      temp, hum, co2, m, pr, fa, pi,
                      thi, sri, iht, ihh, ihc, cs]]), props, pi

def nlp_resolve(query):
    q = query.lower().strip()
    if q in NLP_MAP: return NLP_MAP[q], True
    for k, v in NLP_MAP.items():
        if k in q or q in k: return v, True
    q_clean = q.replace(' ', '_')
    if q_clean in FOOD_PROPS: return q_clean, True
    for food in FOOD_PROPS:
        if food.replace('_',' ') in q or q in food.replace('_',' '): return food, True
    return None, False

def get_recommendations(food, storage, temp, hum, co2, days, status):
    recs = []
    props = FOOD_PROPS.get(food, {})

    if status == 'expired':
        return ['Discard this food immediately.', 'Clean storage area to prevent cross-contamination.']
    if temp > 30 and props.get('perishability', 0) > 0.5:
        recs.append(f'Move to refrigerator — current {temp}°C is too warm.')
    if hum > 80:
        recs.append('Reduce humidity — use silica gel packets or a dehumidifier.')
    if co2 > 1200:
        recs.append('Improve ventilation — high CO₂ accelerates spoilage.')
    if storage == 'counter' and props.get('perishability', 0) > 0.7:
        recs.append(f'Refrigerate {food.replace("_"," ")} — counter storage shortens life significantly.')
    if days < 2:
        recs.append('Cook/consume immediately or freeze to extend life.')
    if storage != 'airtight_container' and props.get('category') in ['packaged','grain']:
        recs.append('Store in an airtight container to extend shelf life.')
    if not recs:
        recs.append(f'Current conditions are good. Keep in {storage}.')
    return recs

@app.route('/')
def index():
    categories = sorted(set(p['category'] for p in FOOD_PROPS.values()))
    return render_template('index.html',
        food_items=sorted(FOOD_PROPS.keys()),
        storage_types=list(STORAGE_TIPS.keys()),
        categories=categories,
        model_metrics=meta.get('model_metrics', {}))

@app.route('/api/weather')
def weather():
    lat = request.args.get('lat', 15.3647, type=float)
    lon = request.args.get('lon', 75.1240, type=float)
    return jsonify(fetch_weather(lat, lon))

@app.route('/api/resolve_food', methods=['POST'])
def resolve_food():
    query = request.json.get('query', '')
    food, found = nlp_resolve(query)
    return jsonify({'resolved': food, 'found': found,
                    'display': food.replace('_',' ').title() if food else None})

@app.route('/api/predict', methods=['POST'])
def predict():
    d = request.json
    food    = d['food_item']
    storage = d['storage_type']
    temp    = float(d['temperature'])
    hum     = float(d['humidity'])
    co2     = float(d['co2_level'])

    X, props, pi = build_features(food, storage, temp, hum, co2)
    days   = max(0, float(regressor.predict(X)[0]))
    status = le_status.inverse_transform(classifier.predict(X))[0]
    proba  = classifier.predict_proba(X)[0]
    confidence = float(max(proba)) * 100

    recs = get_recommendations(food, storage, temp, hum, co2, days, status)

    return jsonify({
        'days_remaining':     round(days, 1),
        'hours_remaining':    round(days * 24, 0),
        'status':             status,
        'status_info':        STATUS_INFO.get(status, STATUS_INFO['fresh']),
        'confidence':         round(confidence, 1),
        'recommendations':    recs,
        'storage_tip':        STORAGE_TIPS.get(storage, ''),
        'perishability_index':round(pi, 3),
        'food_category':      props['category'],
        'food_cuisine':       props['cuisine'],
        'input_echo': {
            'food': food, 'storage': storage,
            'temperature': temp, 'humidity': hum, 'co2': co2
        }
    })

@app.route('/api/whatif', methods=['POST'])
def whatif():
    """Simulate different storage scenarios for same food."""
    d = request.json
    food = d['food_item']
    temp = float(d['temperature'])
    hum  = float(d['humidity'])
    co2  = float(d['co2_level'])

    scenarios = [
        {'storage': 'freezer',      'temp': -18, 'hum': 40,  'co2': co2},
        {'storage': 'refrigerator', 'temp': 4,   'hum': 65,  'co2': co2},
        {'storage': 'airtight_container', 'temp': temp, 'hum': max(20, hum-30), 'co2': co2},
        {'storage': 'pantry',       'temp': 20,  'hum': 55,  'co2': co2},
        {'storage': 'counter',      'temp': temp,'hum': hum, 'co2': co2},
    ]
    results = []
    for s in scenarios:
        try:
            X, _, _ = build_features(food, s['storage'], s['temp'], s['hum'], s['co2'])
            days = max(0, float(regressor.predict(X)[0]))
            status = le_status.inverse_transform(classifier.predict(X))[0]
            results.append({
                'storage': s['storage'],
                'temp': s['temp'], 'hum': s['hum'],
                'days': round(days, 1),
                'status': status,
                'color': STATUS_INFO[status]['color']
            })
        except:
            pass
    results.sort(key=lambda x: x['days'], reverse=True)
    return jsonify({'scenarios': results})

@app.route('/api/batch', methods=['POST'])
def batch_predict():
    """Predict for multiple foods at once."""
    items = request.json.get('items', [])
    results = []
    for item in items:
        try:
            X, props, pi = build_features(
                item['food_item'], item['storage_type'],
                float(item['temperature']), float(item['humidity']), float(item['co2_level'])
            )
            days   = max(0, float(regressor.predict(X)[0]))
            status = le_status.inverse_transform(classifier.predict(X))[0]
            results.append({
                'food': item['food_item'],
                'days': round(days, 1),
                'status': status,
                'color': STATUS_INFO[status]['color'],
                'icon':  STATUS_INFO[status]['icon']
            })
        except Exception as e:
            results.append({'food': item['food_item'], 'error': str(e)})
    results.sort(key=lambda x: x.get('days', 999))
    return jsonify({'results': results})

FOOD_EMOJIS = {
    'tomato':'🍅','spinach':'🥬','potato':'🥔','onion':'🧅','carrot':'🥕',
    'capsicum':'🫑','brinjal':'🍆','cauliflower':'🥦','leafy_greens':'🥬',
    'cucumber':'🥒','garlic':'🧄','ginger':'🫚','mushroom':'🍄','corn':'🌽',
    'apple':'🍎','banana':'🍌','mango':'🥭','grapes':'🍇','orange':'🍊',
    'watermelon':'🍉','papaya':'🍈','strawberry':'🍓','pomegranate':'🍎',
    'chicken_raw':'🍗','beef_raw':'🥩','mutton_raw':'🥩','fish_raw':'🐟',
    'prawn':'🦐','pork_raw':'🥩','eggs':'🥚','milk':'🥛','yogurt':'🫙',
    'cheese':'🧀','butter':'🧈','paneer':'🧀','cream':'🥛',
    'chicken_curry':'🍛','dal':'🍲','rice_cooked':'🍚','biryani':'🍛',
    'sambar':'🍲','chapati':'🫓','sabzi':'🥘','idli':'🫓','dosa_batter':'🫓',
    'paneer_dish':'🍛','fish_curry':'🐟','mutton_curry':'🍖','khichdi':'🍲',
    'poha':'🍽','upma':'🍽','rasam':'🍲','curd_rice':'🍚',
    'fried_rice':'🍳','noodles':'🍜','pasta':'🍝','pizza':'🍕',
    'burger':'🍔','sandwich':'🥪','soup':'🍵','fried_chicken':'🍗',
    'sushi':'🍣','ramen':'🍜','stir_fry':'🥘','tacos':'🌮',
    'bread':'🍞','biscuits':'🍪','chips':'🥨','instant_noodles':'🍜',
    'canned_food':'🥫','jam':'🫙','ketchup':'🍅','mayonnaise':'🫙',
    'sunflower_oil':'🫙','olive_oil':'🫒','coconut_oil':'🥥','mustard_oil':'🫙',
    'sesame_oil':'🫙','vegetable_oil':'🫙','ghee':'🧈',
    'rice_raw':'🌾','flour':'🌾','lentils':'🫘','chickpeas':'🫘',
    'pickle':'🥒','kimchi':'🥬','sauerkraut':'🥬','kombucha':'🫙','miso':'🫙',
    'fresh_juice':'🧃','coconut_water':'🥥',
}

FOOD_FACTS = [
    "🌍 About 1/3 of all food produced globally is wasted — that's 1.3 billion tonnes per year.",
    "🥶 Freezing food at -18°C stops bacterial growth almost completely.",
    "🧅 Onions and potatoes should never be stored together — onions release gases that spoil potatoes faster.",
    "🍌 Bananas ripen faster when kept together — separate them to slow ripening.",
    "🥚 Eggs last 3–5x longer in the refrigerator than at room temperature.",
    "🍎 Apples release ethylene gas — store them away from other fruits to prevent early ripening.",
    "🌡 Every 10°C rise in temperature doubles the rate of bacterial growth in food.",
    "🧄 Garlic lasts up to 6 months when stored in a cool, dry, well-ventilated place.",
    "🥩 Raw meat should always be stored on the bottom shelf of a refrigerator to prevent cross-contamination.",
    "🍞 Bread stays fresh longer in a cool, dry pantry — the fridge actually makes it stale faster.",
    "🫙 Airtight containers reduce oxygen exposure and extend shelf life by up to 50%.",
    "🥛 Milk stays fresh longer when stored on an inner shelf, not the door — door is warmest.",
    "🌿 Fresh herbs last 2–3x longer when stored upright in a glass of water like flowers.",
    "🍋 Citrus fruits last weeks at room temperature but months in the refrigerator.",
    "🥦 Broccoli and leafy greens last longer when wrapped in a damp paper towel in the fridge.",
    "💧 High humidity (>80%) dramatically accelerates mold growth on bread and cheese.",
    "🫒 Olive oil should be stored away from light and heat — it goes rancid quickly in sunlight.",
    "🍛 Cooked curries and gravies last longer if brought to a boil once a day (in no refrigerator).",
    "❄ Fish is the most perishable protein — it should be cooked within 24 hours of purchase.",
    "🥬 Spinach loses 90% of its nutrients within 3 days at room temperature.",
]

STORAGE_TIPS_DETAILED = {
    'refrigerator': {
        'icon': '🧊',
        'temp': '2–8°C',
        'tips': [
            'Set temperature to 4°C for optimal freshness',
            'Store raw meat on the bottom shelf (prevents dripping)',
            'Keep dairy products toward the back — coldest zone',
            'Do not overfill — air must circulate',
            'Store fruits and vegetables in separate crisper drawers',
        ],
        'avoid': 'Bread, bananas, tomatoes, potatoes, onions — fridge makes these worse'
    },
    'freezer': {
        'icon': '❄️',
        'temp': '-18°C or below',
        'tips': [
            'Wrap food tightly to prevent freezer burn',
            'Label everything with the date',
            'Freeze in portions so you only thaw what you need',
            'Defrost on the bottom shelf of the fridge — never at room temp',
            'Most cooked foods last 2–3 months when frozen',
        ],
        'avoid': 'Eggs in shell, soft cheeses, cucumbers, lettuce — these don\'t freeze well'
    },
    'pantry': {
        'icon': '🏠',
        'temp': '15–21°C',
        'tips': [
            'Keep away from direct sunlight and heat sources',
            'Use FIFO — First In, First Out rotation',
            'Store grains and flour in airtight containers',
            'Keep pantry dry — humidity causes mold',
            'Check regularly for signs of pests',
        ],
        'avoid': 'Meat, dairy, cooked food, and anything high-moisture'
    },
    'counter': {
        'icon': '🍽',
        'temp': 'Room temp ~20–30°C',
        'tips': [
            'Only keep foods you\'ll consume within 24–48 hours',
            'Keep away from the stove and direct sunlight',
            'Use fruit bowls with good airflow',
            'Cover cooked food to prevent contamination',
        ],
        'avoid': 'Any meat, fish, dairy, or cooked meals for more than 2 hours'
    },
    'cellar': {
        'icon': '🏚',
        'temp': '10–15°C',
        'tips': [
            'Ideal for root vegetables — potatoes, carrots, beets',
            'Good for wine storage at stable temperature',
            'Ensure adequate ventilation to prevent mold',
            'Check for moisture and dampness regularly',
        ],
        'avoid': 'Anything requiring refrigeration or freezing temperatures'
    },
    'airtight_container': {
        'icon': '📦',
        'temp': 'Depends on location',
        'tips': [
            'Remove as much air as possible before sealing',
            'Use glass containers for strong-smelling foods',
            'Silica gel packets help absorb residual moisture',
            'Clean and dry container thoroughly before storing',
            'Best for grains, nuts, dried foods, and leftovers',
        ],
        'avoid': 'Fruits that need to breathe like apples and pears'
    },
}

@app.route('/api/facts')
def get_facts():
    import random
    return jsonify({'facts': random.sample(FOOD_FACTS, min(5, len(FOOD_FACTS)))})

@app.route('/api/food_info/<food_name>')
def food_info(food_name):
    props  = FOOD_PROPS.get(food_name, {})
    emoji  = FOOD_EMOJIS.get(food_name, '🍽')
    tips_d = STORAGE_TIPS_DETAILED
    return jsonify({
        'emoji':    emoji,
        'category': props.get('category','unknown'),
        'cuisine':  props.get('cuisine','universal'),
        'perishability': props.get('perishability', 0.5),
        'moisture': props.get('moisture', 0.5),
        'protein':  props.get('protein', 0.3),
        'fat':      props.get('fat', 0.2),
        'storage_tips': tips_d,
    })
    
if __name__ == '__main__':
    app.run(debug=True)