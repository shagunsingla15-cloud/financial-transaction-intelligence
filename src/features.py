import numpy as np
import pandas as pd

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

def add_row_features(df):
    df = df.copy()
    ts = df['trans_date_trans_time']
    dob = pd.to_datetime(df['dob'])
    dow = ts.dt.dayofweek

    df['hour'] = ts.dt.hour
    df['day_sin'] = np.sin(2*np.pi*dow/7)
    df['day_cos'] = np.cos(2*np.pi*dow/7)
    df['is_weekend'] = (dow >= 5).astype(int)
    df['month_sin'] = np.sin(2*np.pi*ts.dt.month/12)
    df['month_cos'] = np.cos(2*np.pi*ts.dt.month/12)

    before_birthday = (ts.dt.month < dob.dt.month) | (
        (ts.dt.month == dob.dt.month) & (ts.dt.day < dob.dt.day))
    df['age_at_transaction'] = ts.dt.year - dob.dt.year - before_birthday.astype(int)

    df['amt_log'] = np.log1p(df['amt'])
    df['city_pop_log'] = np.log1p(df['city_pop'])
    df['customer_merchant_distance'] = haversine(df['lat'], df['long'],
                                                 df['merch_lat'], df['merch_long'])
    df['gender'] = (df['gender'] == 'M').astype(int)

    h = df['hour']
    df['time_slot'] = np.select(
        [h.between(5, 8), h.between(9, 16), h.between(17, 21)],
        ['Early_Morning', 'Daytime', 'Evening'], default='Night')
    return df
