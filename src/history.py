import numpy as np
import pandas as pd

def time_slot(h):
    if 5 <= h <= 8: return 'Early_Morning'
    if 9 <= h <= 16: return 'Daytime'
    if 17 <= h <= 21: return 'Evening'
    return 'Night'

def history_features(ts, amt, past):
    """ts: time of the new transaction. amt: its amount.
    past: DataFrame (columns trans_date_trans_time, amt) holding ONLY this card's earlier transactions."""
    out = {'secs_since_last_txn': np.nan, 'amt_vs_card_mean': np.nan,
           'txn_count_1h': 0.0, 'txn_count_24h': 0.0, 'card_same_slot_share': np.nan}
    if len(past) == 0:                      # first transaction of the card
        return out
    t = past['trans_date_trans_time']
    out['secs_since_last_txn'] = (ts - t.max()).total_seconds()
    out['amt_vs_card_mean'] = amt / past['amt'].mean()
    out['txn_count_1h'] = float((t >= ts - pd.Timedelta(hours=1)).sum())
    out['txn_count_24h'] = float((t >= ts - pd.Timedelta(hours=24)).sum())
    out['card_same_slot_share'] = float((t.dt.hour.map(time_slot) == time_slot(ts.hour)).mean())
    return out
