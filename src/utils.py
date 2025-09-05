import math
import pandas as pd

# Rumus Z-score
def calculate_z_score(x_anak, x_median, sd_value, direction):
    if direction == 'below':
        return (x_anak - x_median) / (x_median - sd_value)
    elif direction == 'above':
        return (x_anak - x_median) / (sd_value - x_median)
    return None

def hitung_z_score(jk, umur, berat, tinggi,
                   wfa_boys, wfa_girls,
                   lhfa_boys_0_2, lhfa_boys_2_5, lhfa_girls_0_2, lhfa_girls_2_5,
                   wfh_boys_0_2, wfh_boys_2_5, wfh_girls_0_2, wfh_girls_2_5):
    
    import math

    gender = jk.strip().lower()
    month = int(umur)
    weight = float(berat)
    height = float(tinggi)

    if gender in ['laki-laki', 'l']:
        wfa_data = wfa_boys
        lhfa_data = lhfa_boys_0_2 if month <= 24 else lhfa_boys_2_5
        wfh_data = wfh_boys_0_2 if month <= 24 else wfh_boys_2_5
        height_col = 'Length' if month <= 24 else 'Height'
    else:
        wfa_data = wfa_girls
        lhfa_data = lhfa_girls_0_2 if month <= 24 else lhfa_girls_2_5
        wfh_data = wfh_girls_0_2 if month <= 24 else wfh_girls_2_5
        height_col = 'Length' if month <= 24 else 'Height'

    # BB/U
    ref_wfa = wfa_data[wfa_data['Month'] == month]
    median_wfa = ref_wfa['SD0'].values[0]
    sd1neg_wfa = ref_wfa['SD1neg'].values[0]
    sd1pos_wfa = ref_wfa['SD1'].values[0]
    z_bbu = calculate_z_score(weight, median_wfa, sd1neg_wfa if weight < median_wfa else sd1pos_wfa,
                              'below' if weight < median_wfa else 'above')

    # TB/U
    ref_lhfa = lhfa_data[lhfa_data['Month'] == month]
    median_lhfa = ref_lhfa['SD0'].values[0]
    sd1neg_lhfa = ref_lhfa['SD1neg'].values[0]
    sd1pos_lhfa = ref_lhfa['SD1'].values[0]
    z_tbu = calculate_z_score(height, median_lhfa, sd1neg_lhfa if height < median_lhfa else sd1pos_lhfa,
                              'below' if height < median_lhfa else 'above')

    # BB/TB
    tinggi_bulat = math.floor(height * 2 + 0.5) / 2
    closest_height = min(wfh_data[height_col].unique(), key=lambda x: abs(x - tinggi_bulat))
    ref_wfh = wfh_data[wfh_data[height_col] == closest_height]
    median_wfh = ref_wfh['SD0'].values[0]
    sd1neg_wfh = ref_wfh['SD1neg'].values[0]
    sd1pos_wfh = ref_wfh['SD1'].values[0]
    z_bbtb = calculate_z_score(weight, median_wfh, sd1neg_wfh if weight < median_wfh else sd1pos_wfh,
                               'below' if weight < median_wfh else 'above')

    return z_bbu, z_tbu, z_bbtb

