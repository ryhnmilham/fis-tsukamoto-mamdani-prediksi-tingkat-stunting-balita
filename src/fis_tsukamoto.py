import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

# ---------- STEP 1: Fungsi Membership Input ----------

def fuzzifikasi_bbu(z):
    return {
        'SangatKurang': max(0, min(1, 
            1 if z <= -4 else 
            (-1.5 - z) / (2.5) if -4 < z <= -1.5 else 0
        )),
        'Normal': max(0, min(1,
            (z + 2.7) / 2.1 if -2.7 < z <= -0.6 else
            (1.4 - z) / 2.0 if -0.6 < z < 1.4 else 0
        )),
        'Berlebih': max(0, min(1,
            (z - 0.3) / 1.7 if 0.3 < z < 2 else
            1 if z >= 2 else 0
        )),
    }

def fuzzifikasi_tbu(z):
    return {
        'SangatPendek': max(0, min(1, 
            1 if z <= -4 else 
            (-2.2 - z) / (1.8) if -4 < z <= -2.2 else 0
        )),
        'Pendek': max(0, min(1,
            (z + 3.8) / 1.6 if -3.8 < z <= -2.2 else
            (-1.2 - z) / 1.0 if -2.2 < z <= -1.2 else 0
        )),
        'Normal': max(0, min(1,
            (z + 2.2) / 2.7 if -2.2 < z <= 0.5 else
            (3.3 - z) / 2.8 if 0.5 < z < 3.3 else 0
        )),
        'Tinggi': max(0, min(1,
            (z - 2.7) / 1.3 if 2.7 < z < 4 else
            1 if z >= 4 else 0
        )),
    }


def fuzzifikasi_bbtb(z):
    return {
        'GiziBuruk': max(0, min(1, 
            1 if z <= -4 else 
            (-2.3 - z) / (1.8) if -4 < z <= -2.3 else 0
        )),

        'GiziKurang': max(0, min(1,
            (z + 3.5) / 1.0 if -3.5 < z <= -2.5 else
            (-1.3 - z) / 1.2 if -2.5 < z <= -1.3 else 0
        )),

        'GiziBaik': max(0, min(1,
            (z + 2.5) / 2.0 if -2.5 < z <= -0.5 else
            (1.7 - z) / 2.2 if -0.5 < z <= 1.7 else 0
        )),

        'GiziLebih': max(0, min(1,
            (z - 1) / 2 if 1 < z < 3 else
            1 if z >= 3 else 0
        )),
    }

# ---------- Fungsi Klasifikasi Aktual TB/U ----------
def klasifikasi_aktual_tb_u(z):
    if z <= -3:
        return "Sangat Tinggi"
    elif -3 < z <= -2:
        return "Tinggi"
    else:
        return "Rendah"

# ---------- STEP 2: Rule Base ----------
rule_base = [
    {'bbu': 'SangatKurang', 'tbu': 'SangatPendek', 'bbtb': 'GiziBuruk',  'output': 'Sangat Tinggi'},
    {'bbu': 'SangatKurang', 'tbu': 'SangatPendek', 'bbtb': 'GiziKurang', 'output': 'Sangat Tinggi'},
    {'bbu': 'SangatKurang', 'tbu': 'SangatPendek', 'bbtb': 'GiziBaik',   'output': 'Sangat Tinggi'},
    {'bbu': 'SangatKurang', 'tbu': 'SangatPendek', 'bbtb': 'GiziLebih',  'output': 'Sangat Tinggi'},
    
    {'bbu': 'SangatKurang', 'tbu': 'Normal',       'bbtb': 'GiziBuruk',  'output': 'Rendah'},
    {'bbu': 'SangatKurang', 'tbu': 'Normal',       'bbtb': 'GiziKurang', 'output': 'Rendah'},
    {'bbu': 'SangatKurang', 'tbu': 'Normal',       'bbtb': 'GiziBaik',   'output': 'Rendah'},
    {'bbu': 'SangatKurang', 'tbu': 'Normal',       'bbtb': 'GiziLebih',  'output': 'Rendah'},
    
    {'bbu': 'SangatKurang', 'tbu': 'Tinggi',       'bbtb': 'GiziBuruk',  'output': 'Rendah'},
    {'bbu': 'SangatKurang', 'tbu': 'Tinggi',       'bbtb': 'GiziKurang', 'output': 'Rendah'},
    {'bbu': 'SangatKurang', 'tbu': 'Tinggi',       'bbtb': 'GiziBaik',   'output': 'Rendah'},
    {'bbu': 'SangatKurang', 'tbu': 'Tinggi',       'bbtb': 'GiziLebih',  'output': 'Rendah'},
    
    {'bbu': 'SangatKurang', 'tbu': 'Pendek',       'bbtb': 'GiziBuruk',  'output': 'Sangat Tinggi'},
    {'bbu': 'SangatKurang', 'tbu': 'Pendek',       'bbtb': 'GiziKurang', 'output': 'Sangat Tinggi'},
    {'bbu': 'SangatKurang', 'tbu': 'Pendek',       'bbtb': 'GiziBaik',   'output': 'Tinggi'},
    {'bbu': 'SangatKurang', 'tbu': 'Pendek',       'bbtb': 'GiziLebih',  'output': 'Tinggi'},
    
    {'bbu': 'Normal',       'tbu': 'SangatPendek', 'bbtb': 'GiziBuruk',  'output': 'Sangat Tinggi'},
    {'bbu': 'Normal',       'tbu': 'SangatPendek', 'bbtb': 'GiziKurang', 'output': 'Sangat Tinggi'},
    {'bbu': 'Normal',       'tbu': 'SangatPendek', 'bbtb': 'GiziBaik',   'output': 'Sangat Tinggi'},
    {'bbu': 'Normal',       'tbu': 'SangatPendek', 'bbtb': 'GiziLebih',  'output': 'Sangat Tinggi'},
    
    {'bbu': 'Normal',       'tbu': 'Normal',       'bbtb': 'GiziBuruk',  'output': 'Rendah'},
    {'bbu': 'Normal',       'tbu': 'Normal',       'bbtb': 'GiziKurang', 'output': 'Rendah'},
    {'bbu': 'Normal',       'tbu': 'Normal',       'bbtb': 'GiziBaik',   'output': 'Rendah'},
    {'bbu': 'Normal',       'tbu': 'Normal',       'bbtb': 'GiziLebih',  'output': 'Rendah'},
    
    {'bbu': 'Normal',       'tbu': 'Tinggi',       'bbtb': 'GiziBuruk',  'output': 'Rendah'},
    {'bbu': 'Normal',       'tbu': 'Tinggi',       'bbtb': 'GiziKurang', 'output': 'Rendah'},
    {'bbu': 'Normal',       'tbu': 'Tinggi',       'bbtb': 'GiziBaik',   'output': 'Rendah'},
    {'bbu': 'Normal',       'tbu': 'Tinggi',       'bbtb': 'GiziLebih',  'output': 'Rendah'},
    
    {'bbu': 'Normal',       'tbu': 'Pendek',       'bbtb': 'GiziBuruk',  'output': 'Tinggi'},
    {'bbu': 'Normal',       'tbu': 'Pendek',       'bbtb': 'GiziKurang', 'output': 'Tinggi'},
    {'bbu': 'Normal',       'tbu': 'Pendek',       'bbtb': 'GiziBaik',   'output': 'Rendah'},
    {'bbu': 'Normal',       'tbu': 'Pendek',       'bbtb': 'GiziLebih',  'output': 'Tinggi'},
    
    {'bbu': 'Berlebih',     'tbu': 'SangatPendek', 'bbtb': 'GiziBuruk',  'output': 'Sangat Tinggi'},
    {'bbu': 'Berlebih',     'tbu': 'SangatPendek', 'bbtb': 'GiziKurang', 'output': 'Sangat Tinggi'},
    {'bbu': 'Berlebih',     'tbu': 'SangatPendek', 'bbtb': 'GiziBaik',   'output': 'Sangat Tinggi'},
    
    {'bbu': 'Berlebih',     'tbu': 'Normal',       'bbtb': 'GiziBuruk',  'output': 'Rendah'},
    {'bbu': 'Berlebih',     'tbu': 'Normal',       'bbtb': 'GiziKurang', 'output': 'Rendah'},
    {'bbu': 'Berlebih',     'tbu': 'Normal',       'bbtb': 'GiziBaik',   'output': 'Rendah'},
    {'bbu': 'Berlebih',     'tbu': 'Normal',       'bbtb': 'GiziLebih',  'output': 'Rendah'},
    
    {'bbu': 'Berlebih',     'tbu': 'Tinggi',       'bbtb': 'GiziBuruk',  'output': 'Rendah'},
    {'bbu': 'Berlebih',     'tbu': 'Tinggi',       'bbtb': 'GiziKurang', 'output': 'Rendah'},
    {'bbu': 'Berlebih',     'tbu': 'Tinggi',       'bbtb': 'GiziBaik',   'output': 'Rendah'},
    {'bbu': 'Berlebih',     'tbu': 'Tinggi',       'bbtb': 'GiziLebih',  'output': 'Rendah'},
    
    {'bbu': 'Berlebih',     'tbu': 'Pendek',       'bbtb': 'GiziBuruk',  'output': 'Sangat Tinggi'},
    {'bbu': 'Berlebih',     'tbu': 'Pendek',       'bbtb': 'GiziKurang', 'output': 'Sangat Tinggi'},
    {'bbu': 'Berlebih',     'tbu': 'Pendek',       'bbtb': 'GiziBaik',   'output': 'Tinggi'},
    {'bbu': 'Berlebih',     'tbu': 'Pendek',       'bbtb': 'GiziLebih',  'output': 'Rendah'},
]


# ---------- STEP 3: Fungsi Invers Output ----------
def invers_output(alpha, kategori):
    if kategori == 'Sangat Tinggi':
        return -2.2 - alpha * (1.8)
    elif kategori == 'Tinggi':
        x1 = -3.8 + alpha * (1.6)
        x2 = -1.2 - alpha * (1.0)
        return (x1 + x2) / 2
    elif kategori == 'Rendah':
        x1 = -2.2 + alpha * (2.7)
        x2 = 3.3 - alpha * (2.8)
        return (x1 + x2) / 2
    return 0

# ---------- STEP 4-7: Proses FIS Tsukamoto ----------
def tsukamoto_fis(z_bbu, z_tbu, z_bbtb):
    # Step 1: Fuzzifikasi input
    fuzz_bbu = fuzzifikasi_bbu(z_bbu)
    fuzz_tbu = fuzzifikasi_tbu(z_tbu)
    fuzz_bbtb = fuzzifikasi_bbtb(z_bbtb)

    firing_rules = []

    # Step 2: Evaluasi setiap rule
    for rule in rule_base:
        alpha = min(
            fuzz_bbu.get(rule['bbu'], 0),
            fuzz_tbu.get(rule['tbu'], 0),
            fuzz_bbtb.get(rule['bbtb'], 0)
        )
        if alpha > 0:
            x = invers_output(alpha, rule['output'])
            firing_rules.append({'alpha': alpha, 'x': x, 'kategori': rule['output']})

    # Step 3: Defuzzifikasi (Weighted Average)
    if not firing_rules:
        return None, {}, "Tidak ada rule yang aktif"

    z_defuzz = sum(r['alpha'] * r['x'] for r in firing_rules) / sum(r['alpha'] for r in firing_rules)

    # Step 4: Kategorisasi dari hasil defuzzifikasi
    kategori_final = get_membership_output(z_defuzz)
    kategori_output = max(kategori_final, key=kategori_final.get)

    return z_defuzz, kategori_final, kategori_output

# ---------- STEP 6: Fungsi Membership Output untuk klasifikasi ----------
def get_membership_output(z):
    if z <= -4:
        sangat_tinggi = 1
    elif -4 < z <= -2.2:
        sangat_tinggi = (-2.2 - z) / 1.8
    else:
        sangat_tinggi = 0

    if z <= -3.8 or z >= -1.2:
        tinggi = 0
    elif -3.8 < z <= -2.2:
        tinggi = (z + 3.8) / 1.6
    elif -2.2 < z <= -1.2:
        tinggi = (-1.2 - z) / 1.0
    else:
        tinggi = 0

    if z <= -2.2 or z >= 3.3:
        rendah = 0
    elif -2.2 < z <= 0.5:
        rendah = (z + 2.2) / 2.7
    elif 0.5 < z <= 3.3:
        rendah = (3.3 - z) / 2.8
    else:
        rendah = 0

    return {'Sangat Tinggi': sangat_tinggi, 'Tinggi': tinggi, 'Rendah': rendah}
