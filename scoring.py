import numpy as np
import pandas as pd

def safe_div(a, b):
    try:
        if pd.isna(a) or pd.isna(b) or float(b) == 0:
            return np.nan
        return float(a) / float(b)
    except:
        return np.nan

def calculate_altman_z(wc, ta, re, ebit, mve, tl, rev):
    t1 = safe_div(wc, ta)
    t2 = safe_div(re, ta)
    t3 = safe_div(ebit, ta)
    t4 = safe_div(mve, tl)
    t5 = safe_div(rev, ta)
    if any(pd.isna(x) for x in [t1, t2, t3, t4, t5]):
        return np.nan
    return 1.2 * t1 + 1.4 * t2 + 3.3 * t3 + 0.6 * t4 + 0.999 * t5

def calculate_piotroski_f(c, p):
    roa_c, roa_p = safe_div(c.get('NI'), c.get('TA')), safe_div(p.get('NI'), p.get('TA'))
    lev_c, lev_p = safe_div(c.get('LTD'), c.get('TA')), safe_div(p.get('LTD'), p.get('TA'))
    cr_c, cr_p = safe_div(c.get('CA'), c.get('CL')), safe_div(p.get('CA'), p.get('CL'))
    gm_c, gm_p = safe_div(c.get('GP'), c.get('REV')), safe_div(p.get('GP'), p.get('REV'))
    at_c, at_p = safe_div(c.get('REV'), c.get('TA')), safe_div(p.get('REV'), p.get('TA'))
    
    tests = {
        'F1_ROA': 1.0 if (pd.notna(roa_c) and roa_c > 0) else (0.0 if pd.notna(roa_c) else np.nan),
        'F2_CFO': 1.0 if (pd.notna(c.get('CFO')) and c.get('CFO') > 0) else (0.0 if pd.notna(c.get('CFO')) else np.nan),
        'F3_dROA': 1.0 if (pd.notna(roa_c) and pd.notna(roa_p) and roa_c > roa_p) else (0.0 if (pd.notna(roa_c) and pd.notna(roa_p)) else np.nan),
        'F4_ACCR': 1.0 if (pd.notna(c.get('CFO')) and pd.notna(c.get('NI')) and c.get('CFO') > c.get('NI')) else (0.0 if (pd.notna(c.get('CFO')) and pd.notna(c.get('NI'))) else np.nan),
        'F5_dLEV': 1.0 if (pd.notna(lev_c) and pd.notna(lev_p) and lev_c < lev_p) else (0.0 if (pd.notna(lev_c) and pd.notna(lev_p)) else np.nan),
        'F6_dCR': 1.0 if (pd.notna(cr_c) and pd.notna(cr_p) and cr_c > cr_p) else (0.0 if (pd.notna(cr_c) and pd.notna(cr_p)) else np.nan),
        'F7_DIL': 1.0 if (pd.notna(c.get('SHARES')) and pd.notna(p.get('SHARES')) and c.get('SHARES') <= p.get('SHARES') * 1.005) else (0.0 if (pd.notna(c.get('SHARES')) and pd.notna(p.get('SHARES'))) else np.nan),
        'F8_dGM': 1.0 if (pd.notna(gm_c) and pd.notna(gm_p) and gm_c > gm_p) else (0.0 if (pd.notna(gm_c) and pd.notna(gm_p)) else np.nan),
        'F9_dAT': 1.0 if (pd.notna(at_c) and pd.notna(at_p) and at_c > at_p) else (0.0 if (pd.notna(at_c) and pd.notna(at_p)) else np.nan),
    }
    s_vals = [v for v in tests.values() if pd.notna(v)]
    tests['F_Score'] = sum(s_vals) if len(s_vals) >= 7 else np.nan
    return tests

def calculate_beneish_m(c, p):
    comp = {}
    comp['DSRI'] = safe_div(safe_div(c.get('REC'), c.get('REV')), safe_div(p.get('REC'), p.get('REV')))
    comp['GMI'] = safe_div(safe_div(p.get('GP'), p.get('REV')), safe_div(c.get('GP'), c.get('REV')))
    comp['AQI'] = safe_div(1 - safe_div(c.get('CA') + c.get('PPE'), c.get('TA')), 1 - safe_div(p.get('CA') + p.get('PPE'), p.get('TA')))
    comp['SGI'] = safe_div(c.get('REV'), p.get('REV'))
    comp['DEPI'] = safe_div(safe_div(p.get('DEP'), p.get('DEP') + p.get('PPE')), safe_div(c.get('DEP'), c.get('DEP') + c.get('PPE')))
    comp['SGAI'] = safe_div(safe_div(c.get('SGA'), c.get('REV')), safe_div(p.get('SGA'), p.get('REV')))
    comp['LVGI'] = safe_div(safe_div(c.get('CL') + c.get('LTD'), c.get('TA')), safe_div(p.get('CL') + p.get('LTD'), p.get('TA')))
    comp['TATA'] = safe_div(c.get('NICO') - c.get('CFO'), c.get('TA'))
    
    v = pd.Series(comp).fillna({'TATA': 0.0}).fillna(1.0)
    comp['M_Score'] = -4.84 + 0.920*v['DSRI'] + 0.528*v['GMI'] + 0.404*v['AQI'] + 0.892*v['SGI'] + 0.115*v['DEPI'] - 0.172*v['SGAI'] + 4.679*v['TATA'] - 0.327*v['LVGI']
    return comp
