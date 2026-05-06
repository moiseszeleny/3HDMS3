"""
Build the pickle cache for lepton_sector.

Run once from the project root (takes several minutes):
    python -m lepton_sector.build_cache

Saves all heavy SymPy results to lepton_sector/cache.pkl.
Subsequent imports of `lepton_sector` will load from the cache in
milliseconds instead of recomputing.
"""
import os
import pickle

_HERE = os.path.dirname(os.path.abspath(__file__))
_CACHE_FILE = os.path.join(_HERE, 'cache.pkl')

print("Building lepton_sector cache — this will take several minutes...")

from lepton_sector.lepton_mass_parametrization import (
    Ml_eigenvals, l1, l2, l3,
    sols_mu12_lamb, sol_mu45, sol_mu3,
    Ml_min_mls, Ml_min_mls_mu3_mu, Ml_min_mls_mu3_tau,
    Omu, Pmu, Otau, Ptau,
    subs_mul_abs, subs_abs_mul,
    mu1, mu2, mu3,
    exp_phi1, exp_phi2, exp_phi3,
    subs_phases_absolute,
    Kl, Kl_inv, Kl_mls, kl_mls_inv,
    dlij, philij,
    Mltilde, Mltilde_mls, Ml_min_mls_phi345,
)
from lepton_sector.lepton_mass_squared import (
    MlMlD, MlMlD_mls,
    U1, UMMU, UMMU_mls,
    solB, solF1, solF2,
    MM, MM2, MM2c,
    U, DaggerU,
    P, P_dagger, PMMP,
)
from lepton_sector.lepton_rotation_matrix import (
    MlMl_m, mlml_m,
    Ql_c1, Ql_dagger_c1,
    sol_c1, subs_gmutau_m,
    QQ_c1, QMQ_c1, Ml_min_mls_c1, QMQ_f,
    MlMlD_mu, MlMlD_tau,
    Ql_mu, Ql_dagger_mu,
    Ql_tau, Ql_dagger_tau,
)
from lepton_sector.lepton_yukawa_rotation import (
    yl,
    Y1W, Y2W, YSW, YW,
    QYSWQ, QY1WQ, QY2WQ,
    QYSWQ_s, QY1WQ_s, QY2WQ_s,
    subs_yl,
    Y1W_m, Y2W_m, YSW_m,
    QY1Q, QY2Q, QYSQ,
)

cache = {
    # lepton_mass_parametrization
    'Ml_eigenvals': Ml_eigenvals,
    'l1': l1, 'l2': l2, 'l3': l3,
    'sols_mu12_lamb': sols_mu12_lamb,
    'sol_mu45': sol_mu45,
    'sol_mu3': sol_mu3,
    'Ml_min_mls': Ml_min_mls,
    'Ml_min_mls_mu3_mu': Ml_min_mls_mu3_mu,
    'Ml_min_mls_mu3_tau': Ml_min_mls_mu3_tau,
    'Omu': Omu, 'Pmu': Pmu,
    'Otau': Otau, 'Ptau': Ptau,
    'subs_mul_abs': subs_mul_abs,
    'subs_abs_mul': subs_abs_mul,
    'mu1': mu1, 'mu2': mu2, 'mu3': mu3,
    'exp_phi1': exp_phi1,
    'exp_phi2': exp_phi2,
    'exp_phi3': exp_phi3,
    'subs_phases_absolute': subs_phases_absolute,
    'Kl': Kl, 'Kl_inv': Kl_inv,
    'Kl_mls': Kl_mls, 'kl_mls_inv': kl_mls_inv,
    'dlij': dlij, 'philij': philij,
    'Mltilde': Mltilde,
    'Mltilde_mls': Mltilde_mls,
    'Ml_min_mls_phi345': Ml_min_mls_phi345,
    # lepton_mass_squared
    'MlMlD': MlMlD, 'MlMlD_mls': MlMlD_mls,
    'U1': U1,
    'UMMU': UMMU, 'UMMU_mls': UMMU_mls,
    'solB': solB, 'solF1': solF1, 'solF2': solF2,
    'MM': MM, 'MM2': MM2, 'MM2c': MM2c,
    'U': U, 'DaggerU': DaggerU,
    'P': P, 'P_dagger': P_dagger, 'PMMP': PMMP,
    # lepton_rotation_matrix
    'MlMl_m': MlMl_m, 'mlml_m': mlml_m,
    'Ql_c1': Ql_c1, 'Ql_dagger_c1': Ql_dagger_c1,
    'sol_c1': sol_c1, 'subs_gmutau_m': subs_gmutau_m,
    'QQ_c1': QQ_c1, 'QMQ_c1': QMQ_c1,
    'Ml_min_mls_c1': Ml_min_mls_c1, 'QMQ_f': QMQ_f,
    'MlMlD_mu': MlMlD_mu, 'MlMlD_tau': MlMlD_tau,
    'Ql_mu': Ql_mu, 'Ql_dagger_mu': Ql_dagger_mu,
    'Ql_tau': Ql_tau, 'Ql_dagger_tau': Ql_dagger_tau,
    # lepton_yukawa_rotation
    'yl': yl,
    'Y1W': Y1W, 'Y2W': Y2W, 'YSW': YSW, 'YW': YW,
    'QYSWQ': QYSWQ, 'QY1WQ': QY1WQ, 'QY2WQ': QY2WQ,
    'QYSWQ_s': QYSWQ_s, 'QY1WQ_s': QY1WQ_s, 'QY2WQ_s': QY2WQ_s,
    'subs_yl': subs_yl,
    'Y1W_m': Y1W_m, 'Y2W_m': Y2W_m, 'YSW_m': YSW_m,
    'QY1Q': QY1Q, 'QY2Q': QY2Q, 'QYSQ': QYSQ,
}

with open(_CACHE_FILE, 'wb') as f:
    pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)

size_kb = os.path.getsize(_CACHE_FILE) / 1024
print(f"Cache saved → {_CACHE_FILE}  ({size_kb:.0f} KB)")
print("Next import of `lepton_sector` will use the cache automatically.")
