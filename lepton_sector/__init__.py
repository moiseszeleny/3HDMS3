import os as _os
import pickle as _pickle
from sympy import S as _S, trace as _trace, Matrix as _Matrix, exp as _exp, I as _I

_CACHE_FILE = _os.path.join(_os.path.dirname(__file__), 'cache.pkl')


def xi(M):
    return _S(1)/2 * (_trace(M*M) - _trace(M)**2)


if _os.path.exists(_CACHE_FILE):
    # Fast path: load pre-computed results from cache (milliseconds)
    with open(_CACHE_FILE, 'rb') as _f:
        _c = _pickle.load(_f)

    from .lepton_symbols import (
        mul, Ml, Ml_min, me, mmu, mtau, phil,
        gmutau, c1, phi, g, Cmutau, Ccc, fmutau, m_mu_tau, m_tau_mu,
    )

    # lepton_mass_parametrization
    Ml_min_mls     = _c['Ml_min_mls']
    sols_mu12_lamb = _c['sols_mu12_lamb']
    sol_mu3        = _c['sol_mu3']
    sol_mu45       = _c['sol_mu45']
    Kl             = _c['Kl']
    Kl_inv         = _c['Kl_inv']
    subs_mul_abs   = _c['subs_mul_abs']
    subs_abs_mul   = _c['subs_abs_mul']
    exp_phi1       = _c['exp_phi1']
    exp_phi2       = _c['exp_phi2']
    exp_phi3       = _c['exp_phi3']
    Mltilde        = _c['Mltilde']
    Mltilde_mls    = _c['Mltilde_mls']

    # lepton_rotation_matrix
    Ql_c1          = _c['Ql_c1']
    Ql_dagger_c1   = _c['Ql_dagger_c1']
    sol_c1         = _c['sol_c1']
    subs_gmutau_m  = _c['subs_gmutau_m']
    MlMl_m         = _c['MlMl_m']
    Ml_min_mls_c1  = _c['Ml_min_mls_c1']
    Ql_mu          = _c['Ql_mu']
    Ql_dagger_mu   = _c['Ql_dagger_mu']
    MlMlD_mu       = _c['MlMlD_mu']
    Ql_tau         = _c['Ql_tau']
    Ql_dagger_tau  = _c['Ql_dagger_tau']
    MlMlD_tau      = _c['MlMlD_tau']

    # lepton_yukawa_rotation
    yl             = _c['yl']
    Y1W            = _c['Y1W']
    Y2W            = _c['Y2W']
    YSW            = _c['YSW']
    YW             = _c['YW']
    subs_yl        = _c['subs_yl']
    Y1W_m          = _c['Y1W_m']
    Y2W_m          = _c['Y2W_m']
    YSW_m          = _c['YSW_m']
    QY1Q           = _c['QY1Q']
    QY2Q           = _c['QY2Q']
    QYSQ           = _c['QYSQ']
    QYSWQ_s        = _c['QYSWQ_s']
    QY1WQ_s        = _c['QY1WQ_s']
    QY2WQ_s        = _c['QY2WQ_s']

    del _c

    # simplify_matrix2 is a closure over SymPy symbols — cannot be pickled.
    # Re-create it here using the symbols just imported from lepton_symbols.
    def simplify_matrix2(matrix):
        lista = []
        for i in range(3):
            row = []
            for j in range(3):
                row.append(
                    matrix[i, j]
                    .subs(gmutau**2, g.subs(Cmutau, Cmutau.factor()).subs(Ccc, c1*_exp(_I*phi)))
                    .subs(mmu - mtau, m_mu_tau).simplify()
                    .subs(m_mu_tau, mmu - mtau).simplify()
                    .subs(fmutau, fmutau.factor())
                    .subs(mmu - mtau, -m_tau_mu).simplify()
                    .subs(fmutau, fmutau.factor())
                    .subs(mmu - mtau, -m_tau_mu).simplify()
                    .subs(m_tau_mu, mtau - mmu).subs(sol_c1).factor()
                    .subs(fmutau, fmutau.factor())
                    .subs(mmu - mtau, -m_tau_mu).simplify()
                    .subs(m_tau_mu, mtau - mmu).subs(sol_c1).simplify()
                )
            lista.append(row)
        return _Matrix(lista)

else:
    # Slow path: compute everything from scratch (several minutes)
    from .lepton_symbols import (
        mul, Ml, Ml_min, me, mmu, mtau, phil,
        gmutau, c1, phi, g, Cmutau, fmutau, m_mu_tau, m_tau_mu,
    )
    from .lepton_mass_parametrization import (
        Ml_min_mls, sols_mu12_lamb, sol_mu3, sol_mu45,
        Kl, Kl_inv, subs_mul_abs, subs_abs_mul,
        exp_phi1, exp_phi2, exp_phi3,
        Mltilde, Mltilde_mls,
    )
    from .lepton_rotation_matrix import (
        Ql_c1, Ql_dagger_c1, sol_c1, subs_gmutau_m,
        MlMl_m, Ml_min_mls_c1,
        Ql_mu, Ql_dagger_mu, MlMlD_mu,
        Ql_tau, Ql_dagger_tau, MlMlD_tau,
    )
    from .lepton_yukawa_rotation import (
        yl, Y1W, Y2W, YSW, YW,
        subs_yl, Y1W_m, Y2W_m, YSW_m,
        QY1Q, QY2Q, QYSQ,
        QYSWQ_s, QY1WQ_s, QY2WQ_s,
        simplify_matrix2,
    )
