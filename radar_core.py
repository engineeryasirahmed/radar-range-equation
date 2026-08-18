"""
radar_core.py

Pure computational core for the monostatic radar range equation.
No UI dependencies here on purpose, so it can be unit-tested and
reused from a script, a notebook, or the Streamlit UI (radar_app.py)
without dragging in any GUI/plotting framework.

Reference form (Skolnik, "Introduction to Radar Systems"):

    R_max = [ Pt * G^2 * lambda^2 * sigma / ((4*pi)**3 * Pmin * L) ] ** 0.25

    Pmin = k * T0 * B * F * (S/N)_min / integration_gain

where:
    Pt              peak transmit power                (W)
    G               antenna gain                        (linear, one-way, same Tx/Rx)
    lambda          wavelength                          (m)
    sigma           target radar cross section          (m^2)
    L               system losses (plumbing, atmos.)    (linear, >= 1)
    k               Boltzmann's constant                (J/K)
    T0              standard noise temperature          (K, conventionally 290 K)
    B               receiver (matched-filter) bandwidth (Hz)
    F               receiver noise figure                (linear, >= 1)
    (S/N)_min       required detection SNR                (linear)
    integration_gain  effective SNR improvement from      (linear, >= 1)
                      pulse integration (optional; 1 = none)

All "public" functions below accept and return SI units unless a
name says otherwise (e.g. *_db, *_ghz, *_km).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

C = 299_792_458.0          # speed of light, m/s
K_BOLTZMANN = 1.380649e-23  # J/K
T0_STANDARD = 290.0         # K, IEEE standard reference temperature


# --------------------------------------------------------------------------
# Unit helpers
# --------------------------------------------------------------------------

def db_to_linear(value_db: float) -> float:
    """Power-ratio dB -> linear (10^(dB/10))."""
    return 10.0 ** (value_db / 10.0)


def linear_to_db(value_linear: float) -> float:
    """Linear power ratio -> dB. Guards against log(0)."""
    value_linear = max(value_linear, 1e-30)
    return 10.0 * math.log10(value_linear)


def dbsm_to_sqm(value_dbsm: float) -> float:
    """RCS in dBsm (dB relative to 1 m^2) -> m^2."""
    return db_to_linear(value_dbsm)


def sqm_to_dbsm(value_sqm: float) -> float:
    return linear_to_db(value_sqm)


def watts_to_dbm(value_w: float) -> float:
    value_w = max(value_w, 1e-30)
    return 10.0 * math.log10(value_w * 1000.0)


def wavelength_m(freq_hz: float) -> float:
    """lambda = c / f"""
    if freq_hz <= 0:
        raise ValueError("frequency must be > 0 Hz")
    return C / freq_hz


# --------------------------------------------------------------------------
# Core equation
# --------------------------------------------------------------------------

@dataclass
class RadarParams:
    """All inputs to the range equation, in the units noted."""
    freq_hz: float          # carrier frequency, Hz
    pt_w: float              # peak transmit power, W
    gain_db: float           # antenna gain, dB
    rcs_sqm: float            # target RCS, m^2
    losses_db: float          # system losses, dB (>= 0)
    noise_figure_db: float    # receiver noise figure, dB
    bandwidth_hz: float       # receiver bandwidth, Hz
    snr_min_db: float         # required detection SNR, dB
    integration_gain_db: float = 0.0  # pulse-integration improvement, dB
    t0_k: float = T0_STANDARD          # reference noise temperature, K


def min_detectable_signal_w(p: RadarParams) -> float:
    """Pmin = k * T0 * B * F * (S/N)_min / integration_gain, in watts."""
    f_lin = db_to_linear(p.noise_figure_db)
    snr_lin = db_to_linear(p.snr_min_db)
    integ_lin = db_to_linear(p.integration_gain_db)
    noise_power = K_BOLTZMANN * p.t0_k * p.bandwidth_hz * f_lin
    return noise_power * snr_lin / integ_lin


def max_range_m(p: RadarParams) -> float:
    """Solve the range equation for R_max, in meters."""
    lam = wavelength_m(p.freq_hz)
    g_lin = db_to_linear(p.gain_db)
    l_lin = db_to_linear(p.losses_db)
    pmin = min_detectable_signal_w(p)

    numerator = p.pt_w * (g_lin ** 2) * (lam ** 2) * p.rcs_sqm
    denominator = ((4.0 * math.pi) ** 3) * pmin * l_lin
    if denominator <= 0:
        raise ValueError("denominator of range equation is non-positive; check inputs")
    return (numerator / denominator) ** 0.25


def snr_at_range_db(p: RadarParams, range_m: float) -> float:
    """
    SNR (dB) the radar would see for a target of the given RCS at a given
    range, holding all other RadarParams fixed. Used to draw the SNR-vs-range
    curve; snr_at_range_db(p, max_range_m(p)) should equal p.snr_min_db.
    """
    if range_m <= 0:
        raise ValueError("range must be > 0 m")
    lam = wavelength_m(p.freq_hz)
    g_lin = db_to_linear(p.gain_db)
    l_lin = db_to_linear(p.losses_db)
    f_lin = db_to_linear(p.noise_figure_db)
    integ_lin = db_to_linear(p.integration_gain_db)

    received_power = (p.pt_w * (g_lin ** 2) * (lam ** 2) * p.rcs_sqm) / (
        ((4.0 * math.pi) ** 3) * (range_m ** 4) * l_lin
    )
    noise_power = K_BOLTZMANN * p.t0_k * p.bandwidth_hz * f_lin
    snr_lin = (received_power / noise_power) * integ_lin
    return linear_to_db(snr_lin)


def summary(p: RadarParams) -> dict:
    """Convenience bundle of the derived quantities the UI displays."""
    lam = wavelength_m(p.freq_hz)
    pmin_w = min_detectable_signal_w(p)
    r_max_m = max_range_m(p)
    return {
        "wavelength_m": lam,
        "pmin_w": pmin_w,
        "pmin_dbm": watts_to_dbm(pmin_w),
        "r_max_m": r_max_m,
        "r_max_km": r_max_m / 1000.0,
        "r_max_nmi": r_max_m / 1852.0,
    }