"""
radar_app.py

Interactive Streamlit UI for the monostatic radar range equation.
Every physical input is exposed as a control in the sidebar; outputs
(wavelength, minimum detectable signal, R_max) and an SNR-vs-range
curve update live as you move any control.

Run with:
    pip install streamlit numpy matplotlib
    streamlit run radar_app.py

All computation lives in radar_core.py (kept UI-free and unit-tested);
this file is presentation only.
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from radar_core import (
    RadarParams,
    max_range_m,
    snr_at_range_db,
    summary,
    T0_STANDARD,
)

st.set_page_config(page_title="Radar Range Equation", layout="wide")

st.title("Radar Range Equation Explorer")
st.caption(
    "Monostatic radar range equation: "
    r"$R_{max} = \left[\dfrac{P_t G^2 \lambda^2 \sigma}{(4\pi)^3 P_{min} L}\right]^{1/4}$"
    "  —  every variable on the left is live."
)

# --------------------------------------------------------------------------
# Sidebar controls — every equation variable is user-controllable
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Transmitter / Antenna")
    freq_ghz = st.slider("Frequency (GHz)", min_value=1.0, max_value=18.0,
                          value=9.4, step=0.1,
                          help="X-band spans roughly 8-12 GHz; default 9.4 GHz sits in the 8-10 GHz range.")
    pt_kw = st.slider("Peak transmit power Pt (kW)", min_value=0.1, max_value=2000.0,
                       value=100.0, step=0.1)
    gain_db = st.slider("Antenna gain G (dB)", min_value=10.0, max_value=50.0,
                         value=35.0, step=0.5)

    st.header("Target")
    rcs_input_mode = st.radio("RCS input as", ["m²", "dBsm"], horizontal=True)
    if rcs_input_mode == "m²":
        rcs_sqm = st.slider("Target RCS σ (m²)", min_value=0.001, max_value=100.0,
                             value=1.0, step=0.001, format="%.3f")
    else:
        rcs_dbsm = st.slider("Target RCS σ (dBsm)", min_value=-30.0, max_value=20.0,
                              value=0.0, step=0.5)
        rcs_sqm = 10 ** (rcs_dbsm / 10.0)
    st.caption(f"σ = {rcs_sqm:.4g} m²  ({10*np.log10(rcs_sqm):.1f} dBsm)")

    st.header("Receiver")
    bandwidth_mhz = st.slider("Bandwidth B (MHz)", min_value=0.001, max_value=20.0,
                               value=1.0, step=0.001, format="%.3f")
    noise_figure_db = st.slider("Noise figure F (dB)", min_value=0.0, max_value=15.0,
                                 value=3.0, step=0.1)
    t0_k = st.slider("Reference noise temperature T0 (K)", min_value=200.0, max_value=400.0,
                      value=T0_STANDARD, step=1.0)

    st.header("Detection criterion")
    snr_min_db = st.slider("Required detection SNR (dB)", min_value=0.0, max_value=30.0,
                            value=13.0, step=0.5,
                            help="Single-look threshold; ~13 dB is a common Pd=0.9, Pfa=1e-6 rule of thumb.")
    integration_gain_db = st.slider("Pulse-integration gain (dB)", min_value=0.0, max_value=20.0,
                                     value=0.0, step=0.5,
                                     help="Optional SNR improvement from integrating N pulses; 0 = single pulse.")

    st.header("Losses")
    losses_db = st.slider("System losses L (dB)", min_value=0.0, max_value=20.0,
                           value=6.0, step=0.5,
                           help="Plumbing, atmospheric, beam-shape, processing losses lumped together.")

# --------------------------------------------------------------------------
# Compute
# --------------------------------------------------------------------------
params = RadarParams(
    freq_hz=freq_ghz * 1e9,
    pt_w=pt_kw * 1e3,
    gain_db=gain_db,
    rcs_sqm=rcs_sqm,
    losses_db=losses_db,
    noise_figure_db=noise_figure_db,
    bandwidth_hz=bandwidth_mhz * 1e6,
    snr_min_db=snr_min_db,
    integration_gain_db=integration_gain_db,
    t0_k=t0_k,
)

s = summary(params)
r_max_km = s["r_max_km"]

# --------------------------------------------------------------------------
# Output metrics
# --------------------------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Wavelength λ", f"{s['wavelength_m']*100:.2f} cm")
col2.metric("Min. detectable signal Pmin", f"{s['pmin_dbm']:.1f} dBm")
col3.metric("Max detection range", f"{r_max_km:.1f} km")
col4.metric("Max detection range", f"{s['r_max_nmi']:.1f} nmi")

# --------------------------------------------------------------------------
# SNR vs Range plot
# --------------------------------------------------------------------------
r_axis_km = np.linspace(max(0.5, r_max_km * 0.05), r_max_km * 2.5, 500)
snr_curve_db = [snr_at_range_db(params, r * 1000.0) for r in r_axis_km]

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(r_axis_km, snr_curve_db, color="#2563eb", linewidth=2, label="SNR(R)")
ax.axhline(snr_min_db, color="#dc2626", linestyle="--", linewidth=1.5,
           label=f"Detection threshold ({snr_min_db:.1f} dB)")
ax.axvline(r_max_km, color="#16a34a", linestyle=":", linewidth=1.5,
           label=f"R_max = {r_max_km:.1f} km")
ax.scatter([r_max_km], [snr_min_db], color="#16a34a", zorder=5)

ax.set_xlabel("Range (km)")
ax.set_ylabel("SNR (dB)")
ax.set_title("Received SNR vs. Range (R⁻⁴ falloff)")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right")

st.pyplot(fig)

with st.expander("Show raw parameters passed to the equation"):
    st.json({
        "freq_hz": params.freq_hz,
        "pt_w": params.pt_w,
        "gain_db": params.gain_db,
        "rcs_sqm": params.rcs_sqm,
        "losses_db": params.losses_db,
        "noise_figure_db": params.noise_figure_db,
        "bandwidth_hz": params.bandwidth_hz,
        "snr_min_db": params.snr_min_db,
        "integration_gain_db": params.integration_gain_db,
        "t0_k": params.t0_k,
        "pmin_w": s["pmin_w"],
    })

st.caption(
    "Core equation and unit conversions live in radar_core.py, independent of this UI — "
    "see that file's docstring for the exact formulas and sign conventions."
)