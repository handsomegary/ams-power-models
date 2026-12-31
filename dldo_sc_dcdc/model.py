"""Behavioral models: digital LDO (DLDO) and 2:1 series-parallel SC DC-DC converter.

All default values are typical *estimates* for a ~28 nm process, not measured
data and not taken from a specific paper.

DLDO
----
* N identical PMOS power switches.  Each "on" unit is modelled either as
  - 'resistive': conductance Gu in triode, I = Gu*(Vin-Vout)  (default), or
  - 'current'  : ideal current Iu (saturation), I = Iu.
* Output node: capacitor Cout, load current Iload(t).
* Clocked controller at Fclk.  At each rising edge the comparator samples Vout
  (plus optional offset / noise) and the controller updates the number of on
  units n for the next clock period:
  - '1bit'     : bidirectional shift register, n += +1 if Vout<Vref else -1
  - 'multibit' : flash ADC with LSB = adc_lsb and 2^adc_bits levels,
                 n += kgain * code   (proportional step, still integral loop)
* Between edges n is constant, so the ODE is solved exactly (exponential for
  the resistive model, linear ramp for the current model).

SC converter (2:1 series-parallel, one flying cap)
--------------------------------------------------
* Phase 1: Vin - S1 - Cfly - S2 - Vout (series), phase 2: Cfly || Vout via S3,S4.
* Each switch resistance Rsw, 50 % duty.  Exact piecewise-linear simulation
  with a matrix exponential (no scipy, own expm).
* Textbook results (Seeman & Sanders): R_SSL = 1/(4 Cfly fsw), R_FSL = 2 Rsw,
  and for this topology the exact result with Cout -> inf
  R_out = 1 / (4 Cfly fsw tanh(1/(4 fsw tau))), tau = 2 Rsw Cfly.
"""
import numpy as np

# ---------------------------------------------------------------- DLDO ----

DLDO_DEFAULTS = dict(
    vin=1.0,          # V, supply (estimate)
    vref=0.9,         # V, target output (estimate)
    n_units=64,       # PMOS units (estimate)
    gu=1.0e-3,        # S per unit -> 100 uA at 100 mV dropout (estimate)
    iu=1.0e-4,        # A per unit for the 'current' model (estimate)
    cout=1.0e-9,      # F, on-chip decap (estimate)
    fclk=500e6,       # Hz, controller clock (estimate)
    unit_model='resistive',
    controller='1bit',
    adc_bits=3,       # multibit controller resolution (estimate)
    adc_lsb=5e-3,     # V per ADC LSB (estimate)
    kgain=2,          # units per ADC LSB per cycle (estimate)
    cmp_offset=0.0,   # V
    cmp_noise=0.0,    # V rms, input-referred comparator noise
    delay_cycles=0,   # extra loop latency in clock cycles
    e_fixed=150e-15,  # J per clock cycle: comparator + clock + SR (estimate)
    c_gate_unit=5e-15,  # F gate cap per PMOS unit, charged on each toggle (estimate)
)


def dldo_params(**kw):
    p = dict(DLDO_DEFAULTS)
    for k in kw:
        if k not in p:
            raise KeyError(k)
    p.update(kw)
    return p


def _advance(v0, n, iload, dt, p):
    """Exact solution of Cout dV/dt = I_array(n, V) - Iload over dt."""
    c = p['cout']
    if p['unit_model'] == 'current':
        return v0 + (n * p['iu'] - iload) * dt / c
    g = n * p['gu']
    if g <= 0:
        return v0 - iload * dt / c
    vss = p['vin'] - iload / g
    tau = c / g
    return vss + (v0 - vss) * np.exp(-dt / tau)


def simulate_dldo(iload_fn, n_cycles, p=None, v0=None, n0=None, nsub=8, seed=0):
    """Cycle-by-cycle DLDO simulation.

    iload_fn(t) -> load current (A); evaluated once per sub-step (piecewise
    constant).  Returns dict with time grid t (sub-steps), v, n per cycle, the
    comparator samples, and energy bookkeeping.
    """
    p = dldo_params() if p is None else p
    rng = np.random.default_rng(seed)
    T = 1.0 / p['fclk']
    dt = T / nsub
    v = p['vref'] if v0 is None else v0
    if n0 is None:
        i0 = iload_fn(0.0)
        if p['unit_model'] == 'current':
            n0 = int(round(i0 / p['iu']))
        else:
            n0 = int(round(i0 / (p['gu'] * (p['vin'] - p['vref']))))
    n = int(n0)
    nmax = p['n_units']
    pipe = [n] * (p['delay_cycles'] + 1)   # applied n is delayed
    t_out = np.empty(n_cycles * nsub + 1)
    v_out = np.empty(n_cycles * nsub + 1)
    n_hist = np.empty(n_cycles, dtype=int)
    vs_hist = np.empty(n_cycles)
    t_out[0], v_out[0] = 0.0, v
    toggles = 0
    q_in = 0.0      # charge drawn from Vin by the array
    q_load = 0.0
    nlev = 2 ** p['adc_bits']
    idx = 1
    for k in range(n_cycles):
        t0 = k * T
        # ---- clock edge: sample and decide
        vs = v + p['cmp_offset'] + (p['cmp_noise'] * rng.standard_normal() if p['cmp_noise'] > 0 else 0.0)
        vs_hist[k] = vs
        err = p['vref'] - vs
        if p['controller'] == '1bit':
            step = 1 if err > 0 else -1
        elif p['controller'] == 'multibit':
            code = int(np.floor(err / p['adc_lsb'] + 0.5))
            code = max(-nlev // 2, min(nlev // 2 - 1, code))
            step = p['kgain'] * code
        else:
            raise ValueError(p['controller'])
        n_new = max(0, min(nmax, pipe[-1] + step))
        pipe = [n_new] + pipe[:-1] if p['delay_cycles'] > 0 else [n_new]
        n_applied = pipe[-1]
        toggles += abs(n_applied - n)
        n = n_applied
        n_hist[k] = n
        # ---- hold n for one period
        for s in range(nsub):
            ts = t0 + s * dt
            il = iload_fn(ts + 0.5 * dt)
            v_new = _advance(v, n, il, dt, p)
            # charge from Vin = C*dV + Iload*dt
            q_in += p['cout'] * (v_new - v) + il * dt
            q_load += il * dt
            v = v_new
            t_out[idx] = ts + dt
            v_out[idx] = v
            idx += 1
    t_total = n_cycles * T
    e_ctrl = n_cycles * p['e_fixed'] + toggles * p['c_gate_unit'] * p['vin'] ** 2
    i_q = e_ctrl / t_total / p['vin']
    return dict(t=t_out, v=v_out, n=n_hist, vs=vs_hist, toggles=toggles,
                q_in=q_in, q_load=q_load, iq=i_q, T=T, nsub=nsub)


def droop_estimate_1bit(delta_i, p):
    """First-order droop of a 1-bit shift-register DLDO after a load step.

    Assumes current-source units (no self-regulation) and a step at a clock
    edge: one full cycle with no response, then the array current grows by
    Iu per cycle.  Charge deficit ~ dI/f + dI^2/(2 Iu f)  ->  /Cout.
    """
    iu = p['iu'] if p['unit_model'] == 'current' else p['gu'] * (p['vin'] - p['vref'])
    f, c = p['fclk'], p['cout']
    return delta_i / (f * c) + delta_i ** 2 / (2 * iu * f * c)


def load_step_metrics(res, t_step, p, band=None):
    t, v = res['t'], res['v']
    after = t >= t_step
    droop = p['vref'] - v[after].min()
    # steady-state window = last 20 % of the run
    tail = t >= t[-1] - 0.2 * (t[-1] - t_step)
    vmin, vmax = v[tail].min(), v[tail].max()
    if band is None:
        band = 2e-3
    lo, hi = vmin - band, vmax + band
    outside = after & ((v < lo) | (v > hi))
    t_settle = (t[outside].max() - t_step) if outside.any() else 0.0
    return dict(droop=float(droop), t_settle=float(t_settle),
                ripple_pp=float(vmax - vmin), v_mean_ss=float(v[tail].mean()))


def steady_ripple(p, iload, n_cycles=4000, seed=0):
    """Limit-cycle ripple (peak-peak) and period at constant load."""
    res = simulate_dldo(lambda t: iload, n_cycles, p, seed=seed)
    k0 = n_cycles // 2
    v = res['v'][k0 * res['nsub']:]
    nseq = res['n'][k0:]
    # limit-cycle period from autocorrelation of n
    x = nseq - nseq.mean()
    period = 0
    if np.any(x != 0):
        ac = np.correlate(x, x, 'full')[len(x) - 1:]
        ac = ac / ac[0]
        for lag in range(1, min(200, len(ac))):
            if ac[lag] > 0.99:
                period = lag
                break
    return dict(ripple_pp=float(v.max() - v.min()), v_mean=float(v.mean()),
                period_cycles=int(period), iq=res['iq'],
                n_span=int(nseq.max() - nseq.min()))


def current_efficiency(iload, iq):
    return iload / (iload + iq)


# ------------------------------------------------------------ SC 2:1 ----

SC_DEFAULTS = dict(
    vin=2.0,         # V (estimate)
    cfly=1.0e-9,     # F flying cap (estimate, ~0.1 mm^2 MOS cap)
    rsw=1.0,         # ohm per switch (estimate)
    cout=2.0e-9,     # F output decap (estimate)
    fsw=100e6,       # Hz (estimate)
    alpha_bp=0.05,   # bottom-plate parasitic ratio (estimate, MOS cap)
    ron_cg=2e-12,    # s, Rsw*Cgate figure of merit per switch (estimate)
    vdrv=1.0,        # V gate drive swing (estimate)
)


def sc_params(**kw):
    p = dict(SC_DEFAULTS)
    for k in kw:
        if k not in p:
            raise KeyError(k)
    p.update(kw)
    return p


def r_ssl(cfly, fsw):
    return 1.0 / (4.0 * cfly * fsw)


def r_fsl(rsw):
    return 2.0 * rsw


def r_out_exact(cfly, fsw, rsw):
    """Exact 2:1 SP output resistance for Cout -> infinity, 50 % duty."""
    tau = 2.0 * rsw * cfly
    return 1.0 / (4.0 * cfly * fsw * np.tanh(1.0 / (4.0 * fsw * tau)))


def r_out_approx(cfly, fsw, rsw):
    return np.sqrt(r_ssl(cfly, fsw) ** 2 + r_fsl(rsw) ** 2)


def expm(a):
    """Matrix exponential, scaling and squaring with Taylor series."""
    a = np.asarray(a, float)
    nrm = np.max(np.sum(np.abs(a), axis=1))
    s = max(0, int(np.ceil(np.log2(nrm))) + 1) if nrm > 0.5 else 0
    b = a / (2 ** s)
    e = np.eye(a.shape[0])
    term = np.eye(a.shape[0])
    for k in range(1, 20):
        term = term @ b / k
        e = e + term
    for _ in range(s):
        e = e @ e
    return e


def _phase_maps(p, iload, dt):
    """Affine maps x(t+dt) = F x + g for both phases, x = [Vfly, Vout]."""
    r2 = 2.0 * p['rsw']
    cf, co, vin = p['cfly'], p['cout'], p['vin']
    # phase 1: i = (Vin - Vf - Vo)/2R into Cfly and into output
    a1 = np.array([[-1 / (r2 * cf), -1 / (r2 * cf)],
                   [-1 / (r2 * co), -1 / (r2 * co)]])
    b1 = np.array([vin / (r2 * cf), vin / (r2 * co) - iload / co])
    # phase 2: i = (Vf - Vo)/2R out of Cfly into output
    a2 = np.array([[-1 / (r2 * cf), 1 / (r2 * cf)],
                   [1 / (r2 * co), -1 / (r2 * co)]])
    b2 = np.array([0.0, -iload / co])
    maps = []
    for a, b in ((a1, b1), (a2, b2)):
        aug = np.zeros((3, 3))
        aug[:2, :2] = a * dt
        aug[:2, 2] = b * dt
        e = expm(aug)
        maps.append((e[:2, :2], e[:2, 2]))
    return maps


def simulate_sc(p, iload, n_periods=400, nsub=16, x0=None):
    """Simulate the 2:1 converter at fixed fsw to periodic steady state.

    Returns time/vout waveform of the last period, average Vout, Rout,
    input power and ripple.
    """
    T = 1.0 / p['fsw']
    dt = T / (2 * nsub)
    (f1, g1), (f2, g2) = _phase_maps(p, iload, dt)
    x = np.array([p['vin'] / 2, p['vin'] / 2]) if x0 is None else np.array(x0, float)
    r2 = 2.0 * p['rsw']
    # periodic steady state: fixed point of the one-period affine map
    (F1, G1), (F2, G2) = _phase_maps(p, iload, T / 2)
    if x0 is None:
        Fp = F2 @ F1
        Gp = F2 @ G1 + G2
        x = np.linalg.solve(np.eye(2) - Fp, Gp)
    else:
        for _ in range(n_periods):
            x = F1 @ x + G1
            x = F2 @ x + G2
    # one detailed period
    vo, qin, ts = [x[1]], 0.0, [0.0]
    for ph, (F, G) in enumerate(((f1, g1), (f2, g2))):
        for s in range(nsub):
            xn = F @ x + G
            if ph == 0:
                # all phase-1 input current flows through Cfly: exact charge
                qin += p['cfly'] * (xn[0] - x[0])
            x = xn
            vo.append(x[1])
            ts.append(ts[-1] + dt)
    vo = np.array(vo)
    # time-average of Vout (trapezoid)
    vavg = np.trapezoid(vo, dx=dt) / T
    pin = p['vin'] * qin / T
    return dict(t=np.array(ts), vout=vo, vout_avg=float(vavg),
                rout=float((p['vin'] / 2 - vavg) / iload) if iload > 0 else np.nan,
                pin=float(pin), ripple_pp=float(vo.max() - vo.min()))


def sc_losses(p, iload, rout=None):
    """Analytic efficiency with conduction (Rout), bottom-plate and gate loss."""
    if rout is None:
        rout = r_out_exact(p['cfly'], p['fsw'], p['rsw'])
    vout = p['vin'] / 2 - iload * rout
    pout = vout * iload
    p_cond = iload ** 2 * rout                        # = (Vin/2 - Vout) Iout
    p_bp = p['alpha_bp'] * p['cfly'] * vout ** 2 * p['fsw']
    cg = p['ron_cg'] / p['rsw']
    p_gate = 4 * cg * p['vdrv'] ** 2 * p['fsw']
    pin = pout + p_cond + p_bp + p_gate
    return dict(vout=vout, pout=pout, p_cond=p_cond, p_bp=p_bp, p_gate=p_gate,
                eff=pout / pin if pout > 0 else 0.0)


def simulate_sc_pfm(p, iload_fn, vref, fcmp, n_cmp, x0=None, nsub=4):
    """Comparator-clocked frequency modulation (on-demand phase toggling).

    At every comparator edge (rate fcmp) the phase is toggled if Vout < Vref,
    otherwise the converter stays in its present phase.  Max fsw = fcmp/2.
    """
    tc = 1.0 / fcmp
    dt = tc / nsub
    cache = {}
    x = np.array([p['vin'] / 2, vref]) if x0 is None else np.array(x0, float)
    phase = 0
    r2 = 2.0 * p['rsw']
    ts, vo, ph_hist, toggles = [0.0], [x[1]], [], 0
    qin = 0.0
    tog_t = []
    for k in range(n_cmp):
        t0 = k * tc
        if x[1] < vref:
            phase ^= 1
            toggles += 1
            tog_t.append(t0)
        il = iload_fn(t0)
        key = (round(il, 12),)
        if key not in cache:
            cache[key] = _phase_maps(p, il, dt)
        F, G = cache[key][phase]
        for s in range(nsub):
            xn = F @ x + G
            if phase == 0:
                qin += p['cfly'] * (xn[0] - x[0])
            x = xn
            ts.append(t0 + (s + 1) * dt)
            vo.append(x[1])
        ph_hist.append(phase)
    return dict(t=np.array(ts), vout=np.array(vo), phase=np.array(ph_hist),
                toggles=toggles, toggle_times=np.array(tog_t), qin=qin,
                t_total=n_cmp * tc)
