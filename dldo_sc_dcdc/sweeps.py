"""Sweeps for the DLDO and 2:1 SC converter models -> results.json + PNG figures."""
import json
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import model as m

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures')
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3})
R = {}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=130)
    plt.close(fig)


# ------------------------------------------------------------ DLDO step ----
def dldo_load_step():
    i1, i2 = 0.5e-3, 2.5e-3
    cases = [('1-bit SR, resistive units', dict(controller='1bit')),
             ('3-bit ADC (k=2 units/LSB), resistive', dict(controller='multibit')),
             ('1-bit SR, current-source units', dict(controller='1bit', unit_model='current'))]
    fig, ax = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    out = {}
    for lab, kw in cases:
        p = m.dldo_params(**kw)
        T = 1 / p['fclk']
        ts = 100 * T
        res = m.simulate_dldo(lambda t: i1 if t < ts else i2, 600, p)
        met = m.load_step_metrics(res, ts, p)
        met['iq_A'] = res['iq']
        met['droop_estimate_1bit'] = m.droop_estimate_1bit(i2 - i1, p)
        out[lab] = met
        ax[0].plot((res['t'] - ts) * 1e9, res['v'] * 1e3, lw=0.9, label=lab)
        tc = (np.arange(len(res['n'])) * T - ts) * 1e9
        ax[1].step(tc, res['n'], where='post', lw=0.9, label=lab)
    p = m.dldo_params()
    ax[0].axhline(p['vref'] * 1e3, color='k', ls=':', lw=0.8)
    ax[0].set_ylabel('Vout (mV)')
    ax[0].set_title('DLDO load step 0.5 -> 2.5 mA at t=0 (Fclk 500 MHz, Cout 1 nF, 64 units)')
    ax[0].legend(fontsize=7, loc='lower right')
    ax[1].set_ylabel('units on, n')
    ax[1].set_xlabel('time after step (ns)')
    ax[0].set_xlim(-20, 600)
    save(fig, 'fig1_dldo_load_step.png')
    R['dldo_load_step'] = out


# -------------------------------------------- DLDO droop / Iq vs Fclk ----
def dldo_vs_fclk():
    fcl = np.logspace(np.log10(20e6), np.log10(2e9), 15)
    i1, i2 = 0.5e-3, 2.5e-3
    d1, dm, dc, est, eta_hi, eta_lo, iq = [], [], [], [], [], [], []
    for f in fcl:
        for ctl, store in (('1bit', d1), ('multibit', dm)):
            p = m.dldo_params(fclk=f, controller=ctl)
            T = 1 / f
            ts = 50 * T
            ncy = 50 + int(max(300, 3e-6 * f))
            res = m.simulate_dldo(lambda t: i1 if t < ts else i2, min(ncy, 6000), p)
            store.append(m.load_step_metrics(res, ts, p)['droop'])
            if ctl == '1bit':
                iq.append(res['iq'])
        pc = m.dldo_params(fclk=f, unit_model='current')
        ts = 50 / f
        res = m.simulate_dldo(lambda t: i1 if t < ts else i2, 50 + 400, pc)
        dc.append(m.load_step_metrics(res, ts, pc)['droop'])
        p = m.dldo_params(fclk=f)
        est.append(m.droop_estimate_1bit(i2 - i1, p))
        eta_hi.append(m.current_efficiency(i2, iq[-1]))
        eta_lo.append(m.current_efficiency(i1, iq[-1]))
    d1, dm, est = np.array(d1), np.array(dm), np.array(est)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    ax[0].loglog(fcl / 1e6, d1 * 1e3, 'o-', ms=3, label='1-bit SR (sim)')
    ax[0].loglog(fcl / 1e6, dm * 1e3, 's-', ms=3, label='3-bit ADC (sim)')
    ax[0].loglog(fcl / 1e6, est * 1e3, 'k--', lw=0.8,
                 label=r'estimate $\Delta I/fC+\Delta I^2/(2I_u fC)$')
    ax[0].loglog(fcl / 1e6, np.array(dc) * 1e3, 'v-', ms=3, label='1-bit, current-source units (sim)')
    ax[0].set_xlabel('Fclk (MHz)')
    ax[0].set_ylabel('droop (mV)')
    ax[0].set_title('Droop, 0.5->2.5 mA step, Cout 1 nF (Vout can only fall 0.9 V)')
    ax[0].legend(fontsize=7)
    ax[1].semilogx(fcl / 1e6, np.array(eta_hi) * 100, 'o-', ms=3, label='Iload = 2.5 mA')
    ax[1].semilogx(fcl / 1e6, np.array(eta_lo) * 100, 's-', ms=3, label='Iload = 0.5 mA')
    ax[1].set_xlabel('Fclk (MHz)')
    ax[1].set_ylabel('current efficiency (%)')
    ax[1].set_title('Controller Iq = E_cycle * Fclk / Vin')
    ax[1].legend(fontsize=7)
    save(fig, 'fig2_dldo_droop_eff_vs_fclk.png')
    R['dldo_vs_fclk'] = dict(fclk_Hz=fcl.tolist(), droop_1bit_V=d1.tolist(),
                             droop_multibit_V=dm.tolist(), droop_1bit_current_units_V=dc, droop_estimate_V=est.tolist(),
                             iq_A=iq, eta_I_2p5mA=eta_hi, eta_I_0p5mA=eta_lo)


# ------------------------------------------------- DLDO ripple / quant ----
def dldo_ripple():
    fcl = np.logspace(np.log10(50e6), np.log10(2e9), 9)
    loads = np.sort(np.random.default_rng(1).uniform(0.6e-3, 5.4e-3, 21))  # off-grid loads
    imax_at_drop = 6.4e-3  # keep full-array current constant, change N
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    out = {}
    for N in (32, 64, 128):
        gu = imax_at_drop / N / 0.1
        rip_max, rip_med = [], []
        for f in fcl:
            p = m.dldo_params(n_units=N, gu=gu, fclk=f)
            rr = [m.steady_ripple(p, il, n_cycles=1500)['ripple_pp'] for il in loads]
            rip_max.append(max(rr))
            rip_med.append(float(np.median(rr)))
        out[f'N{N}'] = dict(ripple_max_V=rip_max, ripple_median_V=rip_med)
        l, = ax[0].loglog(fcl / 1e6, np.array(rip_max) * 1e3, 'o-', ms=3, label=f'N={N} max over 21 loads')
        ax[0].loglog(fcl / 1e6, np.array(rip_med) * 1e3, 's:', ms=3, color=l.get_color(), label=f'N={N} median')
        iu = gu * 0.1
        ax[0].loglog(fcl / 1e6, iu / (fcl * 1e-9) * 1e3, '--', color=l.get_color(), lw=0.6)
    ax[0].set_xlabel('Fclk (MHz)')
    ax[0].set_ylabel('steady ripple p-p (mV)')
    ax[0].set_title('1-bit limit cycle, Cout 1 nF (dashed: 1 LSB step Iu/(f C))')
    ax[0].legend(fontsize=7)
    # ripple vs load inside a few unit intervals, for different loop latency
    il = np.linspace(2.0e-3, 3.0e-3, 41)
    out['vs_load'] = dict(iload_A=il.tolist())
    for dly in (0, 1, 2):
        p = m.dldo_params(delay_cycles=dly)
        rr, per = [], []
        for x in il:
            s = m.steady_ripple(p, x, n_cycles=1500)
            rr.append(s['ripple_pp'])
            per.append(s['period_cycles'])
        out['vs_load'][f'delay{dly}'] = dict(ripple_V=rr, period_cycles=per)
        ax[1].plot(il * 1e3, np.array(rr) * 1e3, '.-', ms=4, lw=0.8,
                   label=f'{dly} extra cycle(s) latency, median {np.median(rr)*1e3:.2f} mV')
    ax[1].set_xlabel('Iload (mA)   (Iu = 0.1 mA at 100 mV dropout)')
    ax[1].set_ylabel('ripple p-p (mV)')
    ax[1].set_title('Limit cycle vs load and loop latency (N=64, 500 MHz)')
    ax[1].legend(fontsize=7)
    save(fig, 'fig3_dldo_ripple.png')
    out['fclk_Hz'] = fcl.tolist()
    out['loads_A'] = loads.tolist()
    R['dldo_ripple'] = out


# ------------------------------------------------------- SC Rout ----
def sc_rout():
    p0 = m.sc_params()
    fs = np.logspace(5.5, 10, 40)
    ex = m.r_out_exact(p0['cfly'], fs, p0['rsw'])
    fsim = np.logspace(6, 9.7, 12)
    rsim = [m.simulate_sc(m.sc_params(fsw=f, cout=1e-6), 0.02)['rout'] for f in fsim]
    rsim2 = [m.simulate_sc(m.sc_params(fsw=f), 0.02)['rout'] for f in fsim]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(fs / 1e6, ex, 'k-', label='exact (Cout -> inf)')
    ax.loglog(fs / 1e6, m.r_ssl(p0['cfly'], fs), 'b--', lw=0.8, label='SSL 1/(4 C f)')
    ax.loglog(fs / 1e6, np.full_like(fs, m.r_fsl(p0['rsw'])), 'r--', lw=0.8, label='FSL 2 Rsw')
    ax.loglog(fs / 1e6, m.r_out_approx(p0['cfly'], fs, p0['rsw']), 'g:', label='sqrt(SSL^2+FSL^2)')
    ax.loglog(fsim / 1e6, rsim, 'ko', mfc='none', label='switched sim, Cout = 1 uF')
    ax.loglog(fsim / 1e6, rsim2, 'm^', ms=4, mfc='none', label='switched sim, Cout = 2 nF')
    ax.set_xlabel('fsw (MHz)')
    ax.set_ylabel('Rout (ohm)')
    ax.set_title('2:1 series-parallel SC, Cfly 1 nF, Rsw 1 ohm')
    ax.legend(fontsize=7)
    save(fig, 'fig4_sc_rout.png')
    fc = 1 / (8 * p0['rsw'] * p0['cfly'])  # SSL = FSL corner
    R['sc_rout'] = dict(fsw_sim_Hz=fsim.tolist(), rout_sim_cout1u=rsim, rout_sim_cout2n=rsim2,
                        rout_exact=m.r_out_exact(p0['cfly'], fsim, p0['rsw']).tolist(),
                        corner_ssl_eq_fsl_Hz=fc)


def sc_efficiency():
    p0 = m.sc_params()
    fs = np.logspace(6, 10, 200)
    loads = [2e-3, 10e-3, 30e-3, 100e-3]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    out = {}
    for il in loads:
        eff = np.array([m.sc_losses(m.sc_params(fsw=f), il)['eff'] for f in fs])
        k = int(np.argmax(eff))
        out[f'{il*1e3:g}mA'] = dict(eta_max=float(eff[k]), fsw_opt_Hz=float(fs[k]),
                                    vout_at_opt=float(m.sc_losses(m.sc_params(fsw=fs[k]), il)['vout']))
        ax[0].semilogx(fs / 1e6, eff * 100, label=f'Iout = {il*1e3:g} mA')
        ax[0].plot(fs[k] / 1e6, eff[k] * 100, 'k.', ms=5)
    ax[0].set_ylim(0, 100)
    ax[0].set_xlabel('fsw (MHz)')
    ax[0].set_ylabel('efficiency (%)')
    ax[0].set_title('Efficiency (cond. + bottom plate 5 % + gate)')
    ax[0].legend(fontsize=7)
    il = np.logspace(-4, np.log10(0.2), 60)
    best, fopt, intr = [], [], []
    for x in il:
        e = np.array([m.sc_losses(m.sc_params(fsw=f), x)['eff'] for f in fs[::4]])
        k = int(np.argmax(e))
        best.append(e[k])
        fopt.append(fs[::4][k])
    ax[1].semilogx(il * 1e3, np.array(best) * 100, label='best fsw per load')
    for f in (10e6, 100e6, 1e9):
        e = [m.sc_losses(m.sc_params(fsw=f), x)['eff'] for x in il]
        ax[1].semilogx(il * 1e3, np.array(e) * 100, '--', lw=0.8, label=f'fixed fsw {f/1e6:g} MHz')
    ax[1].set_ylim(0, 100)
    ax[1].set_xlabel('Iout (mA)')
    ax[1].set_ylabel('efficiency (%)')
    ax[1].set_title('Frequency scaling keeps light-load efficiency')
    ax[1].legend(fontsize=7)
    save(fig, 'fig5_sc_efficiency.png')
    out['vs_load'] = dict(iload_A=il.tolist(), eta_best=best, fsw_opt_Hz=fopt)
    R['sc_efficiency'] = out


def sc_ripple():
    fs = np.logspace(6.5, 9.5, 10)
    il = 20e-3
    fig, ax = plt.subplots(figsize=(6, 4))
    out = {}
    for co in (0.5e-9, 2e-9, 8e-9):
        rp = [m.simulate_sc(m.sc_params(fsw=f, cout=co), il)['ripple_pp'] for f in fs]
        l, = ax.loglog(fs / 1e6, np.array(rp) * 1e3, 'o-', ms=3, label=f'Cout = {co*1e9:g} nF (sim)')
        ax.loglog(fs / 1e6, il / (2 * fs * (co + 1e-9)) * 1e3, '--', color=l.get_color(), lw=0.7)
        out[f'cout_{co*1e9:g}nF'] = rp
    ax.set_xlabel('fsw (MHz)')
    ax.set_ylabel('Vout ripple p-p (mV)')
    ax.set_title('Ripple at 20 mA (dashed: SSL estimate I/(2 f (Cout+Cfly)))')
    ax.legend(fontsize=7)
    save(fig, 'fig6_sc_ripple.png')
    out['fsw_Hz'] = fs.tolist()
    R['sc_ripple'] = out


def sc_pfm():
    p = m.sc_params(cout=4e-9)
    vref, fcmp = 0.9, 1e9
    tstep = 1.0e-6
    il = lambda t: 5e-3 if t < tstep else 40e-3
    n = 3000
    res = m.simulate_sc_pfm(p, il, vref, fcmp, n)
    t = res['t']
    tog = res['toggle_times']
    win = 100e-9
    tc = np.arange(win, t[-1], 10e-9)
    fsw_eff = np.array([np.sum((tog > x - win) & (tog <= x)) / 2 / win for x in tc])
    fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    ax[0].plot(t * 1e6, res['vout'] * 1e3, lw=0.7)
    ax[0].axhline(vref * 1e3, color='k', ls=':', lw=0.8)
    ax[0].set_ylabel('Vout (mV)')
    ax[0].set_title('PFM regulation, Vin 2 V -> 0.9 V, load 5 -> 40 mA at 1 us (fcmp 1 GHz)')
    ax[1].plot(tc * 1e6, fsw_eff / 1e6)
    ax[1].set_ylabel('effective fsw (MHz)\n(100 ns window)')
    ax[1].set_xlabel('time (us)')
    save(fig, 'fig7_sc_pfm_step.png')
    after = t > tstep
    # efficiency vs load at regulation (conduction only + overhead)
    loads = np.array([1e-3, 3e-3, 10e-3, 20e-3, 40e-3, 60e-3])
    eta, fsw_l = [], []
    for x in loads:
        r = m.simulate_sc_pfm(p, lambda t: x, vref, fcmp, 4000, x0=[vref, vref])
        k0 = 1000
        ttot = (4000 - k0) / fcmp
        # recompute energy over the second part only
        r2 = m.simulate_sc_pfm(p, lambda t: x, vref, fcmp, k0, x0=[vref, vref])
        qin = r['qin'] - r2['qin']
        ntog = r['toggles'] - r2['toggles']
        f_eff = ntog / 2 / ttot
        pin_cond = p['vin'] * qin / ttot
        vavg = r['vout'][k0 * 4:].mean()
        pout = vavg * x
        cg = p['ron_cg'] / p['rsw']
        p_over = (p['alpha_bp'] * p['cfly'] * vavg ** 2 + 4 * cg * p['vdrv'] ** 2) * f_eff + 50e-15 * fcmp
        eta.append(pout / (pin_cond + p_over))
        fsw_l.append(f_eff)
    R['sc_pfm'] = dict(vout_min_after_step_V=float(res['vout'][after].min()),
                       vout_mean_before_V=float(res['vout'][(t > 0.3e-6) & (t < tstep)].mean()),
                       vout_mean_after_V=float(res['vout'][t > tstep + 0.8e-6].mean()),
                       ripple_pp_after_V=float(np.ptp(res['vout'][t > tstep + 0.8e-6])),
                       loads_A=loads.tolist(), eta=eta, fsw_eff_Hz=fsw_l,
                       eta_ideal_bound=vref / (p['vin'] / 2), comparator_energy_J=50e-15)


if __name__ == '__main__':
    t0 = time.time()
    for fn in (dldo_load_step, dldo_vs_fclk, dldo_ripple, sc_rout, sc_efficiency, sc_ripple, sc_pfm):
        t1 = time.time()
        fn()
        print(f'{fn.__name__}: {time.time()-t1:.1f} s')
    R['runtime_s'] = time.time() - t0
    with open(os.path.join(HERE, 'results.json'), 'w') as f:
        json.dump(R, f, indent=1)
    print('total', R['runtime_s'])
