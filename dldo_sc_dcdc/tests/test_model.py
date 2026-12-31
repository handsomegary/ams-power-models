import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model as m  # noqa: E402


class TestSC(unittest.TestCase):
    def test_expm_matches_scalar_and_rotation(self):
        self.assertAlmostEqual(m.expm(np.array([[2.0]]))[0, 0], np.exp(2.0), places=10)
        th = 1.3
        e = m.expm(np.array([[0, -th], [th, 0]]))
        np.testing.assert_allclose(e, [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], atol=1e-12)

    def test_no_load_output_is_half_vin(self):
        p = m.sc_params(cout=1e-6)
        r = m.simulate_sc(p, 1e-12)
        self.assertAlmostEqual(r['vout_avg'], p['vin'] / 2, places=6)

    def test_slow_switching_limit(self):
        # tau = 2 Rsw Cfly = 2 ns << T/2 = 0.5 us  -> Rout -> 1/(4 C f)
        p = m.sc_params(fsw=1e6, cout=1e-5)
        r = m.simulate_sc(p, 10e-3)
        self.assertAlmostEqual(r['rout'] / m.r_ssl(p['cfly'], p['fsw']), 1.0, delta=0.01)

    def test_fast_switching_limit(self):
        # T/2 = 0.1 ns << tau -> Rout -> 2 Rsw
        p = m.sc_params(fsw=5e9, cout=1e-6)
        r = m.simulate_sc(p, 10e-3)
        self.assertAlmostEqual(r['rout'] / m.r_fsl(p['rsw']), 1.0, delta=0.01)

    def test_exact_tanh_formula_mid_frequency(self):
        for f in (50e6, 125e6, 300e6):
            p = m.sc_params(fsw=f, cout=1e-5)
            r = m.simulate_sc(p, 20e-3)
            self.assertAlmostEqual(r['rout'] / m.r_out_exact(p['cfly'], f, p['rsw']), 1.0, delta=0.005)

    def test_input_current_is_half_output(self):
        # charge conservation of an ideal 2:1: Iin = Iout/2
        p = m.sc_params(fsw=100e6, cout=1e-5)
        r = m.simulate_sc(p, 20e-3)
        self.assertAlmostEqual(r['pin'] / p['vin'], 10e-3, delta=1e-6)

    def test_efficiency_peak_exists(self):
        fs = np.logspace(6, 10, 81)
        e = [m.sc_losses(m.sc_params(fsw=f), 10e-3)['eff'] for f in fs]
        k = int(np.argmax(e))
        self.assertTrue(0 < k < len(fs) - 1)
        self.assertLess(max(e), 1.0)


class TestDLDO(unittest.TestCase):
    def test_droop_matches_estimate_current_units(self):
        p = m.dldo_params(unit_model='current', fclk=200e6)
        ts = 100 / p['fclk']
        res = m.simulate_dldo(lambda t: 0.5e-3 if t < ts else 2.5e-3, 500, p)
        droop = m.load_step_metrics(res, ts, p)['droop']
        est = m.droop_estimate_1bit(2e-3, p)
        self.assertAlmostEqual(droop / est, 1.0, delta=0.1)

    def test_resistive_units_droop_below_current_estimate(self):
        # PMOS in triode self-regulates: more current as Vout drops
        p = m.dldo_params()
        ts = 100 / p['fclk']
        res = m.simulate_dldo(lambda t: 0.5e-3 if t < ts else 2.5e-3, 500, p)
        self.assertLess(m.load_step_metrics(res, ts, p)['droop'], m.droop_estimate_1bit(2e-3, p))

    def test_regulates_to_vref(self):
        p = m.dldo_params()
        s = m.steady_ripple(p, 2e-3)
        self.assertAlmostEqual(s['v_mean'], p['vref'], delta=2e-3)

    def test_ripple_scales_as_inverse_f_and_c(self):
        # current-source units: dV per cycle = (n Iu - I)/(C f), so with the
        # same normalised start (V-Vref)*C*f/Iu the trajectory is identical
        # -> ripple * f * C is invariant
        r = []
        for f, c in ((100e6, 1e-9), (400e6, 1e-9), (100e6, 4e-9)):
            p = m.dldo_params(unit_model='current', fclk=f, cout=c)
            lsb = p['iu'] / (f * c)
            res = m.simulate_dldo(lambda t: 1.03e-3, 2000, p, v0=p['vref'] + 0.37 * lsb)
            v = res['v'][1000 * res['nsub']:]
            r.append(np.ptp(v) * f * c)
        np.testing.assert_allclose(r, r[0], rtol=1e-6)

    def test_half_unit_load_gives_smallest_limit_cycle(self):
        # load half-way between two unit levels: n toggles k, k+1 (period 2)
        # and the ripple is 0.5 * Iu/(f C)
        p = m.dldo_params()
        iu = p['gu'] * (p['vin'] - p['vref'])
        s = m.steady_ripple(p, 20.5 * iu)
        lsb = iu / (p['fclk'] * p['cout'])
        self.assertEqual(s['period_cycles'], 2)
        self.assertAlmostEqual(s['ripple_pp'] / lsb, 0.5, delta=0.03)

    def test_current_units_orbit_is_not_damped(self):
        # ideal current-source units + 1-bit integrator = double integrator:
        # a large post-step oscillation persists (no damping), unlike triode units
        rip = {}
        for um in ('current', 'resistive'):
            p = m.dldo_params(unit_model=um)
            ts = 100 / p['fclk']
            res = m.simulate_dldo(lambda t: 0.5e-3 if t < ts else 2.5e-3, 1500, p)
            rip[um] = m.load_step_metrics(res, ts, p)['ripple_pp']
        self.assertGreater(rip['current'], 20 * rip['resistive'])

    def test_current_efficiency_bookkeeping(self):
        p = m.dldo_params(fclk=1e9)
        res = m.simulate_dldo(lambda t: 1e-3, 1000, p)
        iq_fixed = p['e_fixed'] * p['fclk'] / p['vin']
        self.assertGreaterEqual(res['iq'], iq_fixed)
        self.assertAlmostEqual(m.current_efficiency(1e-3, iq_fixed), 1e-3 / (1e-3 + 150e-6), places=9)

    def test_multibit_droop_smaller_than_1bit(self):
        d = {}
        for ctl in ('1bit', 'multibit'):
            p = m.dldo_params(controller=ctl)
            ts = 100 / p['fclk']
            res = m.simulate_dldo(lambda t: 0.5e-3 if t < ts else 2.5e-3, 500, p)
            d[ctl] = m.load_step_metrics(res, ts, p)['droop']
        self.assertLess(d['multibit'], d['1bit'])


if __name__ == '__main__':
    unittest.main()
