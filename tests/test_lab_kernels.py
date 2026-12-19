"""Bitwise comparisons between the accelerator and the portable reference."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace
from copy import deepcopy

import numpy as np

import lab_kernels
from lab_physics import Hardware, _optics


@unittest.skipUnless(lab_kernels.native, "Optional Tello extension not loaded")
class AcceleratedHardware(unittest.TestCase):
    def test_motor_start_brake_and_damage(self):
        rng = np.random.default_rng(210)
        shape = (5, 4)
        a = Hardware.__new__(Hardware)
        a.s = SimpleNamespace(
            data=SimpleNamespace(time=0., ctrl=np.zeros(32)),
            damage=SimpleNamespace(failed=np.zeros(shape, bool)),
            flying=np.zeros(5, bool), power=np.zeros(shape),
        )
        a.dt = .002
        a.base_rpm = 17800.
        a.armed = np.full(5, -1.)
        a.rpm = np.zeros(shape)
        a.phase = np.zeros(shape)
        a.bent = np.zeros(shape)
        a.guard = rng.uniform(0, 1, shape)
        a.eff = rng.uniform(.85, 1.05, (5, 1))
        a.spin_delay = rng.uniform(0, .01, shape)
        a.lag = rng.uniform(.01, .04, shape)
        b = deepcopy(a)
        for tick in range(400):
            # Include simultaneous start, mixed power, jam and spin-down.
            a.s.flying[:] = (np.arange(5) < tick) & (tick < 260)
            a.s.power[:] = rng.uniform(0, .42, shape) * a.s.flying[:, None]
            for h in (a, b):
                h.s.data.time = tick * h.dt
                h.s.flying[:] = a.s.flying
                h.s.power[:] = a.s.power
                h.s.damage.failed[1, 1] = tick >= 140
                if tick == 300:
                    h.bent[2, 0] = .2
            a.motor_step()
            with patch.object(lab_kernels, "native", None):
                b.motor_step()
            for attr in ("armed", "rpm", "phase"):
                np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))
            np.testing.assert_array_equal(a.s.data.ctrl, b.s.data.ctrl)

    def test_lens_and_noise(self):
        rng = np.random.default_rng(11)
        for focal, readout in ((.91, 0), (1., 8), (1.08, 25)):
            x, y, u0, v0, t, _ = _optics(np.float64(focal), readout)
            for _ in range(6):
                mount, omega, vx, vy = rng.normal(size=4) * [4, 16, 930, 930]
                yaw = mount * .017453 + omega * t
                u, v = lab_kernels.native.rolling_maps(u0, v0, t, mount, omega, vx, vy)
                np.testing.assert_array_equal(u, (u0 - y * yaw + vx * t).astype("f"))
                np.testing.assert_array_equal(v, (v0 + x * yaw - vy * t).astype("f"))
                img = rng.uniform(-5, 290, u.shape).astype("f")
                noise = rng.standard_normal(u.shape, dtype=np.float32)
                strength = float(rng.uniform(.1, 3))
                quality = np.float64(rng.uniform(.5, 1.4))
                sigma = np.sqrt(1.5 + .045 * np.maximum(0, img)) * strength / quality
                expected = np.clip(img + noise * sigma, 0, 255).astype("uint8")
                actual = lab_kernels.native.expose_pixels(img, noise, strength, quality)
                np.testing.assert_array_equal(actual, expected)

    def test_solver_manifold_order_and_decay(self):
        rng = np.random.default_rng(61)
        pairs = rng.random((33, 33)) < .4
        for n in (0, 1, 75):
            storage = rng.integers(0, 33, (n, 40), dtype=np.int32)
            ids = storage[:, 5:7]
            if n > 2:
                ids[2] = ids[0]
                ids[-1, 1] = -1
            impulse, rubbing = rng.random((2, 20))
            expected = np.flatnonzero(pairs[ids[:, 0], ids[:, 1]]).tolist()
            decayed = impulse * .88, rubbing * .95
            indices = lab_kernels.native.contacts(ids, pairs, impulse, rubbing, .88, .95)
            self.assertEqual(indices, expected)
            np.testing.assert_array_equal(impulse, decayed[0])
            np.testing.assert_array_equal(rubbing, decayed[1])
        ids[0, 0] = 33
        with self.assertRaises(ValueError):
            lab_kernels.native.contacts(ids, pairs, impulse, rubbing, .88, .95)
        np.testing.assert_array_equal(impulse, decayed[0])

    def test_wrong_buffers_rejected(self):
        pixels = np.zeros((240, 320), dtype=np.float32)
        for invalid in (pixels[1:], pixels.T, pixels.astype("d"), None):
            with self.assertRaises(ValueError):
                lab_kernels.native.expose_pixels(pixels, invalid, 1., 1.)


class RangeChecks(unittest.TestCase):
    def test_beam_transforms_and_conditional_noise(self):
        h = Hardware.__new__(Hardware)
        rng = np.random.default_rng(81)
        xyz = rng.uniform(-2, 2, (5, 3))
        xyz[1] = xyz[0] + .06
        h.s = SimpleNamespace(xyz=xyz, model=None, data=None)
        h.c = dict(sunlight=.23, window=55, reflectivity=.76)
        h.floor_scale = .73
        for _ in range(25):
            R = np.linalg.qr(rng.normal(size=(5, 3, 3)))[0]
            hits = rng.uniform(-1, 5, (5, 5))
            normals = rng.normal(size=(5, 5, 3))
            hits[3] = -1
            ref = np.random.default_rng(35)
            h.rng = deepcopy(ref)
            expected = np.full(5, -1.)
            rays = []
            for i, p in enumerate(xyz):
                pairs = []
                for j, (x, y) in enumerate(((0, 0), (.1, 0), (-.1, 0), (0, .1), (0, -.1))):
                    axis = R[i] @ [x, y, -1.]
                    rays.append(axis / np.linalg.norm(axis))
                    d = hits[i, j]
                    if 0 < d < 4:
                        w = abs(axis @ normals[i, j]) * (.42 if j else 1.) / (.04 + d * d)
                        pairs.append((d, w))
                if not pairs:
                    continue
                d, w = np.array(pairs).T
                n = np.count_nonzero(np.linalg.norm(xyz - p, axis=1) < .35) - 1
                ir = .23 * 55 / 100 + .06 * n
                signal = w.sum() * .76 * (.73 if np.max(abs(p[:2])) > 1.5 else 1)
                if signal < .03 or ref.random() < min(.65, ir / (signal + 1) * .3):
                    continue
                z = np.average(d, weights=w)
                expected[i] = z + ref.normal(0, .002 * (1 + ir + z * z) / max(.12, signal)**.5)

            seen = []
            def cast(model, data, origin, ray, groups, static, exclude, geom, normal):
                i, j = divmod(len(seen), 5)
                self.assertEqual(exclude, i + 1)
                seen.append(ray)
                normal[:] = normals[i, j]
                return hits[i, j]

            with patch("lab_physics.mj.mj_ray", cast):
                actual = h.ranges(R)
            np.testing.assert_array_equal(rays, seen)
            np.testing.assert_array_equal(expected, actual)
            self.assertEqual(ref.bit_generator.state, h.rng.bit_generator.state)
