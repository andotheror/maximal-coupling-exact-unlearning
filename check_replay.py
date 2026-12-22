# Scalar two-step check of the sequential residual sampler. Requires NumPy.
import time
import numpy as np

rng = np.random.default_rng(20261220)
end = time.monotonic() + 45
n = 100000
pi = 0.18
steps = 0


def guard():
    global steps
    steps += 1
    if steps > 50000 or time.monotonic() > end:
        raise RuntimeError("Sampling limit reached")


def amplitude(x):
    return np.where(x > 0, 0.65, 0.15)


def moment(a):
    return 4 * pi**2 * np.sinh(a**2) / (1 - pi)


def draw(a, sign):
    return rng.normal(size=len(a)) + sign * a * (rng.random(len(a)) < pi)


def ratios(y, a):
    # Relative to the standard normal.
    p = 1 - pi + pi * np.exp(-a * y - a**2 / 2)
    q = 1 - pi + pi * np.exp(a * y - a**2 / 2)
    return p, q


def squared_draw(a):
    # Density proportional to sinh(a*y)^2 times the standard Gaussian.
    # Mix normals shifted by +/-2a, then thin by 1 - sech(2ay).
    y = np.empty_like(a)
    ids = np.arange(len(a))
    while ids.size:
        guard()
        v = a[ids]
        z = rng.normal(size=len(ids)) + 2 * v * rng.choice([-1, 1], len(ids))
        y[ids] = z
        ids = ids[rng.random(len(ids)) < 1 / np.cosh(2 * v * z)]
    return y


A = (1 + moment(0.65)) * (1 + moment(0.50))
k = np.sqrt(A - 1)


def local(a, l, future):
    # K is bounded by twice the sum of its first and last terms.
    u = k**2 + 1 - 2 * l + future * l**2
    Z = u + future * l**2 * moment(a)
    y = np.empty_like(a)
    ids = np.arange(len(a))
    while ids.size:
        guard()
        z = draw(a[ids], 1)
        mask = rng.random(len(ids)) > u[ids] / Z[ids]
        z[mask] = squared_draw(a[ids][mask])
        p, q = ratios(z, a[ids])
        tail = future * l[ids]**2 * (p - q)**2 / (1 - pi)
        base = q * u[ids] + tail
        K = base + 2 * l[ids] * (future * l[ids] - 1) * (p - q)
        y[ids] = z
        ids = ids[rng.random(len(ids)) * 2 * base > K]
    p, q = ratios(y, a)
    K = q * u + 2 * l * (future * l - 1) * (p - q) + future * l**2 * (p - q)**2 / (1 - pi)
    return y, l * p / q, K / (Z * q)


def train(sign):
    x = draw(np.full(n, 0.5), sign)
    y = draw(amplitude(x), sign)
    return x, y


x, y = train(-1)
p1, q1 = ratios(x, 0.5)
p2, q2 = ratios(y, amplitude(x))
loss = np.maximum(0, 1 - (q1 / p1) * (q2 / p2))
ids = np.flatnonzero(rng.random(n) < loss)
print("TV estimate and change rate", loss.mean(), len(ids) / n)
count = 0
while ids.size:
    guard()
    count += len(ids)
    v, l, g = local(np.full(len(ids), 0.5), np.ones(len(ids)), 1 + moment(0.65))
    z, l, g2 = local(amplitude(v), l, 1)
    accept = np.maximum(0, 1 - l) / (k * g * g2)
    assert accept.max() <= 1 + 1e-10
    ok = rng.random(len(ids)) < accept
    x[ids[ok]], y[ids[ok]] = v[ok], z[ok]
    ids = ids[~ok]
print("Predicted and observed proposals per edit", k, count / n)
for name, (v, z) in [("Updated", (x, y)), ("Fresh", train(1))]:
    print(name, v.mean(), z.mean(), np.mean((v > 0) & (z > 0)))
