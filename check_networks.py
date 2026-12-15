"""Check the proof numerically on inhomogeneous networks using only NumPy."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from reproduce import certificate, save_table


def make_network(seed, n=256):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.6, 1.4, n)
    p /= p.sum()
    flow = np.zeros((n, n))
    # Put net current 1/2 on a cycle and add symmetric flow on every edge.
    sites = np.arange(n)
    following = (sites + 1) % n
    backflow = rng.uniform(0.015, 0.16, n)
    flow[sites, following] = 0.5 + backflow
    flow[following, sites] = backflow
    # Random weak chords break the single-cycle topology.
    for i, j in rng.integers(0, n, size=(n, 2)):
        if i != j:
            increment = rng.uniform(0, 0.0001)
            flow[i, j] += increment
            flow[j, i] += increment
    generator = flow / p[:, None]
    generator[sites, sites] = -generator.sum(axis=1)
    assert np.max(np.abs(p @ generator)) < 1e-12
    bit = np.where(np.cumsum(p) < 0.5, 1., -1.)
    active = flow > 0
    sigma = flow[active] @ np.log(flow[active] / flow.T[active])
    pseudo = np.sum((flow[active] - flow.T[active])**2 / (flow + flow.T)[active])
    return p, generator, bit, sigma, pseudo


def trajectory(generator, bit, steps):
    # Uniformize a single mesh step, then repeatedly apply the transition matrix.
    rate = max(-generator.diagonal())
    mean = rate / steps
    assert mean < 1
    kernel = np.eye(len(bit)) + generator / rate
    term = np.eye(len(bit)) * np.exp(-mean)
    transition = term.copy()
    for k in range(1, 21):
        term = (term @ kernel) * (mean / k)
        transition += term
    assert np.max(np.abs(transition.sum(axis=1) - 1)) < 1e-13
    prediction = np.empty((steps + 1, len(bit)))
    prediction[0] = bit
    for k in range(steps):
        prediction[k + 1] = transition @ prediction[k]
    return prediction


def verify(seed, steps):
    p, generator, bit, sigma, pseudo = make_network(seed)
    reverse = generator.T * p[None, :] / p[:, None]
    forward = trajectory(generator, bit, steps)
    past = trajectory(reverse, bit, steps)
    error = (1 + (bit * p) @ forward[-1]) / 2
    delta = (error / np.pi)**(2 / 3)
    resolvent = np.linalg.inv(np.eye(len(p)) - delta * (generator + reverse) / 2)
    endpoints = (forward[::-1] * past) @ p
    residual = np.max(np.abs(endpoints - (2 * error - 1)))
    assert residual < 1e-10
    assert 0 < certificate(error) <= pseudo <= sigma
    weighted = np.ones(steps + 1) / steps
    weighted[[0, -1]] *= 0.5
    smoothed = [path @ resolvent.T for path in (forward, past)]
    contrast = -weighted @ ((smoothed[0][::-1] * smoothed[1]) @ p)
    assert contrast >= 1 - (2 + 4 * delta) * error

    def accumulated(values):
        return np.vstack([np.zeros(len(p)), np.cumsum(values, axis=0) / steps])

    speed2 = []
    uncertainty = []
    for path, raw, operator in zip(smoothed, (forward, past), (generator, reverse)):
        derivative = raw @ operator.T @ resolvent.T
        for values, dest in ((derivative**2, speed2), (1 - path**2, uncertainty)):
            dest.append(accumulated((values[1:] + values[:-1]) / 2))
    mean_speed = weighted @ (np.sqrt(speed2[0][::-1] + speed2[1]) @ p)
    mean_loss = weighted @ ((uncertainty[0][::-1] + uncertainty[1]) @ p)
    speed_limit = np.sqrt(2 * error) * (np.sqrt(pseudo) + 0.5 / np.sqrt(delta))
    loss_limit = 2 * error * (1 + 2 * delta)
    assert mean_loss <= loss_limit
    assert mean_speed <= speed_limit
    assert (np.pi / 2)**2 * contrast**3 <= mean_speed**2 * mean_loss
    return [seed, steps, error, sigma, pseudo, certificate(error), residual,
            contrast, mean_speed, speed_limit, mean_loss, loss_limit]


if __name__ == "__main__":
    results = []
    for seed in range(12):
        coarse = verify(seed, 512)
        fine = verify(seed, 1024)
        assert abs(fine[2] - coarse[2]) < 1e-10
        results.extend([coarse, fine])
    save_table("networks.csv", ["seed", "steps", "error", "entropy", "pseudo", "lower",
               "split_residual", "contrast", "speed", "speed_limit", "loss", "loss_limit"], results)
    data = np.array(results)
    print("Error range", data[:, 2].min(), data[:, 2].max())
    print("Max split residual", data[:, 6].max())
    print("Max speed / bound", np.max(data[:, 8] / data[:, 9]))
    print("Max loss / bound", np.max(data[:, 10] / data[:, 11]))
