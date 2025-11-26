import numpy as np
import matplotlib.pyplot as plt

def ackley(x):
    # x: array (..., 2)
    x1 = x[..., 0]
    x2 = x[..., 1]
    term1 = -20 * np.exp(-0.2 * np.sqrt(0.5 * (x1**2 + x2**2)))
    term2 = -np.exp(0.5 * (np.cos(2*np.pi*x1) + np.cos(2*np.pi*x2)))
    return term1 + term2 + np.e + 20

def pso_ackley(
    n_particles=30,
    it_max=200,
    w=0.7,          
    c1=1.5,
    c2=1.5,
    use_linear_w=False,
    w_max=0.9,
    w_min=0.4,
    bounds=(-32.768, 32.768),
    seed=None
):
    rng = np.random.default_rng(seed)
    dim = 2
    xmin, xmax = bounds

    x = rng.uniform(xmin, xmax, size=(n_particles, dim))
    v = rng.uniform(-1, 1, size=(n_particles, dim))

    p_best = x.copy()
    p_best_val = ackley(p_best)

    g_best_idx = np.argmin(p_best_val)
    g_best = p_best[g_best_idx].copy()
    g_best_val = p_best_val[g_best_idx]

    history_gbest = []
    history_positions = []  

    for t in range(it_max):
        if use_linear_w:
            wt = (w_max - w_min) * (it_max - t) / it_max + w_min
        else:
            wt = w

        fvals = ackley(x)

        mask = fvals < p_best_val
        p_best[mask] = x[mask]
        p_best_val[mask] = fvals[mask]

        idx = np.argmin(p_best_val)
        if p_best_val[idx] < g_best_val:
            g_best_val = p_best_val[idx]
            g_best = p_best[idx].copy()

        history_gbest.append(g_best_val)
        history_positions.append(x.copy())

        r1 = rng.random(size=(n_particles, dim))
        r2 = rng.random(size=(n_particles, dim))

        v = (wt * v
             + c1 * r1 * (p_best - x)
             + c2 * r2 * (g_best - x))

        x = x + v

        # Restringir al dominio
        x = np.clip(x, xmin, xmax)

    return np.array(history_gbest), history_positions, g_best, g_best_val

hist1, pos1, gbest1, gbest_val1 = pso_ackley(
    n_particles=30,
    it_max=200,
    w=0.7,
    c1=2.0,
    c2=2.0,
    use_linear_w=False,
    seed=0
)

hist2, pos2, gbest2, gbest_val2 = pso_ackley(
    n_particles=30,
    it_max=200,
    use_linear_w=True,
    w_max=0.9,
    w_min=0.4,
    c1=2.0,
    c2=2.0,
    seed=0
)

print("PSO convencional: mejor valor =", gbest_val1, "en", gbest1)
print("PSO inercia lineal: mejor valor =", gbest_val2, "en", gbest2)

plt.figure()
plt.semilogy(hist1, label="PSO w constante")
plt.semilogy(hist2, label="PSO w lineal")
plt.xlabel("Iteración")
plt.ylabel("Mejor valor global f(gbest)")
plt.legend()
plt.title("Curva de convergencia")
plt.grid(True)
plt.show()

xmin, xmax = -5, 5   # para visualizar sólo zona central
X, Y = np.meshgrid(np.linspace(xmin, xmax, 200),
                   np.linspace(xmin, xmax, 200))
Z = ackley(np.stack([X, Y], axis=-1))

plt.figure()
plt.contour(X, Y, Z, levels=30)
plt.colorbar(label="f(x1,x2)")
plt.title("Trayectorias PSO (w lineal)")

steps_to_plot = range(0, len(pos2), 5)  # una de cada 5 iteraciones
for i in range(len(pos2[0])):  # para cada partícula
    traj = np.array([pos2[t][i] for t in steps_to_plot])
    plt.plot(traj[:, 0], traj[:, 1], marker='.')

plt.scatter([0], [0], marker='*', s=200, label="Mínimo global (0,0)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.legend()
plt.show()
