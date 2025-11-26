import numpy as np
import matplotlib.pyplot as plt

# --- 1. Definición de la Función de Ackley ---
def ackley_function(x):
    # x es un vector [x1, x2]
    first_term = -20 * np.exp(-0.2 * np.sqrt(0.5 * (x[0]**2 + x[1]**2)))
    second_term = -np.exp(0.5 * (np.cos(2 * np.pi * x[0]) + np.cos(2 * np.pi * x[1])))
    return first_term + second_term + np.e + 20

# --- 2. Implementación del Algoritmo PSO ---
class PSO:
    def __init__(self, func, bounds, num_particles, max_iter, inertia_type='constant'):
        self.func = func
        self.bounds = bounds # [[min_x, max_x], [min_y, max_y]]
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.inertia_type = inertia_type
        
        # Hiperparámetros base
        self.c1 = 1.5  # Coeficiente cognitivo
        self.c2 = 1.5  # Coeficiente social
        
        # Para inercia constante
        self.w_constant = 0.7 
        
        # Para inercia lineal (valores típicos)
        self.w_max = 0.9
        self.w_min = 0.4
        
        # Inicialización de partículas
        self.dim = len(bounds)
        self.positions = np.random.uniform(bounds[0][0], bounds[0][1], (num_particles, self.dim))
        self.velocities = np.random.uniform(-1, 1, (num_particles, self.dim))
        
        # Mejores personales (pBest)
        self.p_best_pos = self.positions.copy()
        self.p_best_val = np.array([self.func(p) for p in self.positions])
        
        # Mejor global (gBest)
        min_idx = np.argmin(self.p_best_val)
        self.g_best_pos = self.p_best_pos[min_idx].copy()
        self.g_best_val = self.p_best_val[min_idx]
        
        # Historial para la curva de convergencia
        self.history = []

    def optimize(self):
        for t in range(self.max_iter):
            # Cálculo de Inercia (w) según el caso
            if self.inertia_type == 'linear':
                # Fórmula de la imagen: wt = (wmax - wmin) * ((tmax - t)/tmax) + wmin
                w = (self.w_max - self.w_min) * ((self.max_iter - t) / self.max_iter) + self.w_min
            else:
                w = self.w_constant

            r1 = np.random.rand(self.num_particles, self.dim)
            r2 = np.random.rand(self.num_particles, self.dim)

            # Actualizar Velocidad
            # v = w*v + c1*r1*(pBest - x) + c2*r2*(gBest - x)
            self.velocities = (w * self.velocities + 
                               self.c1 * r1 * (self.p_best_pos - self.positions) + 
                               self.c2 * r2 * (self.g_best_pos - self.positions))

            # Actualizar Posición
            self.positions = self.positions + self.velocities
            
            # Control de límites (opcional pero recomendado para no salir del espacio de búsqueda)
            # Si salen del rango, los regresamos al límite
            self.positions = np.clip(self.positions, self.bounds[0][0], self.bounds[0][1])

            # Evaluar y Actualizar pBest y gBest
            current_vals = np.array([self.func(p) for p in self.positions])
            
            mask = current_vals < self.p_best_val
            self.p_best_pos[mask] = self.positions[mask]
            self.p_best_val[mask] = current_vals[mask]
            
            min_idx = np.argmin(self.p_best_val)
            if self.p_best_val[min_idx] < self.g_best_val:
                self.g_best_pos = self.p_best_pos[min_idx].copy()
                self.g_best_val = self.p_best_val[min_idx]
            
            self.history.append(self.g_best_val)
            
        return self.g_best_pos, self.g_best_val, self.history

# --- 3. Configuración del Experimento ---
bounds = [[-32.768, 32.768], [-32.768, 32.768]] # x1, x2
n_particles = 30
iterations = 100

# Experimento 1: PSO Convencional (Inercia constante)
pso_const = PSO(ackley_function, bounds, n_particles, iterations, inertia_type='constant')
best_pos_c, best_val_c, history_c = pso_const.optimize()

# Experimento 2: PSO con Reducción Lineal de Inercia
pso_lin = PSO(ackley_function, bounds, n_particles, iterations, inertia_type='linear')
best_pos_l, best_val_l, history_l = pso_lin.optimize()

# --- 4. Graficación ---
plt.figure(figsize=(14, 6))

# Gráfica A: Curvas de Nivel y posición final encontrada
ax1 = plt.subplot(1, 2, 1)
x = np.linspace(-32.768, 32.768, 100)
y = np.linspace(-32.768, 32.768, 100)
X, Y = np.meshgrid(x, y)
Z = np.zeros_like(X)
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        Z[i, j] = ackley_function([X[i, j], Y[i, j]])

contour = ax1.contourf(X, Y, Z, levels=50, cmap='viridis')
plt.colorbar(contour, ax=ax1, label='Valor de Fitness')
# Marcamos el óptimo global real (0,0)
ax1.scatter(0, 0, c='red', marker='x', s=100, label='Óptimo Real (0,0)')
# Marcamos lo que encontró el PSO Lineal
ax1.scatter(best_pos_l[0], best_pos_l[1], c='white', marker='o', edgecolors='black', label='Encontrado (PSO Lineal)')
ax1.set_title(f'Espacio de Búsqueda (Ackley)\nMejor: {best_pos_l}')
ax1.set_xlabel('x1')
ax1.set_ylabel('x2')
ax1.legend()

# Gráfica B: Curvas de Convergencia
ax2 = plt.subplot(1, 2, 2)
ax2.plot(history_c, label='Inercia Constante (w=0.7)', linestyle='--')
ax2.plot(history_l, label='Inercia Lineal ($w_{max} \\to w_{min}$)', linewidth=2)
ax2.set_title('Curva de Convergencia')
ax2.set_xlabel('Iteraciones')
ax2.set_ylabel('Fitness (Mejor Global)')
ax2.set_yscale('log') # Escala logarítmica para ver mejor los detalles cercanos a 0
ax2.grid(True, which="both", ls="-")
ax2.legend()

plt.tight_layout()
plt.show()

# Imprimir resultados numéricos
print("--- RESULTADOS ---")
print(f"PSO Constante -> Mejor posición: {best_pos_c}, Valor: {best_val_c}")
print(f"PSO Lineal    -> Mejor posición: {best_pos_l}, Valor: {best_val_l}")