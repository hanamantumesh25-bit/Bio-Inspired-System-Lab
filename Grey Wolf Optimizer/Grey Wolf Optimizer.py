import numpy as np

# 1. Problem Setup: PCB dimensions (mm) and component footprints (width, height)
BOARD_W, BOARD_H = 100.0, 80.0
CLEARANCE = 2.0

# Components: (width, height) in mm
components = np.array([
    [15.0, 15.0],  # C0: MCU
    [10.0, 8.0],   # C1: Voltage Regulator
    [6.0, 4.0],    # C2: Decoupling Cap
    [8.0, 8.0],    # C3: Oscillator
    [12.0, 10.0],  # C4: Connector
    [7.0, 5.0]     # C5: Driver IC
])
num_comp = len(components)

# Netlist: pairs of connected component indices (can add weights for critical nets)
netlist = [
    (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 2), (1, 5)
]

# Bounds for component centers (x, y) so footprints stay inside the board
lb = np.zeros(2 * num_comp)
ub = np.zeros(2 * num_comp)
for i in range(num_comp):
    lb[2 * i] = components[i, 0] / 2.0
    ub[2 * i] = BOARD_W - components[i, 0] / 2.0
    lb[2 * i + 1] = components[i, 1] / 2.0
    ub[2 * i + 1] = BOARD_H - components[i, 1] / 2.0


# 2. Fitness Function: Wirelength + Overlap Penalty
def evaluate_placement(position):
    coords = position.reshape((num_comp, 2))

    # Total Manhattan (Half-Perimeter) Wirelength
    wirelength = 0.0
    for u, v in netlist:
        wirelength += np.abs(coords[u, 0] - coords[v, 0]) + np.abs(coords[u, 1] - coords[v, 1])

    # Pairwise Overlap Penalty (including required clearance)
    overlap_penalty = 0.0
    for i in range(num_comp):
        for j in range(i + 1, num_comp):
            min_dx = (components[i, 0] + components[j, 0]) / 2.0 + CLEARANCE
            min_dy = (components[i, 1] + components[j, 1]) / 2.0 + CLEARANCE
            dx = np.abs(coords[i, 0] - coords[j, 0])
            dy = np.abs(coords[i, 1] - coords[j, 1])

            if dx < min_dx and dy < min_dy:
                overlap_penalty += (min_dx - dx) * (min_dy - dy)

    return wirelength + 1000.0 * overlap_penalty


# 3. Grey Wolf Optimizer
def gwo_pcb_placement(n_wolves=40, max_iter=250, seed=42):
    rng = np.random.default_rng(seed)
    dim = 2 * num_comp

    # Initialize wolf pack randomly within board bounds
    positions = rng.uniform(lb, ub, size=(n_wolves, dim))

    alpha_pos = np.zeros(dim)
    alpha_score = np.inf
    beta_pos = np.zeros(dim)
    beta_score = np.inf
    delta_pos = np.zeros(dim)
    delta_score = np.inf

    for t in range(max_iter):
        # Evaluate fitness and update Alpha, Beta, Delta
        for i in range(n_wolves):
            positions[i] = np.clip(positions[i], lb, ub)
            fitness = evaluate_placement(positions[i])

            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fitness, positions[i].copy()
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fitness, positions[i].copy()
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, positions[i].copy()

        # Linearly decrease 'a' from 2 to 0
        a = 2.0 * (1.0 - t / max_iter)

        # Update positions of all wolves
        for i in range(n_wolves):
            r1, r2 = rng.random(dim), rng.random(dim)
            A1, C1 = 2.0 * a * r1 - a, 2.0 * r2
            X1 = alpha_pos - A1 * np.abs(C1 * alpha_pos - positions[i])

            r1, r2 = rng.random(dim), rng.random(dim)
            A2, C2 = 2.0 * a * r1 - a, 2.0 * r2
            X2 = beta_pos - A2 * np.abs(C2 * beta_pos - positions[i])

            r1, r2 = rng.random(dim), rng.random(dim)
            A3, C3 = 2.0 * a * r1 - a, 2.0 * r2
            X3 = delta_pos - A3 * np.abs(C3 * delta_pos - positions[i])

            positions[i] = (X1 + X2 + X3) / 3.0

    return alpha_pos.reshape((num_comp, 2)), alpha_score


# 4. Run Optimization
if __name__ == "__main__":
    best_coords, best_cost = gwo_pcb_placement()
    print(f"Optimized Cost (Wirelength + Penalties): {best_cost:.2f} mm\n")
    for idx, (x, y) in enumerate(best_coords):
        w, h = components[idx]
        print(f"Component {idx} ({w}x{h} mm): Center = ({x:.2f}, {y:.2f})")

