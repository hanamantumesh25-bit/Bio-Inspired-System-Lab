import numpy as np
from scipy.special import gamma

# 1. Warehouse Layout & Distance Model
# Depot at (0, 0); aisles run along Y-axis with cross-aisles at Y=0 and Y=AISLE_LEN
DEPOT = np.array([0.0, 0.0])
AISLE_LEN = 20.0

# Item locations in the order: (aisle_x, shelf_y)
pick_locations = np.array([
    [4.0, 5.0],
    [4.0, 16.0],
    [8.0, 12.0],
    [12.0, 3.0],
    [12.0, 18.0],
    [16.0, 8.0],
    [20.0, 14.0],
    [20.0, 4.0]
])
num_items = len(pick_locations)


def warehouse_distance(p1, p2):
    """Computes walking distance between two warehouse points without cutting through racks."""
    if np.isclose(p1[0], p2[0]):
        # Same aisle: direct vertical walk
        return np.abs(p1[1] - p2[1])

    # Different aisles: exit via bottom cross-aisle (y=0) or top cross-aisle (y=AISLE_LEN)
    dx = np.abs(p1[0] - p2[0])
    via_bottom = p1[1] + dx + p2[1]
    via_top = (AISLE_LEN - p1[1]) + dx + (AISLE_LEN - p2[1])
    return min(via_bottom, via_top)


def route_distance(order):
    """Total closed-loop route distance starting and ending at DEPOT."""
    total = warehouse_distance(DEPOT, pick_locations[order[0]])
    for i in range(len(order) - 1):
        total += warehouse_distance(pick_locations[order[i]], pick_locations[order[i + 1]])
    total += warehouse_distance(pick_locations[order[-1]], DEPOT)
    return total


# 2. Cuckoo Search Helper Functions (Random-Key Encoding + Lévy Flights)
def decode_tour(continuous_vector):
    """Smallest Position Value (SPV) rule: maps continuous nest vector to item permutation."""
    return np.argsort(continuous_vector)


def levy_flight(dim, beta=1.5, rng=None):
    """Generates Mantegna's algorithm step vector for Lévy flights."""
    sigma_u = (
        gamma(1 + beta) * np.sin(np.pi * beta / 2)
        / (gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))
    ) ** (1 / beta)
    u = rng.normal(0, sigma_u, size=dim)
    v = rng.normal(0, 1, size=dim)
    return u / (np.abs(v) ** (1 / beta))


# 3. Cuckoo Search Optimizer
def cuckoo_search_warehouse(n_nests=35, max_iter=300, pa=0.25, seed=42):
    rng = np.random.default_rng(seed)

    # Initialize host nests in continuous space [0, 1]^num_items
    nests = rng.uniform(0.0, 1.0, size=(n_nests, num_items))
    fitness = np.array([route_distance(decode_tour(nest)) for nest in nests])

    best_idx = np.argmin(fitness)
    best_nest = nests[best_idx].copy()
    best_cost = fitness[best_idx]

    for _ in range(max_iter):
        # Phase 1: Generate new solutions via Lévy flights
        for i in range(n_nests):
            step = 0.05 * levy_flight(num_items, rng=rng) * (nests[i] - best_nest)
            candidate = nests[i] + step

            # Optional 2-opt local refinement on decoded permutation
            tour = decode_tour(candidate)
            cand_cost = route_distance(tour)

            # Compare against a randomly chosen nest j
            j = rng.integers(0, n_nests)
            if cand_cost < fitness[j]:
                nests[j] = candidate
                fitness[j] = cand_cost

        # Phase 2: Abandon a fraction (pa) of worst nests and build new ones
        num_abandon = int(pa * n_nests)
        worst_indices = np.argsort(fitness)[-num_abandon:]

        for idx in worst_indices:
            r1, r2 = rng.integers(0, n_nests, size=2)
            step_size = rng.random() * (nests[r1] - nests[r2])
            nests[idx] = nests[idx] + step_size
            fitness[idx] = route_distance(decode_tour(nests[idx]))

        # Track global best solution
        curr_best_idx = np.argmin(fitness)
        if fitness[curr_best_idx] < best_cost:
            best_cost = fitness[curr_best_idx]
            best_nest = nests[curr_best_idx].copy()

    return decode_tour(best_nest), best_cost


# 4. Run Optimization
if __name__ == "__main__":
    best_order, min_dist = cuckoo_search_warehouse()
    print(f"Optimized Picking Distance: {min_dist:.2f} m")
    print(f"Pick Sequence (Item Indices): {best_order.tolist()}")
    print("Route Coordinates:")
    print(f"  Depot -> {DEPOT.tolist()}")
    for idx in best_order:
        print(f"  Item {idx} -> {pick_locations[idx].tolist()}")
    print(f"  Depot -> {DEPOT.tolist()}")

