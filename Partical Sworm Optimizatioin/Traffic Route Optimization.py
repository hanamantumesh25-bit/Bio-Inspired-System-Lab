import math
import random

# --- 1. Problem Setup ---
START_NODE = [0.0, 0.0]
END_NODE = [10.0, 10.0]
NUM_WAYPOINTS = 3  # Waypoint 1, Waypoint 2, Waypoint 3
DIMENSIONS = NUM_WAYPOINTS * 2  # (x, y) coordinates for each waypoint

# Search space bounds [0, 10]
LOWER_BOUND = 0.0
UPPER_BOUND = 10.0

# PSO Hyperparameters
NUM_PARTICLES = 40
MAX_ITERATIONS = 100
W = 0.7  # Inertia weight
C1 = 1.5  # Cognitive coefficient
C2 = 1.5  # Social coefficient


# --- 2. Cost Function (Total Euclidean Route Distance) ---
def calculate_route_cost(position):
    # Reconstruct full path: Start -> Waypoint 1 -> Waypoint 2 -> Waypoint 3 -> End
    points = [START_NODE]
    for i in range(0, len(position), 2):
        points.append([position[i], position[i + 1]])
    points.append(END_NODE)

    total_distance = 0.0
    for i in range(len(points) - 1):
        dx = points[i + 1][0] - points[i][0]
        dy = points[i + 1][1] - points[i][1]
        total_distance += math.sqrt(dx**2 + dy**2)

    return total_distance


# --- 3. Particle Class ---
class Particle:

    def __init__(self):
        self.position = [
            random.uniform(LOWER_BOUND, UPPER_BOUND) for _ in range(DIMENSIONS)
        ]
        self.velocity = [random.uniform(-1.0, 1.0) for _ in range(DIMENSIONS)]
        self.best_position = self.position[:]
        self.best_cost = calculate_route_cost(self.position)


# --- 4. PSO Main Loop ---
def run_pso_route_optimization():
    swarm = [Particle() for _ in range(NUM_PARTICLES)]

    global_best_position = None
    global_best_cost = float("inf")

    for p in swarm:
        if p.best_cost < global_best_cost:
            global_best_cost = p.best_cost
            global_best_position = p.best_position[:]

    for iteration in range(1, MAX_ITERATIONS + 1):
        for p in swarm:
            for d in range(DIMENSIONS):
                r1 = random.random()
                r2 = random.random()

                cognitive = C1 * r1 * (p.best_position[d] - p.position[d])
                social = C2 * r2 * (global_best_position[d] - p.position[d])

                p.velocity[d] = W * p.velocity[d] + cognitive + social
                p.position[d] += p.velocity[d]

                # Clamp waypoint coordinates within [0.0, 10.0]
                p.position[d] = max(
                    LOWER_BOUND, min(UPPER_BOUND, p.position[d])
                )

            cost = calculate_route_cost(p.position)

            if cost < p.best_cost:
                p.best_cost = cost
                p.best_position = p.position[:]

                if cost < global_best_cost:
                    global_best_cost = cost
                    global_best_position = p.position[:]

        # Print every 20 iterations matching your notebook format
        if iteration % 20 == 0:
            print(
                f"Iteration {iteration}/{MAX_ITERATIONS} | Best Route Cost : {global_best_cost:.4f}"
            )

    # --- 5. Final Output Formatting ---
    print("\n== Optimization Complete ==")
    print(f"Optimized Route Total Cost : {global_best_cost:.2f}")
    print(f"Start Node : {[int(START_NODE[0]), int(START_NODE[1])]}")

    for idx in range(NUM_WAYPOINTS):
        wx = global_best_position[idx * 2]
        wy = global_best_position[idx * 2 + 1]
        print(f"Waypoint {idx + 1} : X = {wx:.2f}, Y = {wy:.2f}")

    print(f"End Node : {[int(END_NODE[0]), int(END_NODE[1])]}")


if __name__ == "__main__":
    run_pso_route_optimization()

