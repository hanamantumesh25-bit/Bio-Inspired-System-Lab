import random

# --- 1. Problem Setup: Tasks & Servers ---
# Incoming tasks: (Task_ID, Workload_in_MI) - Million Instructions
TASKS = [
    ("Task_1", 120),
    ("Task_2", 80),
    ("Task_3", 200),
    ("Task_4", 150),
    ("Task_5", 90),
    ("Task_6", 240),
    ("Task_7", 110),
    ("Task_8", 180),
    ("Task_9", 60),
    ("Task_10", 170),
]

# Servers: (Server_Name, Processing_Speed_MIPS)
SERVERS = [
    ("Server_A", 100),
    ("Server_B", 150),
    ("Server_C", 200),
]

NUM_TASKS = len(TASKS)
NUM_SERVERS = len(SERVERS)

# --- 2. ACO Hyperparameters ---
NUM_ANTS = 25
ITERATIONS = 60
ALPHA = 1.0  # Pheromone importance
BETA = 2.0  # Heuristic importance (prefer faster/less-loaded servers)
EVAPORATION_RATE = 0.3
Q = 100.0  # Pheromone deposit constant


# --- 3. Cost & Heuristic Functions ---
def evaluate_schedule(assignment):
    """Calculates execution time per server and returns makespan + imbalance penalty."""
    server_loads = [0.0] * NUM_SERVERS

    for task_idx, server_idx in enumerate(assignment):
        workload = TASKS[task_idx][1]
        speed = SERVERS[server_idx][1]
        server_loads[server_idx] += workload / speed

    makespan = max(server_loads)
    avg_load = sum(server_loads) / NUM_SERVERS
    # Standard deviation measures how unevenly tasks are distributed
    imbalance = (
        sum((load - avg_load) ** 2 for load in server_loads) / NUM_SERVERS
    ) ** 0.5

    # Combined cost: minimize peak completion time and load variance
    total_cost = makespan + (0.5 * imbalance)
    return total_cost, makespan, server_loads


def select_server(task_idx, current_loads, pheromones):
    """Probabilistically selects a server using pheromone trails and server availability."""
    workload = TASKS[task_idx][1]
    probabilities = []

    for s in range(NUM_SERVERS):
        tau = pheromones[task_idx][s] ** ALPHA

        # Heuristic: inverse of projected execution time on server s
        projected_time = current_loads[s] + (workload / SERVERS[s][1])
        eta = (1.0 / projected_time) ** BETA

        probabilities.append(tau * eta)

    total_prob = sum(probabilities)
    r = random.uniform(0, total_prob)
    cumulative = 0.0

    for s, prob in enumerate(probabilities):
        cumulative += prob
        if r <= cumulative:
            return s

    return NUM_SERVERS - 1


# --- 4. Main ACO Load Balancing Loop ---
def run_aco_load_balancing():
    # Initialize pheromone matrix [task][server] with uniform small values
    pheromones = [[1.0 for _ in range(NUM_SERVERS)] for _ in range(NUM_TASKS)]

    best_assignment = None
    best_cost = float("inf")
    best_makespan = float("inf")
    best_loads = None

    for iteration in range(1, ITERATIONS + 1):
        ant_solutions = []

        # Each ant constructs a complete task-to-server assignment
        for _ in range(NUM_ANTS):
            assignment = []
            current_loads = [0.0] * NUM_SERVERS

            for task_idx in range(NUM_TASKS):
                chosen_server = select_server(
                    task_idx, current_loads, pheromones
                )
                assignment.append(chosen_server)

                # Update ant's local view of server load
                current_loads[chosen_server] += (
                    TASKS[task_idx][1] / SERVERS[chosen_server][1]
                )

            cost, makespan, server_loads = evaluate_schedule(assignment)
            ant_solutions.append((assignment, cost))

            if cost < best_cost:
                best_cost = cost
                best_makespan = makespan
                best_assignment = assignment[:]
                best_loads = server_loads[:]

        # Pheromone Evaporation
        for t in range(NUM_TASKS):
            for s in range(NUM_SERVERS):
                pheromones[t][s] *= 1.0 - EVAPORATION_RATE

        # Pheromone Deposit (better load-balanced schedules deposit more pheromone)
        for assignment, cost in ant_solutions:
            deposit = Q / cost
            for task_idx, server_idx in enumerate(assignment):
                pheromones[task_idx][server_idx] += deposit

        if iteration % 15 == 0:
            print(
                f"Iteration {iteration}/{ITERATIONS} | Best Cost: {best_cost:.4f} | Makespan: {best_makespan:.2f}s"
            )

    return best_assignment, best_makespan, best_loads


# --- 5. Execution & Output ---
if __name__ == "__main__":
    assignment, makespan, loads = run_aco_load_balancing()

    print("\n== Optimal Load Balanced Schedule ==")
    server_tasks = {s: [] for s in range(NUM_SERVERS)}

    for task_idx, server_idx in enumerate(assignment):
        task_name, workload = TASKS[task_idx]
        server_tasks[server_idx].append(f"{task_name} ({workload} MI)")

    for s in range(NUM_SERVERS):
        server_name, speed = SERVERS[s]
        print(
            f"{server_name} ({speed} MIPS) | Exec Time: {loads[s]:.2f}s | Tasks: {', '.join(server_tasks[s])}"
        )

    print(f"\nTotal Makespan (Peak Server Time): {makespan:.2f}s")

