import random

# --- 1. Problem Setup ---
# Tasks defined as (Task_ID, Duration_in_Hours)
TASKS = [
    ("Task_A", 4),
    ("Task_B", 2),
    ("Task_C", 7),
    ("Task_D", 5),
    ("Task_E", 3),
    ("Task_F", 6),
    ("Task_G", 4),
    ("Task_H", 8),
    ("Task_I", 2),
    ("Task_J", 5),
]

NUM_WORKERS = 3  # Number of parallel machines or employees
MAX_HOURS_PER_WORKER = 16  # Soft constraint limit

# GA Hyperparameters
POPULATION_SIZE = 50
GENERATIONS = 100
MUTATION_RATE = 0.1
CROSSOVER_RATE = 0.8
ELITISM_COUNT = 2


# --- 2. Chromosome Representation ---
# A chromosome is a list where index = task index, and value = assigned worker ID (0 to NUM_WORKERS-1)
def create_individual():
    return [random.randint(0, NUM_WORKERS - 1) for _ in range(len(TASKS))]


# --- 3. Fitness Function ---
def calculate_fitness(individual):
    worker_loads = [0] * NUM_WORKERS

    # Sum task durations per worker
    for task_idx, worker_id in enumerate(individual):
        worker_loads[worker_id] += TASKS[task_idx][1]

    # Objective 1: Minimize makespan (the maximum hours worked by any single worker)
    makespan = max(worker_loads)

    # Objective 2: Apply penalty if any worker exceeds MAX_HOURS_PER_WORKER
    overload_penalty = sum(
        max(0, load - MAX_HOURS_PER_WORKER) * 10 for load in worker_loads
    )

    # Since GA maximizes fitness, we invert the cost (makespan + penalties)
    total_cost = makespan + overload_penalty
    return 1.0 / (1.0 + total_cost)


# --- 4. Genetic Operators ---
def tournament_selection(population, fitnesses, k=3):
    selected = random.sample(list(zip(population, fitnesses)), k)
    return max(selected, key=lambda item: item[1])[0]


def crossover(parent1, parent2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, len(TASKS) - 1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        return child1, child2
    return parent1[:], parent2[:]


def mutate(individual):
    for i in range(len(individual)):
        if random.random() < MUTATION_RATE:
            individual[i] = random.randint(0, NUM_WORKERS - 1)
    return individual


# --- 5. Main GA Loop ---
def run_genetic_algorithm():
    population = [create_individual() for _ in range(POPULATION_SIZE)]

    for generation in range(GENERATIONS):
        fitnesses = [calculate_fitness(ind) for ind in population]

        # Sort population by fitness (descending) for elitism
        sorted_pop = [
            ind
            for _, ind in sorted(
                zip(fitnesses, population), key=lambda pair: pair[0], reverse=True
            )
        ]

        # Preserve top individuals
        next_generation = sorted_pop[:ELITISM_COUNT]

        # Generate remaining offspring
        while len(next_generation) < POPULATION_SIZE:
            parent1 = tournament_selection(population, fitnesses)
            parent2 = tournament_selection(population, fitnesses)

            child1, child2 = crossover(parent1, parent2)
            next_generation.append(mutate(child1))
            if len(next_generation) < POPULATION_SIZE:
                next_generation.append(mutate(child2))

        population = next_generation

    # Extract best solution
    final_fitnesses = [calculate_fitness(ind) for ind in population]
    best_schedule = max(
        zip(population, final_fitnesses), key=lambda item: item[1]
    )[0]
    return best_schedule


# --- 6. Execution & Output ---
if __name__ == "__main__":
    best = run_genetic_algorithm()

    print("Optimized Schedule:")
    worker_schedules = {w: [] for w in range(NUM_WORKERS)}
    worker_hours = {w: 0 for w in range(NUM_WORKERS)}

    for task_idx, worker_id in enumerate(best):
        task_name, duration = TASKS[task_idx]
        worker_schedules[worker_id].append(f"{task_name} ({duration}h)")
        worker_hours[worker_id] += duration

    for w in range(NUM_WORKERS):
        print(
            f"Worker {w + 1} [Total: {worker_hours[w]}h]: {', '.join(worker_schedules[w])}"
        )

