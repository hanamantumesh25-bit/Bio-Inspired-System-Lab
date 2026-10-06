import numpy as np

# 1. Define the Traffic Environment
START = np.array([0.0, 0.0])
END = np.array([10.0, 10.0])

# Traffic hotspots: [X, Y, Radius, Congestion Penalty Factor]
HOTSPOTS = [
    {"pos": np.array([3.0, 3.0]), "radius": 2.0, "penalty": 15.0},
    {"pos": np.array([7.0, 6.0]), "radius": 1.5, "penalty": 20.0}
]

NUM_WAYPOINTS = 3  # Number of internal decision points along the route
DIMENSIONS = NUM_WAYPOINTS * 2  # Each waypoint has X and Y coordinates

# 2. Fitness Function (Calculate Total Route Cost)
def calculate_fitness(route_vector):
    # Reshape 1D swarm particle into 2D waypoints
    waypoints = route_vector.reshape((NUM_WAYPOINTS, 2))
    
    # Construct full path: Start -> Waypoints -> End
    full_path = np.vstack([START, waypoints, END])
    
    total_cost = 0.0
    
    # Calculate costs between each consecutive segment
    for i in range(len(full_path) - 1):
        p1 = full_path[i]
        p2 = full_path[i+1]
        
        # Segment 1: Distance Cost (Euclidean distance)
        dist = np.linalg.norm(p2 - p1)
        total_cost += dist
        
        # Segment 2: Congestion Penalty (Check midpoint of segment for simplicity)
        midpoint = (p1 + p2) / 2.0
        for hotspot in HOTSPOTS:
            dist_to_hotspot = np.linalg.norm(midpoint - hotspot["pos"])
            if dist_to_hotspot < hotspot["radius"]:
                # Higher penalty closer to the center of the congestion
                intensity = (hotspot["radius"] - dist_to_hotspot) / hotspot["radius"]
                total_cost += intensity * hotspot["penalty"]
                
    return total_cost

# 3. PSO Parameters
NUM_PARTICLES = 30
MAX_ITERATIONS = 100
W = 0.5   # Inertia weight
C1 = 1.5  # Cognitive coefficient (personal best influence)
C2 = 1.5  # Social coefficient (global best influence)

# Bounds for the search space (X and Y coordinates between 0 and 10)
MIN_BOUND = 0.0
MAX_BOUND = 10.0

# 4. Initialize the Swarm
# Particle positions represent coordinates of the internal waypoints
positions = np.random.uniform(MIN_BOUND, MAX_BOUND, (NUM_PARTICLES, DIMENSIONS))
velocities = np.random.uniform(-1.0, 1.0, (NUM_PARTICLES, DIMENSIONS))

# Track personal and global milestones
personal_best_positions = np.copy(positions)
personal_best_scores = np.array([calculate_fitness(p) for p in positions])

global_best_index = np.argmin(personal_best_scores)
global_best_position = np.copy(personal_best_positions[global_best_index])
global_best_score = personal_best_scores[global_best_index]

# 5. Optimization Loop
for iteration in range(MAX_ITERATIONS):
    for i in range(NUM_PARTICLES):
        # Generate random coefficients
        r1 = np.random.rand(DIMENSIONS)
        r2 = np.random.rand(DIMENSIONS)
        
        # Update Velocity
        cognitive_velocity = C1 * r1 * (personal_best_positions[i] - positions[i])
        social_velocity = C2 * r2 * (global_best_position - positions[i])
        velocities[i] = W * velocities[i] + cognitive_velocity + social_velocity
        
        # Update Position
        positions[i] += velocities[i]
        
        # Enforce map boundary constraints
        positions[i] = np.clip(positions[i], MIN_BOUND, MAX_BOUND)
        
        # Evaluate fitness
        current_score = calculate_fitness(positions[i])
        
        # Update Personal Best
        if current_score < personal_best_scores[i]:
            personal_best_scores[i] = current_score
            personal_best_positions[i] = np.copy(positions[i])
            
            # Update Global Best
            if current_score < global_best_score:
                global_best_score = current_score
                global_best_position = np.copy(positions[i])
                
    # Optional printout to track convergence progress
    if (iteration + 1) % 20 == 0:
        print(f"Iteration {iteration + 1}/{MAX_ITERATIONS} | Best Route Cost: {global_best_score:.4f}")

# 6. Output Optimal Results
optimized_waypoints = global_best_position.reshape((NUM_WAYPOINTS, 2))
print("\n=== Optimization Complete ===")
print(f"Optimized Route Total Cost: {global_best_score:.2f}")
print("Start Node:", START)
for idx, wp in enumerate(optimized_waypoints, start=1):
    print(f"Waypoint {idx}: X={wp[0]:.2f}, Y={wp[1]:.2f}")
print("End Node:", END)
