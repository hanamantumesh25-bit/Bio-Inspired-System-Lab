import itertools
import numpy as np
import pandas as pd

# Step 1: Define genes
genes = ["Gene_A", "Gene_B", "Gene_C", "Gene_D", "Gene_E"]

# Step 2: Simulate single-gene deletion fitness
single_fitness = {
    "Gene_A": 0.85,
    "Gene_B": 0.90,
    "Gene_C": 0.70,
    "Gene_D": 0.95,
    "Gene_E": 0.80
}

# Step 3: Generate all double-gene combinations
combinations = list(itertools.combinations(genes, 2))

# Step 4: Simulate observed double-mutant fitness
double_fitness = {
    ("Gene_A", "Gene_B"): 0.60,
    ("Gene_A", "Gene_C"): 0.40,
    ("Gene_A", "Gene_D"): 0.78,
    ("Gene_A", "Gene_E"): 0.50,
    ("Gene_B", "Gene_C"): 0.35,
    ("Gene_B", "Gene_D"): 0.82,
    ("Gene_B", "Gene_E"): 0.65,
    ("Gene_C", "Gene_D"): 0.55,
    ("Gene_C", "Gene_E"): 0.30,
    ("Gene_D", "Gene_E"): 0.72
}

# Step 5: Analyze genetic interactions
results = []

for gene1, gene2 in combinations:

    expected = single_fitness[gene1] * single_fitness[gene2]
    observed = double_fitness[(gene1, gene2)]

    interaction_score = observed - expected

    if interaction_score < -0.05:
        interaction = "Negative Interaction"
    elif interaction_score > 0.05:
        interaction = "Positive Interaction"
    else:
        interaction = "No Significant Interaction"

    results.append({
        "Gene 1": gene1,
        "Gene 2": gene2,
        "Expected Fitness": round(expected, 3),
        "Observed Fitness": round(observed, 3),
        "Interaction Score": round(interaction_score, 3),
        "Interaction": interaction
    })

# Step 6: Display results
df = pd.DataFrame(results)

print("\nCOMBINATORIAL GENETIC INTERACTION SCREEN")
print("=" * 70)
print(df.to_string(index=False))

# Step 7: Identify significant interactions
print("\nDetected Genetic Interactions:")

for _, row in df.iterrows():
    if row["Interaction"] != "No Significant Interaction":
        print(
            row["Gene 1"], "+", row["Gene 2"],
            ":", row["Interaction"]
        )

