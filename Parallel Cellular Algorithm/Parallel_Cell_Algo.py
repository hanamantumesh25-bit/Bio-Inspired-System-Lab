import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor


# 1. INPUT GENERATION: Create a synthetic variant library
def generate_variant_library(num_variants=1000, seed=42):
    """Generates variants with true underlying fitness effects (log2 growth rate)."""
    rng = np.random.default_rng(seed)

    # Simulate realistic distribution: ~60% neutral, ~30% deleterious, ~10% beneficial
    effects = np.concatenate([
        rng.normal(0.0, 0.08, int(num_variants * 0.60)),  # Neutral (WT-like)
        rng.normal(-1.5, 0.40, int(num_variants * 0.30)),  # Loss-of-function
        rng.normal(0.6, 0.15, int(num_variants * 0.10)),  # Gain-of-function
    ])
    rng.shuffle(effects)

    # First variant is explicitly Wild-Type (WT) reference
    effects[0] = 0.0
    variant_ids = ["WT"] + [f"var_{i:04d}" for i in range(1, num_variants)]

    return pd.DataFrame({
        "variant_id": variant_ids,
        "true_fitness": effects,
    })


# 2. PARALLEL EXECUTION (Worker Function): Simulate one cellular sub-population
def simulate_cell_thread(args):
    """Simulates stochastic cell division, bottlenecking, and NGS sampling for a variant."""
    variant_id, true_fitness, initial_cells, generations, read_depth, seed = args
    rng = np.random.default_rng(seed)

    # Pre-selection sequencing counts (Multinomial/Poisson sampling noise)
    pre_reads = rng.poisson(initial_cells * (read_depth / 1000))

    # Cellular growth over T generations: N_t = N_0 * 2^(generations * (1 + fitness))
    # Add biological noise (microenvironment fluctuations per thread)
    noisy_fitness = true_fitness + rng.normal(0, 0.05)
    growth_factor = max(0.0, 2 ** (generations * (1.0 + noisy_fitness)))

    # Stochastic cell survival/division via Poisson process
    final_cells = rng.poisson(initial_cells * growth_factor)

    return variant_id, pre_reads, final_cells


# 3. MAP-REDUCE PIPELINE: Orchestrate cells and aggregate NGS counts
def run_mave_simulation(
    num_variants=1000,
    coverage=500,  # Cells per variant (bottleneck control)
    generations=4,  # Selection duration
    seq_depth=1000,  # Average sequencing reads per variant
):
    library = generate_variant_library(num_variants)

    # Thread Allocation: Assign initial cells to each variant (Poisson-distributed MOI)
    rng = np.random.default_rng(123)
    library["initial_cells"] = rng.poisson(coverage, size=num_variants)

    # Prepare parallel tasks (each variant runs as an independent cellular thread)
    tasks = [
        (
            row.variant_id,
            row.true_fitness,
            row.initial_cells,
            generations,
            seq_depth,
            1000 + idx,
        )
        for idx, row in library.iterrows()
    ]

    # Parallel Execution across CPU cores (mirroring parallel cellular processing)
    with ProcessPoolExecutor() as executor:
        results = list(executor.map(simulate_cell_thread, tasks))

    res_df = pd.DataFrame(
        results, columns=["variant_id", "pre_reads", "final_cells"]
    )
    df = pd.merge(library, res_df, on="variant_id")

    # 4. STATE READOUT & REDUCTION: Pooled NGS Sequencing & Scoring
    # Post-selection sequencing samples proportionally from the final pooled cell population
    total_final_cells = df["final_cells"].sum()
    total_reads = num_variants * seq_depth
    cell_probabilities = df["final_cells"] / total_final_cells

    df["post_reads"] = rng.multinomial(total_reads, cell_probabilities)

    # Calculate Log2 Enrichment Score with pseudocount (+1) to prevent log(0)
    freq_pre = (df["pre_reads"] + 1) / (df["pre_reads"].sum() + num_variants)
    freq_post = (df["post_reads"] + 1) / (df["post_reads"].sum() + num_variants)

    df["raw_log2_enrichment"] = np.log2(freq_post / freq_pre)

    # Normalize relative to Wild-Type (WT = 0.0) and scale by generations
    wt_score = df.loc[df["variant_id"] == "WT", "raw_log2_enrichment"].values[0]
    df["functional_score"] = (
        df["raw_log2_enrichment"] - wt_score
    ) / generations

    return df


if __name__ == "__main__":
    results_df = run_mave_simulation(
        num_variants=1000, coverage=500, generations=4, seq_depth=1000
    )

    # Evaluate recovery accuracy against ground-truth variant effects
    correlation = results_df["true_fitness"].corr(
        results_df["functional_score"]
    )
    print(f"Pearson Correlation (True vs. Measured Score): {correlation:.4f}\n")
    print(
        results_df[[
            "variant_id",
            "true_fitness",
            "pre_reads",
            "post_reads",
            "functional_score",
        ]].head(10)
    )

