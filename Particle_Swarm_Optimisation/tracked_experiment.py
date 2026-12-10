import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from particle_swarm import ParticleSwarmScheduling

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics import calculate_metrics

# ==================================================
# 1. GENERATE A FIXED DATASET
# ==================================================

seed = 200

while True:
    rng = np.random.default_rng(seed)

    processing_times = [37, 100, 22, 58, 91, 54, 80, 63, 87, 72, 84, 57, 62, 23, 69, 59, 93, 90, 67, 97, 28, 56, 43, 60, 99, 24, 77, 10, 90, 81, 38, 33, 31, 18, 84, 29, 96, 31, 15, 48, 42, 83, 72, 15, 36, 27, 91, 56, 89, 39]


    total_time = np.sum(processing_times)

    if total_time % 4 != 0:
        break

    seed += 1

num_machines = 4

lower_bound = int(np.ceil(total_time / num_machines))

print("DATASET INFORMATION")
print("-------------------")
print("Dataset seed:", seed)
print("Number of jobs:", len(processing_times))
print("Number of machines:", num_machines)
print("Total processing time:", total_time)
print("Theoretical lower bound:", lower_bound)
print("Processing times:", processing_times)


# ==================================================
# 2. RUN PSO 20 TIMES
# ==================================================

results = []
convergence_data = []

for run in range(20):

    pso = ParticleSwarmScheduling(
        processing_times=processing_times,
        num_machines=num_machines,
        num_particles=30,
        max_iterations=200,
        seed=run
    )

    result = pso.optimize()

    convergence_data.append(
        result["convergence"]
    )

    improvements = result["improvement_iterations"]

    results.append({
        "Run": run + 1,
        "Initial_Best": result["initial_best"],
        "Final_Best": result["best_makespan"],
        "Optimal": result["best_makespan"] == lower_bound,
        "Improvement_Count": len(improvements),
        "First_Improvement": (
            improvements[0]+1 if improvements else None
        ),
        "Execution_Time": result["execution_time"]
    })


# ==================================================
# 3. DISPLAY RESULTS
# ==================================================

df = pd.DataFrame(results)

print("\nINDIVIDUAL RUN RESULTS")
print("----------------------")
print(df.to_string(index=False))

print("\nPERFORMANCE SUMMARY")
print("-------------------")

print("Best makespan:", df["Final_Best"].min())
print("Average makespan:", df["Final_Best"].mean())
print("Worst makespan:", df["Final_Best"].max())
print("Standard deviation:", df["Final_Best"].std())
print("Optimal runs:", df["Optimal"].sum(), "/ 20")

print(
    "Average execution time:",
    df["Execution_Time"].mean()
)

print(
    "Average number of improvements:",
    df["Improvement_Count"].mean()
)


# ==================================================
# 4. SAVE RESULTS
# ==================================================

df.to_csv("tracked_pso_results.csv", index=False)

convergence_df = pd.DataFrame(
    np.array(convergence_data).T,
    columns=[f"Run_{i+1}" for i in range(20)]
)

convergence_df.index.name = "Iteration"

convergence_df.to_csv(
    "pso_convergence_data.csv"
)


# ==================================================
# 5. PLOT CONVERGENCE
# ==================================================

mean_convergence = convergence_df.mean(axis=1)

plt.figure(figsize=(10, 6))

plt.plot(
    range(200),
    convergence_data[0],
    label="Run 1",
    alpha=0.8
)

plt.plot(
    range(200),
    mean_convergence,
    label="Average of 20 runs",
    linewidth=2
)

plt.axhline(
    y=lower_bound,
    linestyle="--",
    label="Theoretical lower bound"
)

plt.xlabel("Iteration")
plt.ylabel("Best Makespan")
plt.title("PSO Convergence – 50 Jobs, 4 Machines")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "pso_tracked_convergence.png",
    dpi=300
)

plt.show()

print("\nAll experimental results saved.")

calculate_metrics(
    processing_times=processing_times,
    num_machines=pso.num_machines,
    best_makespan=pso.gbest_fitness,
    initial_best=pso.initial_best,
    algorithm="Particle Swarm Optimization"
)