from particle_swarm import ParticleSwarmScheduling
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics import calculate_metrics
# ==========================================================
# CONFIGURATION
# ==========================================================

processing_times = [8, 5, 12, 7, 10, 4]

NUM_PARTICLES = 3
NUM_ITERATIONS = 2

pso = ParticleSwarmScheduling(
    processing_times=processing_times,
    num_machines=3,
    num_particles=NUM_PARTICLES,
    max_iterations=NUM_ITERATIONS,
    seed=42
)

# ==========================================================
# DEMONSTRATION: MANUAL PSO EXECUTION WITH TRACE
# ==========================================================

print("\nPROCESSING TIMES")
print("----------------")
for i, t in enumerate(processing_times):
    print(f"J{i+1}: {t}")

print("\nINITIAL PARTICLE POSITIONS")
print("--------------------------")
print(np.round(pso.positions, 4))

print("\nINITIAL VELOCITIES")
print("------------------")
print(np.round(pso.velocities, 4))


for iteration in range(NUM_ITERATIONS):

    print("\n")
    print("=" * 75)
    print(f"                         ITERATION {iteration + 1}")
    print("=" * 75)

    previous_best = pso.gbest_fitness

    # ------------------------------------------------------
    # STEP 1: EVALUATE EVERY PARTICLE
    # ------------------------------------------------------

    print("\n1. PARTICLE POSITION (X), ALLOCATION AND FITNESS")
    print("-" * 75)

    for i in range(NUM_PARTICLES):

        # Current position
        x = pso.positions[i].copy()

        # Decode and evaluate
        sequence = pso.decode_position(x)

        fitness, allocation, loads = pso.evaluate(x)

        print(f"\nPARTICLE {i+1}")

        print("\nX (Random Keys):")
        print(np.round(x, 4))

        print("\nDecoded Job Sequence:")
        print([f"J{j+1}" for j in sequence])

        print("\nMachine Allocation:")

        for m in range(pso.num_machines):

            jobs = [
                f"J{j+1}" for j in allocation[m]
            ]

            print(
                f"Machine {m+1}: {jobs} "
                f"| Load = {loads[m]}"
            )

        print("\nFitness (Makespan):", fitness)

        # --------------------------------------------------
        # UPDATE PERSONAL BEST
        # --------------------------------------------------

        if fitness < pso.pbest_fitness[i]:

            pso.pbest_fitness[i] = fitness

            pso.pbest_positions[i] = x.copy()

        # --------------------------------------------------
        # UPDATE GLOBAL BEST
        # --------------------------------------------------

        if fitness < pso.gbest_fitness:

            pso.gbest_fitness = fitness

            pso.gbest_position = x.copy()

            pso.gbest_schedule = [
                jobs.copy() for jobs in allocation
            ]

    # Record initial best
    if iteration == 0:
        pso.initial_best = pso.gbest_fitness

    # Record genuine improvements after initial population
    if iteration > 0 and pso.gbest_fitness < previous_best:

        pso.improvement_iterations.append(iteration)

    pso.convergence_history.append(pso.gbest_fitness)

    # ------------------------------------------------------
    # STEP 2: DISPLAY PERSONAL BESTS
    # ------------------------------------------------------

    print("\n\n2. PERSONAL BEST (pBest) FOR ALL PARTICLES")
    print("-" * 75)

    for i in range(NUM_PARTICLES):

        print(f"\nParticle {i+1}")

        print("pBest Fitness:", pso.pbest_fitness[i])

        print(
            "pBest Position:",
            np.round(pso.pbest_positions[i], 4)
        )

    # ------------------------------------------------------
    # STEP 3: DISPLAY GLOBAL BEST
    # ------------------------------------------------------

    print("\n\n3. GLOBAL BEST (gBest)")
    print("-" * 75)

    print("gBest Fitness:", pso.gbest_fitness)

    print(
        "gBest Position:",
        np.round(pso.gbest_position, 4)
    )

    print("\ngBest Allocation:")

    for m, jobs in enumerate(pso.gbest_schedule):

        print(
            f"Machine {m+1}: "
            f"{[f'J{j+1}' for j in jobs]}"
        )

    # ------------------------------------------------------
    # STEP 4: VELOCITY UPDATE
    # ------------------------------------------------------

    r1 = pso.rng.random(
        (NUM_PARTICLES, pso.num_jobs)
    )

    r2 = pso.rng.random(
        (NUM_PARTICLES, pso.num_jobs)
    )

    cognitive = pso.c1 * r1 * (
        pso.pbest_positions - pso.positions
    )

    social = pso.c2 * r2 * (
        pso.gbest_position - pso.positions
    )

    pso.velocities = (
        pso.w * pso.velocities
        + cognitive
        + social
    )

    print("\n\n4. UPDATED VELOCITIES")
    print("-" * 75)

    print(np.round(pso.velocities, 4))

    # ------------------------------------------------------
    # STEP 5: POSITION UPDATE
    # ------------------------------------------------------

    pso.positions += pso.velocities

    pso.positions = np.clip(
        pso.positions, 0, 1
    )

    print("\n\n5. UPDATED POSITIONS (NEXT ITERATION)")
    print("-" * 75)

    print(np.round(pso.positions, 4))


# ==========================================================
# FINAL RESULT
# ==========================================================

print("\n")
print("=" * 75)
print("                         FINAL PSO RESULT")
print("=" * 75)

print("\nInitial Best:", pso.initial_best)

print("Final Best:", pso.gbest_fitness)

print(
    "Improvement Iterations:",
    pso.improvement_iterations
)

print(
    "Number of Improvements:",
    len(pso.improvement_iterations)
)

print("\nFinal Best Schedule:")

for i, jobs in enumerate(pso.gbest_schedule):

    print(
        f"Machine {i+1}: "
        f"{[f'J{j+1}' for j in jobs]}"
    )

print("\nConvergence History:")
print(pso.convergence_history)


calculate_metrics(
    processing_times=processing_times,
    num_machines=pso.num_machines,
    best_makespan=pso.gbest_fitness,
    initial_best=pso.initial_best,
    algorithm="Particle Swarm Optimization"
)