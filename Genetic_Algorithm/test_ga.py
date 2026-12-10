
from algorithms import GeneticAlgorithmScheduling
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics import calculate_metrics

# ==========================================================
# CONFIGURATION
# ==========================================================

processing_times = [8, 5, 12, 7, 10, 4]

POPULATION_SIZE = 5
NUM_GENERATIONS = 2

ga = GeneticAlgorithmScheduling(
    processing_times=processing_times,
    num_machines=3,
    population_size=POPULATION_SIZE,
    max_generations=NUM_GENERATIONS,
    crossover_prob=0.8,
    mutation_prob=0.1,
    elite_size=2,
    seed=42
)

# ==========================================================
# HELPER FUNCTION: DISPLAY JOB NAMES
# ==========================================================

def job_names(chromosome):

    return [f"J{job+1}" for job in chromosome]


# ==========================================================
# INITIALIZE POPULATION
# ==========================================================

ga.initialize_population()

initial_best = None
improvement_generations = []

print("\nPROCESSING TIMES")
print("----------------")

for i, t in enumerate(processing_times):
    print(f"J{i+1}: {t}")

print("\nGA CONFIGURATION")
print("----------------")

print("Population Size:", POPULATION_SIZE)
print("Number of Generations:", NUM_GENERATIONS)
print("Selection: Rank-Based Selection")
print("Crossover: Order Crossover")
print("Mutation: Swap Mutation")
print("Crossover Probability:", ga.crossover_prob)
print("Mutation Probability:", ga.mutation_prob)
print("Elitism:", ga.elite_size)

print("\nINITIAL POPULATION")
print("------------------")

for i, chromosome in enumerate(ga.population):

    print(
        f"Chromosome {i+1}:",
        job_names(chromosome)
    )


# ==========================================================
# MANUAL GA EXECUTION WITH TRACE
# ==========================================================

for generation in range(NUM_GENERATIONS):

    print("\n")
    print("=" * 75)
    print(f"                         GENERATION {generation+1}")
    print("=" * 75)

    previous_best = ga.best_fitness

    fitness_values = []
    schedules = []
    loads_list = []

    # ------------------------------------------------------
    # STEP 1: EVALUATE EVERY CHROMOSOME
    # ------------------------------------------------------

    print("\n1. CHROMOSOME, ALLOCATION AND FITNESS")
    print("-" * 75)

    for i, chromosome in enumerate(ga.population):

        fitness, allocation, loads = ga.evaluate(
            chromosome
        )

        fitness_values.append(fitness)
        schedules.append(allocation)
        loads_list.append(loads)

        print(f"\nCHROMOSOME {i+1}")

        print("\nChromosome (Job Sequence):")
        print(job_names(chromosome))

        print("\nInternal Representation:")
        print(chromosome)

        print("\nMachine Allocation:")

        for m in range(ga.num_machines):

            print(
                f"Machine {m+1}: "
                f"{job_names(allocation[m])} "
                f"| Load = {loads[m]}"
            )

        print("\nFitness (Makespan):", fitness)

    # ------------------------------------------------------
    # STEP 2: FIND GENERATION BEST AND OVERALL BEST
    # ------------------------------------------------------

    best_index = int(np.argmin(fitness_values))

    current_best = fitness_values[best_index]

    if current_best < ga.best_fitness:

        ga.best_fitness = current_best

        ga.best_chromosome = (
            ga.population[best_index].copy()
        )

        ga.best_schedule = [
            jobs.copy()
            for jobs in schedules[best_index]
        ]

        ga.best_loads = loads_list[best_index].copy()

    if generation == 0:

        initial_best = ga.best_fitness

    if (
        generation > 0
        and ga.best_fitness < previous_best
    ):

        improvement_generations.append(
            generation + 1
        )

    ga.convergence_history.append(
        ga.best_fitness
    )

    print("\n\n2. GENERATION BEST AND OVERALL BEST")
    print("-" * 75)

    print(
        "Generation Best Chromosome:",
        best_index + 1
    )

    print(
        "Generation Best Fitness:",
        current_best
    )

    print(
        "Overall Best Fitness:",
        ga.best_fitness
    )

    print(
        "Overall Best Sequence:",
        job_names(ga.best_chromosome)
    )

    # ------------------------------------------------------
    # STEP 3: RANK-BASED SELECTION PROBABILITIES
    # ------------------------------------------------------

    sorted_indices = np.argsort(fitness_values)

    ranks = np.arange(
        POPULATION_SIZE, 0, -1
    )

    probabilities = ranks / np.sum(ranks)

    print("\n\n3. RANK-BASED SELECTION")
    print("-" * 75)

    print(
        f"{'Chromosome':<15}"
        f"{'Fitness':<12}"
        f"{'Rank':<10}"
        f"{'Weight':<10}"
        f"{'Probability':<15}"
    )

    for rank, index in enumerate(sorted_indices):

        print(
            f"{'C' + str(index+1):<15}"
            f"{fitness_values[index]:<12.2f}"
            f"{rank+1:<10}"
            f"{ranks[rank]:<10}"
            f"{probabilities[rank]*100:.2f}%"
        )

    # Do not create an unevaluated population
    # after the final generation.

    if generation == NUM_GENERATIONS - 1:

        print("\nMaximum generations reached.")
        print("No further reproduction is required.")

        break

    # ------------------------------------------------------
    # STEP 4: ELITISM
    # ------------------------------------------------------

    print("\n\n4. ELITISM")
    print("-" * 75)

    new_population = []

    for index in sorted_indices[:ga.elite_size]:

        elite = ga.population[index].copy()

        new_population.append(elite)

        print(
            f"Preserved Chromosome {index+1}:",
            job_names(elite)
        )

        print(
            "Fitness:",
            fitness_values[index]
        )

    # ------------------------------------------------------
    # STEP 5: PARENT SELECTION
    # ------------------------------------------------------

    pair_number = 1

    while len(new_population) < POPULATION_SIZE:

        print("\n\n5. PARENT SELECTION")
        print("-" * 75)

        print("Parent Pair:", pair_number)

        # Select parents using rank probabilities

        parent1_index = ga.rng.choice(
            sorted_indices,
            p=probabilities
        )

        parent2_index = ga.rng.choice(
            sorted_indices,
            p=probabilities
        )

        parent1 = ga.population[
            parent1_index
        ].copy()

        parent2 = ga.population[
            parent2_index
        ].copy()

        print(
            f"\nParent 1 (C{parent1_index+1}):",
            job_names(parent1)
        )

        print(
            "Parent 1 Fitness:",
            fitness_values[parent1_index]
        )

        print(
            f"\nParent 2 (C{parent2_index+1}):",
            job_names(parent2)
        )

        print(
            "Parent 2 Fitness:",
            fitness_values[parent2_index]
        )

        # --------------------------------------------------
        # STEP 6: ORDER CROSSOVER
        # --------------------------------------------------

        print("\n\n6. ORDER CROSSOVER (OX)")
        print("-" * 75)

        crossover_random = ga.rng.random()

        print(
            "Random Value:",
            round(crossover_random, 4)
        )

        print(
            "Crossover Probability:",
            ga.crossover_prob
        )

        if crossover_random <= ga.crossover_prob:

            n = ga.num_jobs

            left, right = sorted(
                ga.rng.choice(
                    n,
                    size=2,
                    replace=False
                )
            )

            print("\nCrossover Performed: YES")

            print(
                "Crossover Positions (0-based):",
                left, right
            )

            print(
                "Crossover Positions (1-based):",
                left+1, right+1
            )

            def create_child(p1, p2):

                child = np.full(
                    n, -1, dtype=int
                )

                # Copy segment from first parent

                child[left:right+1] = (
                    p1[left:right+1]
                )

                print(
                    "\nCopied Segment:",
                    job_names(
                        p1[left:right+1]
                    )
                )

                print(
                    "Partial Child:",
                    [
                        f"J{j+1}" if j != -1
                        else "_"
                        for j in child
                    ]
                )

                # Collect missing jobs from
                # second parent in circular order

                fill_values = [

                    p2[(right+1+i) % n]

                    for i in range(n)

                    if p2[(right+1+i) % n]
                    not in child
                ]

                # Find empty positions

                fill_positions = [

                    (right+1+i) % n

                    for i in range(n)

                    if child[
                        (right+1+i) % n
                    ] == -1
                ]

                print(
                    "Remaining Jobs:",
                    job_names(fill_values)
                )

                print(
                    "Empty Positions (0-based):",
                    fill_positions
                )

                # Fill empty positions

                for pos, job in zip(
                    fill_positions,
                    fill_values
                ):

                    child[pos] = job

                return child

            print("\nCreating Child 1:")

            child1 = create_child(
                parent1, parent2
            )

            print("\nCreating Child 2:")

            child2 = create_child(
                parent2, parent1
            )

        else:

            print("\nCrossover Performed: NO")

            child1 = parent1.copy()
            child2 = parent2.copy()

        print(
            "\nChild 1 After Crossover:",
            job_names(child1)
        )

        print(
            "Child 2 After Crossover:",
            job_names(child2)
        )

        # --------------------------------------------------
        # STEP 7: SWAP MUTATION
        # --------------------------------------------------

        print("\n\n7. SWAP MUTATION")
        print("-" * 75)

        def traced_mutation(child, child_number):

            child = child.copy()

            print(f"\nCHILD {child_number}")

            print(
                "Before Mutation:",
                job_names(child)
            )

            mutation_random = ga.rng.random()

            print(
                "Random Value:",
                round(mutation_random, 4)
            )

            print(
                "Mutation Probability:",
                ga.mutation_prob
            )

            if mutation_random < ga.mutation_prob:

                i, j = ga.rng.choice(
                    ga.num_jobs,
                    size=2,
                    replace=False
                )

                print("Mutation Performed: YES")

                print(
                    "Swapping Positions (1-based):",
                    i+1, j+1
                )

                print(
                    "Swapping Jobs:",
                    f"J{child[i]+1}",
                    "and",
                    f"J{child[j]+1}"
                )

                child[i], child[j] = (
                    child[j],
                    child[i]
                )

            else:

                print("Mutation Performed: NO")

            print(
                "After Mutation:",
                job_names(child)
            )

            return child

        child1 = traced_mutation(child1, 1)

        child2 = traced_mutation(child2, 2)

        # --------------------------------------------------
        # ADD CHILDREN TO NEW POPULATION
        # --------------------------------------------------

        new_population.append(child1)

        if len(new_population) < POPULATION_SIZE:

            new_population.append(child2)

        pair_number += 1

    # ------------------------------------------------------
    # STEP 8: DISPLAY NEW POPULATION
    # ------------------------------------------------------

    ga.population = new_population

    print("\n\n8. NEW POPULATION (NEXT GENERATION)")
    print("-" * 75)

    for i, chromosome in enumerate(ga.population):

        chromosome_type = (
            "Elite"
            if i < ga.elite_size
            else "Offspring"
        )

        print(
            f"Chromosome {i+1}: "
            f"{job_names(chromosome)} "
            f"| {chromosome_type}"
        )


# ==========================================================
# FINAL RESULT
# ==========================================================

print("\n")
print("=" * 75)
print("                         FINAL GA RESULT")
print("=" * 75)

print("\nInitial Best:", initial_best)

print("Final Best:", ga.best_fitness)

print(
    "Improvement Generations:",
    improvement_generations
)

print(
    "Number of Improvements:",
    len(improvement_generations)
)

print(
    "\nBest Job Sequence:",
    job_names(ga.best_chromosome)
)

print("\nFinal Best Schedule:")
print("--------------------")

for i, jobs in enumerate(ga.best_schedule):

    print(
        f"Machine {i+1}: "
        f"{job_names(jobs)} "
        f"| Load = {ga.best_loads[i]}"
    )

print("\nFinal Makespan:", ga.best_fitness)

print("\nConvergence History:")
print(ga.convergence_history)

# ==========================================================
# THEORETICAL LOWER BOUND
# ==========================================================

lower_bound = max(
    max(processing_times),
    int(np.ceil(
        sum(processing_times) / ga.num_machines
    ))
)

print("\nTheoretical Lower Bound:", lower_bound)

if ga.best_fitness == lower_bound:

    print("Optimal Schedule Achieved!")

else:

    print(
        "Gap from Lower Bound:",
        ga.best_fitness - lower_bound
    )

# ==========================================================
# VALIDATE FINAL SCHEDULE
# ==========================================================

all_jobs = [
    job
    for machine in ga.best_schedule
    for job in machine
]

valid_schedule = (
    sorted(all_jobs)
    == list(range(ga.num_jobs))
)

print("\nSchedule Validation:")
print("Every Job Assigned Exactly Once:", valid_schedule)

print(
    "Makespan Matches Maximum Load:",
    ga.best_fitness == max(ga.best_loads)
)

print("\nDemonstration Completed Successfully.")


calculate_metrics(
    processing_times=processing_times,
    num_machines=ga.num_machines,
    best_makespan=ga.best_fitness,
    initial_best=initial_best,
    algorithm="Genetic Algorithm"
)