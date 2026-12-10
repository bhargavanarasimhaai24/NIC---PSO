import numpy as np
import time

from scheduling import schedule_jobs


class GeneticAlgorithmScheduling:

    def __init__(
        self,
        processing_times,
        num_machines=3,
        population_size=30,
        max_generations=200,
        crossover_prob=0.8,
        mutation_prob=0.1,
        elite_size=2,
        seed=None
    ):

        self.processing_times = processing_times
        self.num_jobs = len(processing_times)

        self.num_machines = num_machines
        self.population_size = population_size
        self.max_generations = max_generations

        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.elite_size = elite_size

        self.rng = np.random.default_rng(seed)

        self.population = []

        self.best_chromosome = None
        self.best_fitness = float("inf")
        self.best_schedule = None
        self.best_loads = None

        self.convergence_history = []

    # 1. Initialize population
    def initialize_population(self):

        self.population = []

        for _ in range(self.population_size):

            chromosome = self.rng.permutation(
                self.num_jobs
            )

            self.population.append(chromosome)

    # 2. Calculate chromosome fitness
    def evaluate(self, chromosome):

        makespan, schedule, loads = schedule_jobs(
            chromosome,
            self.processing_times,
            self.num_machines
        )

        return makespan, schedule, loads

    # 3. Rank-Based Selection
    def rank_based_selection(self, fitness_values):

        # Sort chromosomes from best to worst
        sorted_indices = np.argsort(fitness_values)

        # Assign higher weights to better chromosomes
        ranks = np.arange(
            self.population_size, 0, -1
        )

        # Calculate selection probabilities
        probabilities = ranks / np.sum(ranks)

        # Select a chromosome based on rank probability
        selected_index = self.rng.choice(
            sorted_indices,
            p=probabilities
        )

        return self.population[selected_index].copy()

    # 4. Order Crossover (OX)
    def crossover(self, parent1, parent2):

        if self.rng.random() > self.crossover_prob:
            return parent1.copy(), parent2.copy()

        n = self.num_jobs

        if n < 2:
            return parent1.copy(), parent2.copy()

        left, right = sorted(
            self.rng.choice(n, size=2, replace=False)
        )

        def create_child(p1, p2):

            child = np.full(n, -1, dtype=int)

            # Copy selected segment from first parent
            child[left:right + 1] = (
                p1[left:right + 1]
            )

            # Read second parent circularly
            # starting immediately after right boundary
            fill_values = [
                p2[(right + 1 + i) % n]
                for i in range(n)
                if p2[(right + 1 + i) % n]
                not in child
            ]

            # Fill remaining positions circularly
            fill_positions = [
                (right + 1 + i) % n
                for i in range(n)
                if child[(right + 1 + i) % n] == -1
            ]

            for pos, job in zip(
                fill_positions, fill_values
            ):
                child[pos] = job

            return child

        child1 = create_child(parent1, parent2)
        child2 = create_child(parent2, parent1)

        return child1, child2

    # 5. Swap Mutation
    def mutation(self, chromosome):

        chromosome = chromosome.copy()

        if (
            self.num_jobs >= 2
            and self.rng.random() < self.mutation_prob
        ):

            i, j = self.rng.choice(
                self.num_jobs,
                size=2,
                replace=False
            )

            chromosome[i], chromosome[j] = (
                chromosome[j],
                chromosome[i]
            )

        return chromosome

    # 6. Main GA Optimization
    def optimize(self):

        start_time = time.perf_counter()

        self.initialize_population()

        for generation in range(self.max_generations):

            fitness_values = []
            schedules = []
            loads_list = []

            # Evaluate current population
            for chromosome in self.population:

                fitness, schedule, loads = (
                    self.evaluate(chromosome)
                )

                fitness_values.append(fitness)
                schedules.append(schedule)
                loads_list.append(loads)

            # Find best chromosome in current generation
            best_index = int(np.argmin(fitness_values))

            current_best = fitness_values[best_index]

            # Update overall best solution
            if current_best < self.best_fitness:

                self.best_fitness = current_best

                self.best_chromosome = (
                    self.population[best_index].copy()
                )

                self.best_schedule = schedules[best_index]
                self.best_loads = loads_list[best_index]

            # Record convergence
            self.convergence_history.append(
                self.best_fitness
            )

            # Elitism: preserve best chromosomes
            sorted_indices = np.argsort(fitness_values)

            new_population = [
                self.population[i].copy()
                for i in sorted_indices[:self.elite_size]
            ]

            # Generate remaining population
            while len(new_population) < self.population_size:

                # Rank-based parent selection
                parent1 = self.rank_based_selection(
                    fitness_values
                )

                parent2 = self.rank_based_selection(
                    fitness_values
                )

                # Crossover
                child1, child2 = self.crossover(
                    parent1, parent2
                )

                # Mutation
                child1 = self.mutation(child1)
                child2 = self.mutation(child2)

                new_population.append(child1)

                if len(new_population) < self.population_size:
                    new_population.append(child2)

            self.population = new_population

        execution_time = (
            time.perf_counter() - start_time
        )

        return {
            "best_makespan": self.best_fitness,
            "best_sequence": self.best_chromosome,
            "best_schedule": self.best_schedule,
            "machine_loads": self.best_loads,
            "convergence": self.convergence_history,
            "execution_time": execution_time
        }
