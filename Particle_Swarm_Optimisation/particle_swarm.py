import numpy as np
import time


class ParticleSwarmScheduling:

    def __init__(
        self,
        processing_times,
        num_machines=3,
        num_particles=30,
        max_iterations=200,
        w=0.7,
        c1=1.5,
        c2=1.5,
        seed=None
    ):

        self.processing_times = np.array(
            processing_times, dtype=float
        )

        self.num_jobs = len(processing_times)
        self.num_machines = num_machines
        self.num_particles = num_particles
        self.max_iterations = max_iterations

        self.w = w
        self.c1 = c1
        self.c2 = c2

        self.rng = np.random.default_rng(seed)

        # Initialize particle positions and velocities
        self.positions = self.rng.random(
            (num_particles, self.num_jobs)
        )

        self.velocities = self.rng.uniform(
            -0.1, 0.1,
            (num_particles, self.num_jobs)
        )

        self.pbest_positions = self.positions.copy()

        self.pbest_fitness = np.full(
            num_particles, np.inf
        )

        self.gbest_position = None
        self.gbest_fitness = np.inf
        self.gbest_schedule = None

        self.convergence_history = []

        self.improvement_iterations = []
        self.initial_best = None

    # Convert random keys into a job sequence
    def decode_position(self, position):

        return np.argsort(position)

    # Assign jobs to the machine with the least workload
    def schedule_jobs(self, job_sequence):

        machine_loads = np.zeros(self.num_machines)

        machine_jobs = [
            [] for _ in range(self.num_machines)
        ]

        for job in job_sequence:

            machine = np.argmin(machine_loads)

            machine_jobs[machine].append(int(job))

            machine_loads[machine] += (
                self.processing_times[job]
            )

        makespan = np.max(machine_loads)

        return makespan, machine_jobs, machine_loads

    # Evaluate one particle
    def evaluate(self, position):

        sequence = self.decode_position(position)

        makespan, schedule, loads = (
            self.schedule_jobs(sequence)
        )

        return makespan, schedule, loads

    # Run the PSO algorithm
    def optimize(self):

        start_time = time.perf_counter()

        self.convergence_history = []
        self.improvement_iterations = []

        for iteration in range(self.max_iterations):

            previous_best = self.gbest_fitness

            for i in range(self.num_particles):

                fitness, schedule, loads = (
                    self.evaluate(self.positions[i])
                )

                # Update personal best
                if fitness < self.pbest_fitness[i]:

                    self.pbest_fitness[i] = fitness

                    self.pbest_positions[i] = (
                        self.positions[i].copy()
                    )

                # Update global best
                if fitness < self.gbest_fitness:

                    self.gbest_fitness = fitness

                    self.gbest_position = (
                        self.positions[i].copy()
                    )

                    self.gbest_schedule = schedule

            # Record the initial population's best
            if iteration == 0:

                self.initial_best = self.gbest_fitness

            # Record every genuine global-best improvement
            if iteration > 0 and self.gbest_fitness < previous_best:

                self.improvement_iterations.append(
                    iteration
                )

            # Record best fitness after evaluation
            self.convergence_history.append(
                self.gbest_fitness
            )

            # Update velocity
            r1 = self.rng.random(
                (self.num_particles, self.num_jobs)
            )

            r2 = self.rng.random(
                (self.num_particles, self.num_jobs)
            )

            cognitive = self.c1 * r1 * (
                self.pbest_positions - self.positions
            )

            social = self.c2 * r2 * (
                self.gbest_position - self.positions
            )

            self.velocities = (
                self.w * self.velocities
                + cognitive
                + social
            )

            # Update position
            self.positions += self.velocities

            self.positions = np.clip(
                self.positions, 0, 1
            )

        execution_time = (
            time.perf_counter() - start_time
        )

        return {
            "best_makespan": self.gbest_fitness,
            "best_schedule": self.gbest_schedule,
            "convergence": self.convergence_history,
            "execution_time": execution_time,
            "initial_best": self.initial_best,
            "improvement_iterations":
                self.improvement_iterations
        }

