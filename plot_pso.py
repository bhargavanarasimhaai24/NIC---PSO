import matplotlib.pyplot as plt

from particle_swarm import ParticleSwarmScheduling

processing_times = [
    8, 5, 12, 7, 10, 4,
    9, 6, 11, 3, 14, 5,
    8, 13, 7
]

pso = ParticleSwarmScheduling(
    processing_times=processing_times,
    num_machines=3,
    num_particles=30,
    max_iterations=200,
    seed=42
)

result = pso.optimize()

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, 201),
    result["convergence"],
    label="PSO"
)

plt.xlabel("Iterations")
plt.ylabel("Best Makespan")
plt.title("PSO Convergence in Task Scheduling")

plt.legend()
plt.grid(True)

plt.savefig("pso_convergence.png", dpi=300)
plt.show()