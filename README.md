# Task Scheduling Optimization using Genetic Algorithm and Particle Swarm Optimization

A comparative study of Genetic Algorithm (GA) and Particle Swarm Optimization (PSO) for minimizing makespan in identical parallel-machine task scheduling. The project includes Python implementations, interactive simulations, convergence analysis and a shared performance evaluation module.

**Course:** Nature Inspired Computing (24AM5PCNIC)  
**Project type:** Alternative Assessment Tool (AAT)

## 1. Problem Statement

Given a set of independent jobs with known processing times and a fixed number of identical parallel machines, determine a feasible job allocation that minimizes the overall completion time (makespan).

Each job must be assigned exactly once, machines execute one job at a time, and jobs are assumed to be non-preemptive. Both algorithms use greedy scheduling to assign jobs in the candidate sequence to the currently least-loaded machine.

### Objective Function

Let $p_i$ be the processing time of job $i$, $M$ the number of machines, and $S_m$ the set of jobs assigned to machine $m$.

$$L_m = \sum_{i \in S_m} p_i$$

$$C_{\max} = \max_{1 \leq m \leq M} L_m$$

$$\text{Minimize } C_{\max}$$

## 2. Algorithms

### Genetic Algorithm (GA)

GA represents candidate solutions as permutations of job IDs and evolves a population through genetic operations.

1. Initialize a population of random job permutations.
2. Evaluate each chromosome using greedy scheduling.
3. Rank chromosomes by makespan and select parents probabilistically using rank-based selection.
4. Apply Order Crossover (OX) to generate offspring while preserving valid permutations.
5. Apply Swap Mutation to introduce diversity.
6. Preserve elite chromosomes and construct the next generation.
7. Track the best solution and repeat until the generation limit is reached.

Fitness function:

$$
f(C_k)=\max(\operatorname{GreedySchedule}(C_k,P,M))
$$

For a population of size $N$, rank $r=1$ denotes the best chromosome. The rank-based selection probability is:

$$q_r=\frac{N-r+1}{N(N+1)/2}$$

### Particle Swarm Optimization (PSO)

PSO represents candidate solutions using continuous random-key vectors. Sorting the keys produces a job permutation that can be evaluated by the greedy scheduler.

1. Initialize particle positions and velocities.
2. Decode positions into job permutations using `argsort`.
3. Evaluate particle fitness and update personal best (pBest) and global best (gBest).
4. Update velocities and positions using inertia, cognitive and social components.
5. Repeat until the iteration limit is reached.

Fitness function:

f(X_k)=\max(\operatorname{GreedySchedule}(\operatorname{argsort}(X_k),P,M))

Velocity and position updates:

$$v_i^{t+1}=wv_i^t+c_1r_1(pBest_i-x_i^t)+c_2r_2(gBest-x_i^t)$$

$$x_i^{t+1}=x_i^t+v_i^{t+1}$$

Here, $P$ is the processing-time vector. `GreedySchedule` denotes the resulting machine workloads in the fitness equations.

## 3. Algorithm Comparison

| Aspect | GA | PSO |
| --- | --- | --- |
| Representation | Job permutation | Continuous random keys |
| Search mechanism | Selection, crossover and mutation | Velocity and position updates |
| Best-solution retention | Elitism and overall best tracking | Personal and global best memory |
| Fitness | Makespan | Makespan |
| Objective | Minimization | Minimization |

## 4. Project Structure

```text
NIC - PSO/
├── Genetic_Algorithm/
│   ├── algorithms.py          # GA implementation
│   ├── ga_simulator.py        # Interactive GA visualization
│   ├── scheduling.py         # Greedy scheduling logic
│   └── test_ga.py             # GA demonstration
├── Particle_Swarm_Optimisation/
│   ├── particle_swarm.py      # PSO implementation
│   ├── simulate_pso.py        # Interactive PSO visualization
│   ├── test_pso.py            # PSO demonstration
│   └── tracked_experiment.py  # PSO experiment tracking
├── Results/
│   ├── pso_convergence_data.csv
│   ├── pso_convergence.png
│   ├── pso_tracked_convergence.png
│   └── tracked_pso_results.csv
├── metrics.py                 # Common performance metrics
└── README.md
```

Generated result files may also appear in the project root depending on the script's output paths. The tree omits virtual environments, Python caches and duplicate generated outputs.

## 5. Installation and Usage

### Requirements

- Python 3
- NumPy
- Matplotlib
- Tkinter (for graphical simulation controls)

From the project root, create and activate a virtual environment. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy matplotlib
```

Tkinter is normally included with standard Windows Python installations. Additional dependencies, if required by the local scripts, should be installed in the same environment.

### Run the demonstrations

```powershell
python Genetic_Algorithm/test_ga.py
python Particle_Swarm_Optimisation/test_pso.py
```

### Launch the interactive simulators

```powershell
python Genetic_Algorithm/ga_simulator.py
python Particle_Swarm_Optimisation/simulate_pso.py
```

### Run PSO experiment tracking

```powershell
python Particle_Swarm_Optimisation/tracked_experiment.py
```

### Test the shared metrics module

```powershell
python metrics.py
```

## 6. Interactive Simulation

The GA simulator is designed to illustrate population evolution, rank-based roulette-wheel selection, selected parent pairs, Order Crossover, both offspring, Swap Mutation, elitism, population fitness, convergence and machine workloads.

The PSO simulator illustrates particle evolution, personal/global best guidance, convergence and machine workloads. Particle-position visualization helps demonstrate the continuous random-key search process.

Generation/iteration navigation and playback controls allow the optimization process to be examined step by step. Small datasets are useful for explaining individual operations, while larger datasets illustrate convergence behaviour.

Demonstration-specific preferences, such as selecting distinct parent sequences or favouring interior crossover points, should be distinguished from the experimental GA configuration when reporting comparisons.

## 7. Experimental Configuration

The following are the planned baseline comparison settings; actual runs should record their configured values.

| Parameter | GA | PSO |
| --- | ---: | ---: |
| Population / swarm size | 30 | 30 |
| Generation / iteration limit | 200 | 200 |
| Independent runs | 20 | 20 |
| Crossover probability | 0.8 | — |
| Mutation probability | 0.1 | — |
| Elite count | 2 | — |
| Inertia weight | — | 0.7 |
| Cognitive coefficient | — | 1.5 |
| Social coefficient | — | 1.5 |

Use identical processing times, machine counts and comparable fitness-evaluation budgets for both algorithms. Record random seeds for reproducibility and use multiple independent runs to assess stochastic performance. Measure algorithm execution time separately from visualization and console output.

## 8. Performance Evaluation

The common `metrics.py` module provides consistent evaluation for GA and PSO, including explanations of the reported metrics.

| Metric | Interpretation | Preferred direction |
| --- | --- | --- |
| Best makespan | Best solution obtained | Lower |
| Average makespan | Mean solution quality across runs | Lower |
| Worst makespan | Worst observed result | Lower |
| Standard deviation | Variability across runs | Lower |
| Execution time | Computational cost | Lower |
| Optimization accuracy | Ratio to verified optimal makespan | Higher |
| Lower-bound efficiency | Ratio to theoretical lower bound | Higher |
| Percentage deviation | Gap from the stated reference | Lower |
| Improvement percentage | Reduction from initial best makespan | Higher |
| Success rate | Fraction of runs reaching a verified optimum | Higher |

### Theoretical Lower Bound

For integer processing times:

$$LB=\max\left(\max_i p_i,\left\lceil\frac{\sum_i p_i}{M}\right\rceil\right)$$

### Solution Quality and Optimality

$$\text{Optimization Accuracy}=\frac{C^*}{C_{\max}}\times100$$

$$\text{Lower-bound Efficiency}=\frac{LB}{C_{\max}}\times100$$

$$
\text{Relative Percentage Deviation} = \frac{C_{\max} - C^{\*}}{C^{\*}} \times 100
$$


Here, $C^*$ is the verified optimal makespan. When it is unknown, report lower-bound efficiency and deviation from the lower bound instead of claiming exact optimization accuracy. A feasible schedule that reaches the lower bound is provably optimal.

$$\text{Improvement}=\frac{C_{initial}-C_{final}}{C_{initial}}\times100$$

$$\text{Success Rate}=\frac{\text{Runs reaching }C^*}{\text{Total runs}}\times100$$

## 9. Example Demonstration

Processing times: `[8, 5, 12, 7, 10, 4]`  
Number of machines: `3`

The observed two-generation GA demonstration improved its best makespan from 17 to 16.

| Machine | Assigned jobs | Workload |
| --- | --- | ---: |
| M1 | J5, J2 | 15 |
| M2 | J1, J4 | 15 |
| M3 | J3, J6 | 16 |

The theoretical lower bound is $\max(12,\lceil46/3\rceil)=16$. Since the feasible schedule reaches this bound, its makespan is optimal.

| Metric | GA demonstration result |
| --- | ---: |
| Initial best makespan | 17 |
| Final best makespan | 16 |
| Optimization accuracy | 100% |
| Relative percentage deviation | 0% |
| Improvement | 5.88% |

This is a small illustrative run, not evidence that GA consistently outperforms PSO. Comparative conclusions require results from both algorithms across the same datasets and repeated runs.

## 10. Results and Analysis

The `Results/` directory stores generated convergence plots and experimental CSV files. Compare the algorithms using solution quality, convergence behaviour, consistency and execution time. Lower makespan indicates better scheduling performance; runtime and variability provide additional context when both algorithms obtain similar solutions.

## 11. Scope and Limitations

- The scheduling model assumes independent jobs, identical machines and known processing times.
- GA and PSO are stochastic metaheuristics and do not guarantee optimality on every run.
- A theoretical lower bound may not be attainable for every dataset.
- Simulation settings and experimental settings must be reported separately if they differ.

## 12. Technologies Used

Python, NumPy, Matplotlib, Tkinter, CSV and Git.

## 13. Conclusion

This project demonstrates two nature-inspired optimization approaches to the same task scheduling problem. GA explores job permutations through genetic operators, while PSO explores random-key representations through swarm intelligence. A common scheduling objective and shared evaluation metrics provide a consistent foundation for comparing their effectiveness.
