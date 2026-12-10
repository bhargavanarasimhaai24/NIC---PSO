
import numpy as np

def schedule_jobs(job_sequence, processing_times, num_machines):

    machine_loads = np.zeros(num_machines)

    machine_jobs = [
        [] for _ in range(num_machines)
    ]

    for job in job_sequence:

        machine = np.argmin(machine_loads)

        machine_jobs[machine].append(int(job))

        machine_loads[machine] += processing_times[job]

    makespan = np.max(machine_loads)

    return makespan, machine_jobs, machine_loads