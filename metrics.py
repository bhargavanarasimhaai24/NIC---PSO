"""Common performance metrics for GA and PSO task scheduling."""
from math import ceil, isfinite, isclose
from statistics import mean, pstdev


def calculate_metrics(processing_times, num_machines, best_makespan,
                      initial_best=None, execution_time=None,
                      optimal_makespan=None, algorithm='GA / PSO',
                      display=True):
    times = list(processing_times)
    if not times or any(not isfinite(t) or t <= 0 or int(t) != t for t in times):
        raise ValueError('Processing times must be positive integers.')
    if num_machines < 1 or int(num_machines) != num_machines:
        raise ValueError('Number of machines must be a positive integer.')
    lb = max(max(times), ceil(sum(times) / num_machines))
    best = float(best_makespan)
    if not isfinite(best) or best < lb:
        raise ValueError('Makespan must be finite and at least the lower bound.')
    if optimal_makespan is not None:
        optimal_makespan = float(optimal_makespan)
        if not isfinite(optimal_makespan) or not lb <= optimal_makespan <= best:
            raise ValueError('Verified optimum must lie between lower bound and obtained makespan.')
    elif isclose(best, lb):
        optimal_makespan = float(lb)
    if initial_best is not None and (not isfinite(initial_best) or initial_best < best):
        raise ValueError('Initial best must be finite and at least final best.')
    if execution_time is not None and (not isfinite(execution_time) or execution_time < 0):
        raise ValueError('Execution time must be finite and nonnegative.')
    reference = optimal_makespan if optimal_makespan is not None else lb
    result = dict(makespan=best, lower_bound=lb, optimal_makespan=optimal_makespan,
                  accuracy=None if optimal_makespan is None else 100*optimal_makespan/best,
                  lower_bound_efficiency=100*lb/best,
                  percentage_deviation=100*(best-reference)/reference,
                  improvement_percentage=None if initial_best is None else 100*(initial_best-best)/initial_best,
                  execution_time=execution_time,
                  optimal_achieved=None if optimal_makespan is None else isclose(best, optimal_makespan))
    if display:
        print('\n' + '='*70 + f'\n{algorithm} PERFORMANCE METRICS\n' + '='*70)
        def show(name, value, explanation):
            print(f'{name}: {value}\n  {explanation}\n')
        show('Obtained makespan', f'{best:g}', 'Completion time of the busiest machine. Lower is better.')
        show('Theoretical lower bound', f'{lb:g}', 'No feasible schedule can finish below this value.')
        show('Optimization accuracy', 'Not available (optimum unknown)' if result['accuracy'] is None else f"{result['accuracy']:.2f}%", 'Verified optimum / obtained makespan x 100. Higher is better.')
        show('Lower-bound efficiency', f"{result['lower_bound_efficiency']:.2f}%", 'Lower bound / obtained makespan x 100. Not exact accuracy unless optimum equals bound.')
        show('Percentage deviation', f"{result['percentage_deviation']:.2f}%", 'Percentage above ' + ('the verified optimum.' if optimal_makespan is not None else 'the lower bound (not necessarily the optimum).'))
        show('Improvement', 'Not supplied' if initial_best is None else f"{result['improvement_percentage']:.2f}%", 'Percentage reduction from initial best to final best.')
        show('Execution time', 'Not supplied' if execution_time is None else f'{execution_time:.6f} seconds', 'Time spent optimizing, excluding display and plotting.')
        show('Optimal solution achieved', 'Unknown' if result['optimal_achieved'] is None else ('Yes' if result['optimal_achieved'] else 'No'), 'Requires a verified optimum or a feasible result equal to the lower bound.')
    return result


def summarize_runs(processing_times, num_machines, makespans,
                   execution_times=None, optimal_makespan=None,
                   algorithm='GA / PSO', display=True):
    """Summarize independent runs on the SAME dataset."""
    values = list(makespans)
    times = list(processing_times)
    if not values:
        raise ValueError('Provide at least one run.')
    best = calculate_metrics(times, num_machines, min(values), optimal_makespan=optimal_makespan, display=False)
    optimum = best['optimal_makespan']
    rows = [calculate_metrics(times, num_machines, v, optimal_makespan=optimum, display=False) for v in values]
    runtimes = None if execution_times is None else list(execution_times)
    if runtimes is not None and (len(runtimes) != len(values) or any(not isfinite(t) or t < 0 for t in runtimes)):
        raise ValueError('Provide one valid execution time per run.')
    result = dict(runs=len(values), best_makespan=min(values), average_makespan=mean(values), worst_makespan=max(values), standard_deviation=pstdev(values), average_execution_time=None if runtimes is None else mean(runtimes), average_lower_bound_efficiency=mean(r['lower_bound_efficiency'] for r in rows), average_accuracy=None if optimum is None else mean(r['accuracy'] for r in rows), success_rate=None if optimum is None else 100*sum(r['optimal_achieved'] for r in rows)/len(rows), lower_bound_hit_rate=100*sum(isclose(v,best['lower_bound']) for v in values)/len(values))
    if display:
        print(f'\n{algorithm} — INDEPENDENT RUN SUMMARY')
        explanations = {'runs':'Number of independent runs.', 'best_makespan':'Lowest makespan observed.', 'average_makespan':'Mean solution quality.', 'worst_makespan':'Highest makespan observed.', 'standard_deviation':'Population standard deviation; lower means more consistent.', 'average_execution_time':'Mean optimization time in seconds.', 'average_lower_bound_efficiency':'Mean lower-bound efficiency (%).', 'average_accuracy':'Mean verified optimization accuracy (%).', 'success_rate':'Percentage reaching the verified optimum.', 'lower_bound_hit_rate':'Percentage reaching the theoretical lower bound.'}
        for key, value in result.items():
            print(f"{key.replace('_',' ').title()}: {'Unknown / not supplied' if value is None else format(value,'.4f')}\n  {explanations[key]}")
    return result


if __name__ == '__main__':
    # Illustrative example; does not execute GA or PSO.
    calculate_metrics([8,5,12,7,10,4], 3, 16, initial_best=17, algorithm='GA example')
