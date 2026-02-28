from concurrent.futures import ProcessPoolExecutor, as_completed

from sensor_placement_brute_force import brute_force_sensor_selection
from sensor_placement_greedy import greedy_sensor_selection
from sensor_placement_milp import branch_and_bound
from grid_utils import generate_demand_points, generate_candidate_locations, compute_coverage_matrix
from viz_utils import plot_solutions



def run_brute_force(A, k):
    import time
    t0 = time.perf_counter()
    sol, cov = brute_force_sensor_selection(A, k)
    return "Brute Force", sol, cov, time.perf_counter() - t0, None


def run_greedy(A, k):
    import time
    t0 = time.perf_counter()
    sol, cov = greedy_sensor_selection(A, k)
    return "Greedy", sol, cov, time.perf_counter() - t0, None


def run_branch_and_bound(A, k):
    import time
    t0 = time.perf_counter()
    sol, cov, nodes = branch_and_bound(A, k)
    return "Branch & Bound", sol, cov, time.perf_counter() - t0, nodes


if __name__ == "__main__":
    # ----------------------------
    # Shared Problem Setup
    # ----------------------------

    room_width = 10
    room_height = 6
    demand_spacing = 2
    sensor_spacing = 3
    coverage_radius = 4

    demand_points = generate_demand_points(room_width, room_height, demand_spacing)
    sensor_locations = generate_candidate_locations(room_width, room_height, sensor_spacing)
    A = compute_coverage_matrix(sensor_locations, demand_points, coverage_radius)

    n_sensors = A.shape[0]
    max_sensors_allowed = 4

    print(f"Problem: {n_sensors} candidate sensors, {A.shape[1]} demand points, budget K={max_sensors_allowed}")
    print(f"Brute-force search space: 2^{n_sensors} = {2**n_sensors:,} combinations\n")

    # ----------------------------
    # Run All Solvers Concurrently
    # ----------------------------

    results = {}
    solver_names = ["Brute Force", "Greedy", "Branch & Bound"]

    with ProcessPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(run_brute_force, A, max_sensors_allowed): "Brute Force",
            executor.submit(run_greedy, A, max_sensors_allowed): "Greedy",
            executor.submit(run_branch_and_bound, A, max_sensors_allowed): "Branch & Bound",
        }
        for future in as_completed(futures):
            name, sol, cov, elapsed, nodes = future.result()
            node_str = f"{nodes:,}" if nodes is not None else "N/A"
            print(f"  [{name}] done — covered={cov}, time={elapsed:.4f}s, nodes={node_str}")
            results[name] = (sol, cov, elapsed, nodes)


    # ----------------------------
    # Summary Table
    # ----------------------------

    bf_solution, bf_coverage, bf_time, _ = results["Brute Force"]
    greedy_solution, greedy_coverage, greedy_time, _ = results["Greedy"]
    milp_solution, milp_coverage, milp_time, milp_nodes = results["Branch & Bound"]

    print()
    print(f"{'Solver':<15} {'Covered':>8} {'Time (s)':>10} {'Nodes explored':>16}")
    print("-" * 55)
    print(f"{'Brute Force':<15} {bf_coverage:>8} {bf_time:>10.4f} {2**n_sensors:>16,}")
    print(f"{'Greedy':<15} {greedy_coverage:>8} {greedy_time:>10.4f} {'N/A':>16}")
    print(f"{'Branch & Bound':<15} {milp_coverage:>8} {milp_time:>10.4f} {milp_nodes:>16,}")

    # ----------------------------
    # Plot all results at once
    # ----------------------------

    solutions = [("Candidate Locations", None)]
    for header in ["Brute Force", "Greedy", "Branch & Bound"]:
        sol, cov, elapsed, _ = results[header]
        solutions.append((f"{header}  (covered={cov}, time={elapsed:.4f}s)", sol))

    plot_solutions(
        demand_points=demand_points,
        sensor_locations=sensor_locations,
        coverage_radius=coverage_radius,
        room_width=room_width,
        room_height=room_height,
        solutions=solutions,
        figure_title="Sensor Placement — Approach Comparison",
    )

    print("\nDone.")
