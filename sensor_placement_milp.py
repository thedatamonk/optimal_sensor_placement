import numpy as np
from grid_utils import generate_demand_points, generate_candidate_locations, compute_coverage_matrix
from viz_utils import plot_solutions

# ----------------------------
# Problem Data
# ----------------------------

# Room dimensions and spacing parameters
room_width = 10
room_height = 5
demand_spacing = 3
sensor_spacing = 4
coverage_radius = 5

# Constraints
max_sensors_allowed = 3


# ----------------------------
# MILP Solver similar to how pywraplp.Solver.CreateSolver("SCIP") works
# ----------------------------

def branch_and_bound(A, max_sensors_allowed):
    n_sensors, n_points = A.shape
    
    best_solution = None
    best_coverage = 0
    nodes_explored = 0

    # Precompute coverage sets for speed
    # Okay this basically is derived from A
    # It literally tells the set of demand points that are covered
    # by the sensor
    coverage_sets = [set(np.where(A[i] == 1)[0]) for i in range(n_sensors)]

    # Compute upper bound
    def compute_upper_bound(index, selected_count, covered_set):
        remaining_budget = max_sensors_allowed - selected_count
        if remaining_budget <= 0:
            return len(covered_set)
        
        uncovered = set(range(n_points)) - covered_set
        
        # optimistic: assume we can pick best remaining sensors greedily
        gains = []
        for i in range(index, n_sensors):
            # We are taking the intersection of set of points that are uncovered and the set of points that this sensor can cover
            gain = len(coverage_sets[i] & uncovered)
            gains.append(gain)
        
        gains.sort(reverse=True)
        optimistic_gain = sum(gains[:remaining_budget])
        
        return len(covered_set) + optimistic_gain
    
    def dfs(index, selected_count, covered_set, solution):
        nonlocal best_solution, best_coverage, nodes_explored
        nodes_explored += 1
        
        # Budget exceeded
        if selected_count > max_sensors_allowed:
            return
        
        # If all sensors processed
        if index == n_sensors:
            current_coverage = len(covered_set)
            if current_coverage > best_coverage:
                best_coverage = current_coverage
                best_solution = solution.copy()
            return
        
        # Upper bound pruning
        upper_bound = compute_upper_bound(index, selected_count, covered_set)
        if upper_bound <= best_coverage:
            return
        
        # Branch 1: Include this sensor
        solution[index] = 1
        new_covered = covered_set | coverage_sets[index]
        dfs(index + 1,
            selected_count + 1,
            new_covered,
            solution)
        
        # Branch 2: Exclude this sensor
        solution[index] = 0
        dfs(index + 1,
            selected_count,
            covered_set,
            solution)
    
    initial_solution = np.zeros(n_sensors, dtype=int)
    dfs(0, 0, set(), initial_solution)
    
    return best_solution, best_coverage, nodes_explored
    

if __name__ == "__main__":
    demand_points = generate_demand_points(room_width, room_height, demand_spacing)
    sensor_locations = generate_candidate_locations(room_width, room_height, sensor_spacing)
    A = compute_coverage_matrix(sensor_locations, demand_points, coverage_radius)

    best_solution, best_coverage, nodes_explored = branch_and_bound(A, max_sensors_allowed)

    print("MILP sensor placement (x):", best_solution)
    print("Total demand points covered (MILP):", best_coverage)
    print("Nodes explored:", nodes_explored)

    plot_solutions(
        demand_points, sensor_locations, coverage_radius, room_width, room_height,
        solutions=[
            ("Candidate Sensor Locations", None),
            ("MILP Solution", best_solution),
        ],
        figure_title="Sensor Placement — MILP",
    )
