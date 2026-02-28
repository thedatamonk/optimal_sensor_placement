import numpy as np
import itertools
from grid_utils import generate_demand_points, generate_candidate_locations, compute_coverage_matrix
from viz_utils import plot_solutions

# ----------------------------
# Problem Data
# ----------------------------

# Room dimensions and spacing parameters
room_width = 10
room_height = 5
demand_spacing = 3
sensor_spacing = 2
coverage_radius = 3

# Constraints
max_sensors_allowed = 6


# ----------------------------
# Brute-force MILP Solver
# ----------------------------

def brute_force_sensor_selection(A, max_sensors_allowed):
    n_sensors, _ = A.shape
    best_coverage = -1
    best_solution = None

    # Enumerate all binary combinations of sensor placements
    # BRUTE FORCE -> Not so optimal.
    # We have to iterate over 2^N combinations
    for x_tuple in itertools.product([0, 1], repeat=n_sensors):
        x = np.array(x_tuple)

        # Sensor budget constraint
        if np.sum(x) > max_sensors_allowed:
            continue

        # Compute coverage
        # A^T x gives coverage count per demand point
        coverage_count = A.T @ x

        # y_j = 1 if coverage_count >= 1
        y = (coverage_count >= 1).astype(int)
        total_coverage = np.sum(y)

        if total_coverage > best_coverage:
            best_coverage = total_coverage
            best_solution = x.copy()

    return best_solution, best_coverage


if __name__ == "__main__":
    demand_points = generate_demand_points(room_width, room_height, demand_spacing)
    sensor_locations = generate_candidate_locations(room_width, room_height, sensor_spacing)
    A = compute_coverage_matrix(sensor_locations, demand_points, coverage_radius)

    best_solution, best_coverage = brute_force_sensor_selection(A, max_sensors_allowed)

    print("Best sensor placement (x):", best_solution)
    print("Total demand points covered:", best_coverage)

    plot_solutions(
        demand_points, sensor_locations, coverage_radius, room_width, room_height,
        solutions=[
            ("Candidate Sensor Locations", None),
            ("Brute-Force Solution", best_solution),
        ],
        figure_title="Sensor Placement — Brute Force",
    )
