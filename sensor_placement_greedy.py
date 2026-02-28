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
# Greedy Solver
# ----------------------------

def greedy_sensor_selection(A, max_sensors_allowed):
    n_sensors, n_points = A.shape
    selected = np.zeros(n_sensors, dtype=int)
    covered = np.zeros(n_points, dtype=int)

    for _ in range(max_sensors_allowed):
        best_sensor = -1
        best_gain = -1

        for i in range(n_sensors):
            if selected[i] == 1:
                continue

            # Points this sensor would newly cover
            new_coverage = (A[i] == 1) & (covered == 0)
            gain = np.sum(new_coverage)

            if gain > best_gain:
                best_gain = gain
                best_sensor = i

        if best_sensor == -1 or best_gain == 0:
            break

        # Select sensor
        selected[best_sensor] = 1
        covered = covered | A[best_sensor]

    total_coverage = np.sum(covered)
    return selected, total_coverage


if __name__ == "__main__":
    demand_points = generate_demand_points(room_width, room_height, demand_spacing)
    sensor_locations = generate_candidate_locations(room_width, room_height, sensor_spacing)
    A = compute_coverage_matrix(sensor_locations, demand_points, coverage_radius)

    best_solution, best_coverage = greedy_sensor_selection(A, max_sensors_allowed)

    print("Greedy sensor placement (x):", best_solution)
    print("Total demand points covered (greedy):", best_coverage)

    plot_solutions(
        demand_points, sensor_locations, coverage_radius, room_width, room_height,
        solutions=[
            ("Candidate Sensor Locations", None),
            ("Greedy Solution", best_solution),
        ],
        figure_title="Sensor Placement — Greedy",
    )
