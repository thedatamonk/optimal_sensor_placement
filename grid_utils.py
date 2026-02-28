import numpy as np


# -------------------------------------------------
# Generate Demand Points (grid discretization)
# -------------------------------------------------

def generate_demand_points(room_width, room_height, grid_spacing):
    xs = np.arange(0, room_width + 1e-9, grid_spacing)
    ys = np.arange(0, room_height + 1e-9, grid_spacing)
    xv, yv = np.meshgrid(xs, ys)
    points = np.column_stack([xv.ravel(), yv.ravel()])

    # These are the demand points that we need to cover
    # Ideally all of them need to be covered but not always possible
    # This is what we have to maximise -> maximise the coverage
    return points


# -------------------------------------------------
# Generate Candidate Sensor Locations
# -------------------------------------------------

def generate_candidate_locations(room_width, room_height, grid_spacing):
    # TODO: So the initial state is that we can place sensors at all the demand points
    # But this is only the ideal scenario and may not always be the best
    xs = np.arange(0, room_width + 1e-9, grid_spacing)
    ys = np.arange(0, room_height + 1e-9, grid_spacing)
    xv, yv = np.meshgrid(xs, ys)
    locations = np.column_stack([xv.ravel(), yv.ravel()])
    return locations


# -------------------------------------------------
# Compute Coverage Matrix A[i, j]
# -------------------------------------------------

def compute_coverage_matrix(sensor_locations, demand_points, radius):
    # sensor_locations: (n_sensors, 2)
    # demand_points: (n_points, 2)

    diff = sensor_locations[:, None, :] - demand_points[None, :, :]
    distances = np.linalg.norm(diff, axis=2)

    # Coverage matrix A[i, j]: Sensor i covers demand point j
    A = (distances <= radius).astype(int)
    return A
