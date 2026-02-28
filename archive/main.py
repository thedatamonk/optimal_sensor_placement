import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, Point
from ortools.linear_solver import pywraplp

# -----------------------------
# 1. Define Room Polygons
# -----------------------------

rooms = [
    Polygon([(0, 0), (8, 0), (8, 6), (0, 6)]),
    Polygon([(10, 0), (16, 0), (16, 5), (10, 5)])
]

SENSOR_RADIUS = 2.5
GRID_RESOLUTION = 1.0

# -----------------------------
# 2. Generate Grid Points
# -----------------------------

def generate_grid_points(polygon, resolution):
    minx, miny, maxx, maxy = polygon.bounds
    points = []
    
    x_vals = np.arange(minx, maxx, resolution)
    y_vals = np.arange(miny, maxy, resolution)
    
    for x in x_vals:
        for y in y_vals:
            p = Point(x, y)
            if polygon.contains(p):
                points.append((x, y))
    return points

room_grids = []
for room in rooms:
    room_grids.append(generate_grid_points(room, GRID_RESOLUTION))

# Flatten grids for global indexing
all_points = []
room_point_indices = []
offset = 0

for grid in room_grids:
    room_point_indices.append(list(range(offset, offset + len(grid))))
    all_points.extend(grid)
    offset += len(grid)

num_points = len(all_points)

# -----------------------------
# 3. Build Coverage Matrix
# -----------------------------

coverage = []

for i, (sx, sy) in enumerate(all_points):
    covered = []
    for j, (px, py) in enumerate(all_points):
        dist = np.sqrt((sx - px)**2 + (sy - py)**2)
        covered.append(1 if dist <= SENSOR_RADIUS else 0)
    coverage.append(covered)

coverage = np.array(coverage)

# -----------------------------
# 4. Solve MILP (Set Cover)
# -----------------------------

solver = pywraplp.Solver.CreateSolver("SCIP")

x = [solver.IntVar(0, 1, f'x_{i}') for i in range(num_points)]

# Coverage constraint
for j in range(num_points):
    solver.Add(sum(coverage[i][j] * x[i] for i in range(num_points)) >= 1)

# Objective
solver.Minimize(sum(x))

status = solver.Solve()

selected_sensors = []
if status == pywraplp.Solver.OPTIMAL:
    for i in range(num_points):
        if x[i].solution_value() > 0.5:
            selected_sensors.append(all_points[i])

# -----------------------------
# 5. Visualization
# -----------------------------

fig, ax = plt.subplots(figsize=(10, 6))

# Plot rooms
for room in rooms:
    x, y = room.exterior.xy
    ax.plot(x, y)

# Plot grid points
px, py = zip(*all_points)
ax.scatter(px, py, s=10, alpha=0.3)

# Plot selected sensors
if selected_sensors:
    sx, sy = zip(*selected_sensors)
    ax.scatter(sx, sy, s=80, marker='x')

    # Draw coverage circles
    for (x, y) in selected_sensors:
        circle = plt.Circle((x, y), SENSOR_RADIUS, fill=False)
        ax.add_patch(circle)

ax.set_aspect('equal')
plt.title("Optimal Sensor Placement (MILP)")
plt.show()