# Sensor Placement

Place at most K sensors on a grid to maximise the number of demand points within a given coverage radius.

## Approaches

### 1. Brute Force (`sensor_placement_brute_force.py`)

**How it works:** Enumerate every possible binary combination of sensor on/off (2^N combinations). For each valid combo (≤ K sensors), compute how many demand points are covered. Keep the best.

**Time complexity:** O(2^N × M) where N = candidate sensors, M = demand points. Guaranteed optimal but explodes quickly.

---

### 2. Greedy (`sensor_placement_greedy.py`)

**How it works:** At each step, pick the sensor that covers the most *currently uncovered* demand points. Repeat up to K times.

**Time complexity:** O(K × N × M). Very fast, but not guaranteed optimal — it can get stuck in locally good choices that miss a globally better combination.

---

### 3. Branch & Bound (`sensor_placement_milp.py`)

**How it works:** Like brute force, but smarter. It builds the solution as a decision tree (include sensor i or not). Before exploring a branch, it computes an *optimistic upper bound* on how much coverage that branch can possibly achieve. If the upper bound is no better than the best solution found so far, the entire branch is pruned — skipping large parts of the search space.

**Time complexity:** Worst case O(2^N) like brute force, but in practice much faster due to pruning. Guaranteed optimal.

---

## Running

```bash
# Individual approaches
uv run python sensor_placement_brute_force.py
uv run python sensor_placement_greedy.py
uv run python sensor_placement_milp.py

# Side-by-side comparison (all 3 in one figure)
uv run python compare_approaches.py
```

## File Structure

```
grid_utils.py                    # Shared: demand points, candidate locations, coverage matrix
viz_utils.py                     # Shared: plotly visualisation
sensor_placement_brute_force.py  # Solver: brute force
sensor_placement_greedy.py       # Solver: greedy set cover
sensor_placement_milp.py         # Solver: branch and bound
compare_approaches.py            # Runs all solvers, shows side-by-side comparison
```
