"""
We’ll solve:

Maximize
3x + 2y

Subject to:

2x + y ≤ 4
x + 2y ≤ 4
x, y ≥ 0
x, y ∈ integers
"""

import numpy as np
import itertools
import math

# Objective coefficients
c = np.array([3, 2])

# Constraints Ax <= b
A = np.array([
    [2, 1],
    [1, 2]
])

b = np.array([4, 4])

# ---- LP Solver by Enumerating Vertices ----
def solve_lp(A, b, c):
    n_vars = A.shape[1] # We have two variables x and y

    vertices = []

    # Add non-negativity constraints x>=0 and y>=0
    A_ext = np.vstack([A, -np.eye(n_vars)])
    b_ext = np.hstack([b, np.zeros(n_vars)])

    # Pick all combinations of constraints equal to number of variables
    for combo in itertools.combinations(range(len(A_ext)), n_vars):
        A_eq = A_ext[list(combo)]
        b_eq = b_ext[list(combo)]

        try:
            # Here we are checking which combo of equations are satisfying the constraints
            # Specified by all the four equations
            x = np.linalg.solve(A_eq, b_eq)
            if np.all(A_ext @ x <= b_ext + 1e-6):
                vertices.append(x)
        except np.linalg.LinAlgError:
            continue
        
    if not vertices:
        return None, None
    
    # We wanna maximise the value of the objective 3x+2y
    best_val = -np.inf
    best_x = None

    for v in vertices:
        val = c @ v
        if val > best_val:
            best_val = val
            best_x = v

    return best_x, best_val

# ---- Branch and Bound ----
best_integer_solution = None
best_integer_value = -np.inf

def branch_and_bound(A, b, c):
    global best_integer_solution, best_integer_value


    # solve lp
    # I have understood the LP part
    x_relaxed, val_relaxed = solve_lp(A, b, c)

    if x_relaxed is None:
        return
    
    # bound check
    # because we want the maximum val_relaxed
    if val_relaxed <= best_integer_value:
        return
    
    # check if the solution (x_relaxed : x, y) are integers
    # baically we are omputing the difference between the actual value and the rounded value
    # if the difference is close to 0, then it means that we already have found the integer solution
    if np.all(np.abs(x_relaxed - np.round(x_relaxed)) < 1e-6):
        print("Solution found!")
        best_integer_solution = np.round(x_relaxed)
        best_integer_value = val_relaxed
        return
    
    # branch on first fractional variable
    # out of the all the indepeendent variables, find the first one that is not an integere
    for i in range(len(x_relaxed)):
        if abs(x_relaxed[i] - round(x_relaxed[i])) > 1e-6:
            frac_index = i
            break

    # if the independent variable value is 1.3, then floor will be 1 and ceil will be 2
    floor_val = math.floor(x_relaxed[frac_index])
    ceil_val = math.ceil(x_relaxed[frac_index])

    # A: [4, 2] -> [# of equations, # of indepenedent variables]
    # b: [4,] -> [# of equations]

    # Branch 1 -> x_i <= floor where x_i is the first variable that is not an integer
    # But why the fuck are we branching like this?    
    A1 = np.vstack([A])

    new_constraint = np.zeros(A.shape[1])
    new_constraint[frac_index] = 1

    A1 = np.vstack([A1, new_constraint])     # add the new constraint to the set of all other constraints
    b1 = np.hstack([b, floor_val])
    print(f"Branching -> floor({x_relaxed[frac_index]})")
    branch_and_bound(A1, b1, c)

    # Branch 2 -> x_i >= ceil -> -x_i <= -ceil
    A2 = np.vstack([A])

    new_constraint = np.zeros(A.shape[1])
    new_constraint[frac_index] = -1
    A2 = np.vstack([A2, new_constraint])
    b2 = np.hstack([b, -ceil_val])
    print(f"Branching -> ceil({x_relaxed[frac_index]})")
    branch_and_bound(A2, b2, c)


branch_and_bound(A, b, c)
print("Best Integer Solution:", best_integer_solution)
print("Best Objective Value:", best_integer_value)
