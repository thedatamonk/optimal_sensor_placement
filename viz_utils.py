import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _add_coverage_traces(fig, demand_points, sensor_locations, coverage_radius, placed_mask=None, row=1, col=1):
    """
    Shared helper: adds demand points, sensor markers, and coverage circles to a subplot.
    placed_mask: boolean array of length n_sensors; if provided, placed sensors are highlighted.
    """
    theta = np.linspace(0, 2 * np.pi, 100)

    # Demand points
    fig.add_trace(go.Scatter(
        x=demand_points[:, 0], y=demand_points[:, 1],
        mode="markers",
        marker=dict(size=8, color="steelblue"),
        name="Demand Points",
        legendgroup="demand",
        showlegend=(col == 1),
    ), row=row, col=col)

    if placed_mask is None:
        # All candidates shown the same
        fig.add_trace(go.Scatter(
            x=sensor_locations[:, 0], y=sensor_locations[:, 1],
            mode="markers",
            marker=dict(size=12, color="orange", symbol="square"),
            name="Sensor Candidates",
            legendgroup="candidates",
            showlegend=(col == 1),
        ), row=row, col=col)

        for i, loc in enumerate(sensor_locations):
            cx = loc[0] + coverage_radius * np.cos(theta)
            cy = loc[1] + coverage_radius * np.sin(theta)
            fig.add_trace(go.Scatter(
                x=cx, y=cy,
                mode="lines",
                line=dict(dash="dash", color="orange", width=1),
                showlegend=(i == 0 and col == 1),
                name="Coverage Radius",
                legendgroup="cov_candidate",
            ), row=row, col=col)
    else:
        placed = sensor_locations[placed_mask]
        not_placed = sensor_locations[~placed_mask]

        # Sensors not selected
        if len(not_placed):
            fig.add_trace(go.Scatter(
                x=not_placed[:, 0], y=not_placed[:, 1],
                mode="markers",
                marker=dict(size=10, color="lightgray", symbol="square"),
                name="Not Placed",
                legendgroup="not_placed",
                showlegend=(col == 1),
            ), row=row, col=col)

        # Placed sensors
        fig.add_trace(go.Scatter(
            x=placed[:, 0], y=placed[:, 1],
            mode="markers",
            marker=dict(size=14, color="crimson", symbol="star"),
            name="Placed Sensors",
            legendgroup="placed",
            showlegend=(col == 1),
        ), row=row, col=col)

        # Coverage circles only for placed sensors
        for i, loc in enumerate(placed):
            cx = loc[0] + coverage_radius * np.cos(theta)
            cy = loc[1] + coverage_radius * np.sin(theta)
            fig.add_trace(go.Scatter(
                x=cx, y=cy,
                mode="lines",
                line=dict(color="crimson", width=1.5),
                showlegend=(i == 0 and col == 1),
                name="Coverage Radius",
                legendgroup="cov_placed",
            ), row=row, col=col)


def plot_solutions(
    demand_points,
    sensor_locations,
    coverage_radius,
    room_width,
    room_height,
    solutions,         # list of (subplot_title, solution_array); solution_array is None for candidates view
    figure_title="Sensor Placement",
):
    """
    Render one subplot per entry in `solutions`.

    solutions: list of (title: str, placed_mask: np.ndarray | None)
        - None  → show all candidates (no solution highlighted)
        - array → boolean/int mask over sensor_locations
    """
    n_cols = len(solutions)
    subplot_titles = [title for title, _ in solutions]

    fig = make_subplots(rows=1, cols=n_cols, subplot_titles=subplot_titles)

    for col_idx, (_, solution) in enumerate(solutions, start=1):
        placed_mask = solution.astype(bool) if solution is not None else None
        _add_coverage_traces(
            fig, demand_points, sensor_locations, coverage_radius,
            placed_mask=placed_mask, row=1, col=col_idx,
        )

    fig.update_xaxes(range=[0, room_width], constrain="domain")
    fig.update_yaxes(range=[0, room_height], scaleanchor="x", scaleratio=1)

    fig.update_layout(
        title=figure_title,
        width=550 * n_cols,
        height=520,
    )
    fig.show()
