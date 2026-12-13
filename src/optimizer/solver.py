import json
import math

import pandas as pd
from ortools.sat.python import cp_model


def _route_map(routes: pd.DataFrame):
    result = {}
    for row in routes.itertuples(index=False):
        result[row.route_id] = {
            "stops": json.loads(row.stop_ids) if isinstance(row.stop_ids, str) else list(row.stop_ids),
            "travel": json.loads(row.inter_stop_travel_minutes)
            if isinstance(row.inter_stop_travel_minutes, str)
            else list(row.inter_stop_travel_minutes),
        }
    return result


def _distance_km(lat1, lon1, lat2, lon2):
    radius = 6371.0
    lat1, lat2 = math.radians(float(lat1)), math.radians(float(lat2))
    delta_lat = lat2 - lat1
    delta_lon = math.radians(float(lon2) - float(lon1))
    value = math.sin(delta_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    return radius * 2 * math.atan2(math.sqrt(value), math.sqrt(max(0.0, 1 - value)))


def _eta_minutes(route, current_stop, target_stop):
    stops, travel = route["stops"], route["travel"]
    if current_stop not in stops or target_stop not in stops:
        return None
    current_index, target_index = stops.index(current_stop), stops.index(target_stop)
    if current_index == target_index:
        return 0
    if target_index > current_index:
        return int(sum(travel[current_index:target_index]))
    # Fictional routes are treated as loops; the turnaround buffer is synthetic.
    return int(sum(travel[current_index:]) + 6 + sum(travel[:target_index]))


def solve_allocation(
    forecasts: pd.DataFrame,
    fleet: pd.DataFrame,
    stops: pd.DataFrame,
    routes: pd.DataFrame,
    max_gps_age_minutes: int = 20,
    max_eta_minutes: int = 45,
    unmet_demand_weight: int = 1000,
    deadhead_distance_weight: int = 1,
    time_limit_seconds: float = 10.0,
):
    """Minimize uncovered forecast load and deadheading with explicit eligibility.

    All ineligible buses are excluded, never relaxed to make the model feasible.
    """
    needed_forecast = {"stop_id", "route_id", "predicted_boardings"}
    needed_fleet = {
        "bus_id", "capacity", "occupancy", "route_id", "current_stop",
        "status", "gps_age_minutes", "latitude", "longitude",
    }
    if not needed_forecast.issubset(forecasts.columns):
        raise ValueError("forecasts must include {}".format(", ".join(sorted(needed_forecast))))
    if not needed_fleet.issubset(fleet.columns):
        raise ValueError("fleet must include {}".format(", ".join(sorted(needed_fleet))))
    if max_gps_age_minutes < 0 or max_eta_minutes < 0 or time_limit_seconds <= 0:
        raise ValueError("GPS/ETA limits must be non-negative and time limit must be positive")
    if unmet_demand_weight <= 0 or deadhead_distance_weight < 0:
        raise ValueError("unmet-demand weight must be positive and deadhead weight non-negative")

    stops_by_id = stops.set_index("stop_id").to_dict("index")
    route_data = _route_map(routes)
    demand = {}
    route_by_stop = {}
    for row in forecasts.itertuples(index=False):
        if row.stop_id not in stops_by_id:
            raise ValueError("Forecast references unknown stop {}".format(row.stop_id))
        demand[row.stop_id] = max(0, int(math.ceil(float(row.predicted_boardings))))
        if stops_by_id[row.stop_id]["route_id"] != row.route_id:
            raise ValueError("Forecast route does not match stop {}".format(row.stop_id))
        route_by_stop[row.stop_id] = row.route_id

    candidates = []
    exclusions = []
    for bus in fleet.itertuples(index=False):
        if str(bus.status).lower() != "active":
            exclusions.append({"bus_id": bus.bus_id, "reason": "vehicle status is {}".format(bus.status)})
            continue
        if int(bus.gps_age_minutes) > max_gps_age_minutes:
            exclusions.append({"bus_id": bus.bus_id, "reason": "GPS is stale ({} min)".format(bus.gps_age_minutes)})
            continue
        available = max(0, int(bus.capacity) - int(bus.occupancy))
        if available <= 0:
            exclusions.append({"bus_id": bus.bus_id, "reason": "no available passenger capacity"})
            continue
        route = route_data.get(bus.route_id)
        if route is None or bus.current_stop not in route["stops"]:
            exclusions.append({"bus_id": bus.bus_id, "reason": "current stop is not on its assigned route"})
            continue
        feasible_for_bus = 0
        for stop_id, forecast_demand in demand.items():
            if forecast_demand <= 0 or route_by_stop[stop_id] != bus.route_id:
                continue
            eta = _eta_minutes(route, bus.current_stop, stop_id)
            if eta is None or eta > max_eta_minutes:
                continue
            stop = stops_by_id[stop_id]
            distance = _distance_km(bus.latitude, bus.longitude, stop["latitude"], stop["longitude"])
            candidates.append(
                {
                    "bus_id": bus.bus_id,
                    "stop_id": stop_id,
                    "capacity": available,
                    "eta_minutes": eta,
                    "distance_km": distance,
                    "distance_cost_units": int(round(distance * 10)),
                }
            )
            feasible_for_bus += 1
        if feasible_for_bus == 0:
            exclusions.append(
                {"bus_id": bus.bus_id, "reason": "no same-route positive-demand stop within ETA limit"}
            )

    model = cp_model.CpModel()
    assignment_vars = {}
    for index, candidate in enumerate(candidates):
        assignment_vars[index] = model.NewBoolVar("assign_{}".format(index))
    for bus_id in fleet.bus_id:
        bus_vars = [
            assignment_vars[i] for i, candidate in enumerate(candidates) if candidate["bus_id"] == bus_id
        ]
        if bus_vars:
            model.Add(sum(bus_vars) <= 1)

    covered_vars, unmet_vars = {}, {}
    for stop_id, stop_demand in demand.items():
        covered = model.NewIntVar(0, stop_demand, "covered_{}".format(stop_id))
        unmet = model.NewIntVar(0, stop_demand, "unmet_{}".format(stop_id))
        capacity_terms = [
            candidate["capacity"] * assignment_vars[i]
            for i, candidate in enumerate(candidates)
            if candidate["stop_id"] == stop_id
        ]
        model.Add(covered <= sum(capacity_terms) if capacity_terms else covered == 0)
        model.Add(covered + unmet == stop_demand)
        covered_vars[stop_id], unmet_vars[stop_id] = covered, unmet

    model.Minimize(
        unmet_demand_weight * sum(unmet_vars.values())
        + deadhead_distance_weight
        * sum(candidate["distance_cost_units"] * assignment_vars[i] for i, candidate in enumerate(candidates))
    )
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_seconds
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        reason = "Solver returned {}; no constraints were relaxed.".format(status_name)
        if status == cp_model.INFEASIBLE:
            reason = "No feasible assignment satisfies capacity, route, GPS and ETA constraints."
        return {
            "status": status_name,
            "reason": reason,
            "assignments": [],
            "total_forecast_demand": sum(demand.values()),
            "total_unmet_demand": sum(demand.values()),
            "excluded_buses": exclusions,
            "objective_value": None,
        }

    assignments = []
    covered_by_stop = {}
    for stop_id in demand:
        covered_by_stop[stop_id] = int(solver.Value(covered_vars[stop_id]))
    running_coverage = {stop_id: 0 for stop_id in demand}
    for index, candidate in enumerate(candidates):
        if solver.Value(assignment_vars[index]) != 1:
            continue
        stop_id = candidate["stop_id"]
        contribution = min(
            candidate["capacity"],
            max(0, covered_by_stop[stop_id] - running_coverage[stop_id]),
        )
        running_coverage[stop_id] += contribution
        assignments.append(
            {
                **{key: candidate[key] for key in ("bus_id", "stop_id", "capacity", "eta_minutes", "distance_km")},
                "route_id": route_by_stop[stop_id],
                "forecast_demand": demand[stop_id],
                "capacity_contribution": contribution,
                "rationale": (
                    "Forecast {} passengers; {} available places cover up to {} at this stop; "
                    "ETA {} min on compatible route {} (deadhead {:.2f} km)."
                ).format(
                    demand[stop_id],
                    candidate["capacity"],
                    contribution,
                    candidate["eta_minutes"],
                    route_by_stop[stop_id],
                    candidate["distance_km"],
                ),
            }
        )
    total_unmet = sum(int(solver.Value(value)) for value in unmet_vars.values())
    reason = None
    if not assignments:
        positive = sum(value > 0 for value in demand.values())
        reason = (
            "No eligible bus can reach a positive-demand stop within the configured route, GPS and ETA limits."
            if positive
            else "All forecast demand is zero."
        )
    elif total_unmet:
        reason = "Some forecast demand remains uncovered under the configured vehicle and ETA constraints."
    return {
        "status": status_name,
        "reason": reason,
        "assignments": assignments,
        "total_forecast_demand": sum(demand.values()),
        "total_unmet_demand": total_unmet,
        "excluded_buses": exclusions,
        "objective_value": float(solver.ObjectiveValue()),
        "weights": {
            "unmet_demand": unmet_demand_weight,
            "deadhead_distance": deadhead_distance_weight,
        },
    }
