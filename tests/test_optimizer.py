import pandas as pd

from src.optimizer.solver import solve_allocation


def _scenario():
    stops = pd.DataFrame(
        [
            {"stop_id": "S1", "stop_name": "A", "route_id": "R1", "stop_sequence": 1, "latitude": 18.47, "longitude": 73.82},
            {"stop_id": "S2", "stop_name": "B", "route_id": "R1", "stop_sequence": 2, "latitude": 18.48, "longitude": 73.83},
        ]
    )
    routes = pd.DataFrame(
        [{"route_id": "R1", "stop_ids": '["S1", "S2"]', "inter_stop_travel_minutes": "[10]", "route_name": "Test", "base_demand_index": 1}]
    )
    fleet = pd.DataFrame(
        [
            {"bus_id": "B1", "capacity": 50, "occupancy": 0, "route_id": "R1", "current_stop": "S1", "status": "active", "gps_age_minutes": 1, "latitude": 18.47, "longitude": 73.82},
            {"bus_id": "B2", "capacity": 30, "occupancy": 0, "route_id": "R1", "current_stop": "S1", "status": "active", "gps_age_minutes": 2, "latitude": 18.47, "longitude": 73.82},
            {"bus_id": "STALE", "capacity": 50, "occupancy": 0, "route_id": "R1", "current_stop": "S1", "status": "active", "gps_age_minutes": 80, "latitude": 18.47, "longitude": 73.82},
            {"bus_id": "SHOP", "capacity": 50, "occupancy": 0, "route_id": "R1", "current_stop": "S1", "status": "maintenance", "gps_age_minutes": 1, "latitude": 18.47, "longitude": 73.82},
        ]
    )
    forecasts = pd.DataFrame(
        [{"stop_id": "S1", "route_id": "R1", "predicted_boardings": 50}, {"stop_id": "S2", "route_id": "R1", "predicted_boardings": 20}]
    )
    return forecasts, fleet, stops, routes


def test_solver_finds_capacity_feasible_minimum_unmet_assignment():
    forecasts, fleet, stops, routes = _scenario()
    result = solve_allocation(forecasts, fleet, stops, routes)
    assert result["status"] in {"OPTIMAL", "FEASIBLE"}
    assert result["total_unmet_demand"] == 0
    assert len(result["assignments"]) == 2
    assert len({item["bus_id"] for item in result["assignments"]}) == len(result["assignments"])
    assert all(item["eta_minutes"] <= 45 for item in result["assignments"])
    excluded = {item["bus_id"]: item["reason"] for item in result["excluded_buses"]}
    assert "stale" in excluded["STALE"].lower()
    assert "maintenance" in excluded["SHOP"].lower()


def test_solver_reports_unreachable_demand_without_relaxing_eta():
    forecasts, fleet, stops, routes = _scenario()
    forecasts = forecasts.loc[forecasts.stop_id == "S2"]
    fleet = fleet.loc[fleet.bus_id == "B1"]
    result = solve_allocation(forecasts, fleet, stops, routes, max_eta_minutes=0)
    assert result["assignments"] == []
    assert result["total_unmet_demand"] == 20
    assert "no eligible bus" in result["reason"].lower()
