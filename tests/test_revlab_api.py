"""Tests for the /revlab API endpoints (no trained model files needed)."""

import pytest

from revlab import api as rapi


def test_optimal_price_closed_form(client):
    r = client.post("/revlab/optimal-price", json={
        "reference_price": 100, "reference_demand": 50, "elasticity": -2.0, "unit_cost": 40,
        "min_multiplier": 0.2, "max_multiplier": 3.0})
    assert r.status_code == 200
    assert r.json()["price"] == pytest.approx(80.0, rel=1e-3)  # c * e / (1 + e)


def test_optimal_price_capacity_binding(client):
    r = client.post("/revlab/optimal-price", json={
        "reference_price": 100, "reference_demand": 50, "elasticity": -1.5, "capacity": 40})
    body = r.json()
    assert body["capacity_binding"]
    assert body["quantity"] == pytest.approx(40, rel=1e-3)


def test_optimal_price_validation(client):
    assert client.post("/revlab/optimal-price", json={"reference_price": -1,
                                                      "reference_demand": 5}).status_code == 422


def test_booking_control_decisions(client):
    full = client.post("/revlab/booking-control",
                       json={"remaining_capacity": 0, "periods_remaining": 10, "fare_class": 0}).json()
    assert full["accept"] is False
    top = client.post("/revlab/booking-control",
                      json={"remaining_capacity": 5, "periods_remaining": 1, "fare_class": 0}).json()
    assert top["accept"] is True
    n_cls = len(top["fares"])
    low = client.post("/revlab/booking-control", json={
        "remaining_capacity": 1, "periods_remaining": top["total_periods"],
        "fare_class": n_cls - 1}).json()
    assert low["bid_price"] >= 0
    assert low["accept"] == (low["fare"] >= low["bid_price"])


def test_booking_control_requires_fare(client):
    r = client.post("/revlab/booking-control", json={"remaining_capacity": 3, "periods_remaining": 3})
    assert r.status_code == 400


def test_booking_control_default_instance(monkeypatch, client):
    monkeypatch.setattr(rapi, "load_results", lambda: None)
    rapi._dp_model.cache_clear()
    try:
        r = client.post("/revlab/booking-control",
                        json={"remaining_capacity": 10, "periods_remaining": 5, "fare": 500})
        assert r.json()["instance"] == "built-in default"
        assert r.json()["accept"] is True
    finally:
        rapi._dp_model.cache_clear()


def test_results_endpoint(monkeypatch, client):
    monkeypatch.setattr(rapi, "load_results", lambda: None)
    assert client.get("/revlab/results").status_code == 404
    monkeypatch.setattr(rapi, "load_results", lambda: {"data": {"n_bookings": 1}})
    assert client.get("/revlab/results").json()["data"]["n_bookings"] == 1
