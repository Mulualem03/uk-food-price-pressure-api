from src.predict import risk_level, household_impact


def test_risk_level_thresholds():
    assert risk_level(0.2) == "low"
    assert risk_level(1.0) == "medium"
    assert risk_level(2.0) == "high"
    assert risk_level(3.5) == "severe"


def test_household_impact():
    text = household_impact(250, 2)
    assert "£5.00" in text
