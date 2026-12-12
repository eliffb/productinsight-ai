from src.demo_guard import DemoGuard


def test_per_ip_limit_then_other_ip_still_allowed(tmp_path):
    g = DemoGuard(str(tmp_path / "s.json"), per_ip_daily=2, global_daily=100)
    assert g.allow("1.1.1.1") and g.allow("1.1.1.1")
    assert not g.allow("1.1.1.1")
    assert g.allow("2.2.2.2")


def test_global_cap(tmp_path):
    g = DemoGuard(str(tmp_path / "s.json"), per_ip_daily=10, global_daily=3)
    assert [g.allow(f"10.0.0.{i}") for i in range(5)] == [True, True, True, False, False]


def test_counters_survive_restart_and_reset_next_day(tmp_path):
    day = ["2026-01-01"]
    path = str(tmp_path / "s.json")
    DemoGuard(path, per_ip_daily=1, today=lambda: day[0]).allow("a")
    g2 = DemoGuard(path, per_ip_daily=1, today=lambda: day[0])
    assert not g2.allow("a")
    day[0] = "2026-01-02"
    assert g2.allow("a")


def test_corrupt_state_file_is_treated_as_empty(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("not json")
    assert DemoGuard(str(p)).allow("a")
