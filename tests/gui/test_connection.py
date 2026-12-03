from so101_studio.gui import connection as c

PY = "C:/env/python.exe"


def test_port_string_round_trip():
    assert c.port_string("esp32", "COM5") == "esp32:COM5"
    assert c.port_string("direct", "COM3") == "COM3"
    assert c.parse_port("esp32:COM5") == ("esp32", "COM5")
    assert c.parse_port("COM3") == ("direct", "COM3")


def test_write_local_port_keeps_comments_and_other_keys(tmp_path):
    p = tmp_path / "local.yaml"
    p.write_text("# 이 PC 전용\narm: so101_follower_01\nport: COM3\n", encoding="utf-8")
    c.write_local_port(p, "esp32:COM5")
    assert p.read_text(encoding="utf-8") == "# 이 PC 전용\narm: so101_follower_01\nport: esp32:COM5\n"
    q = tmp_path / "new.yaml"
    c.write_local_port(q, "COM7")
    assert q.read_text(encoding="utf-8").endswith("port: COM7\n")


def test_relaunch_argv_toggles_sim():
    real = [PY, "-m", "so101_studio", "gui"]
    assert c.relaunch_argv(real, True) == [PY, "-m", "so101_studio", "--sim", "gui"]
    sim = [PY, "-m", "so101_studio", "--sim", "--sim-engine", "mujoco", "--sim-viewer", "--speed", "30", "gui"]
    assert c.relaunch_argv(sim, False) == [PY, "-m", "so101_studio", "--speed", "30", "gui"]
    assert c.relaunch_argv(sim, True)[3] == "--sim"
    assert c.relaunch_argv([PY, "-m", "so101_studio.gui"], True) == [PY, "-m", "so101_studio.gui", "--sim"]
