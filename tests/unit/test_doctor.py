from travelstudio.doctor import REQUIRED_FILTERS, parse_filters, parse_swap, run_doctor


def test_parse_swap():
    assert parse_swap("total = 18432.00M  used = 17724.19M  free = 707.81M  (encrypted)") == (18432.0, 17724.19)


def test_parse_filters():
    text = " ... lut3d            V->V       Adjust colors using a 3D LUT.\n T.. scale V->V Scale\n"
    assert {"lut3d", "scale"} <= parse_filters(text)


def test_run_doctor_on_this_machine():
    checks = {(c.area, c.name): c for c in run_doctor()}
    assert checks[("tools", "ffmpeg")].status == "ok"
    assert checks[("tools", "ffmpeg filters")].status == "ok", checks[("tools", "ffmpeg filters")].detail
    assert ("hardware", "swap") in checks and ("apps", "DaVinci Resolve") in checks
    assert all(c.status in {"ok", "warn", "missing", "info"} for c in checks.values())
    assert set(REQUIRED_FILTERS) >= {"lut3d", "signalstats"}


def test_parse_resolve_output():
    from travelstudio.doctor import parse_resolve_output
    good = '{"product": "DaVinci Resolve Studio", "version": "21.1.1"}'
    assert parse_resolve_output("noise\n" + good + "\ntrailing log\n") == {
        "product": "DaVinci Resolve Studio", "version": "21.1.1"}
    assert parse_resolve_output("null") is None
    assert parse_resolve_output("garbage\n[1, 2]\n") is None
    assert parse_resolve_output("") is None


def test_run_doctor_survives_empty_command_output(monkeypatch):
    from travelstudio import doctor
    monkeypatch.setattr(doctor, "_out", lambda cmd, timeout=30: (0, ""))
    checks = doctor.run_doctor()
    assert checks and all(isinstance(c, doctor.Check) for c in checks)


def test_encoder_exact_match(monkeypatch):
    from travelstudio import doctor

    def fake(cmd, timeout=30):
        return (0, " V libx264rgb foo\n") if "-encoders" in cmd else (0, "")
    monkeypatch.setattr(doctor, "_out", fake)
    enc = {c.name: c for c in doctor.run_doctor()}["encoders"]
    assert enc.status == "missing"


def test_m2_checks_present():
    from travelstudio.doctor import m2_checks
    names = {c.name for c in m2_checks()}
    assert {"opencv", "faster-whisper", "pyscenedetect", "yunet model", "whisper small"} <= names
