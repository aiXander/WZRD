"""A short night through the whole loop. The night's own checks read the engine's call log and the cloud's rows, so this
guards the wiring between the parts the other tests cover one at a time."""

from crowd_conductor.simulate import Night, run_night


async def test_a_short_night_passes_every_check(tmp_path):
    report = await run_night(Night(minutes=40, ideas=24, rate=3, make_s=75, speed=120, quiet=True), tmp_path)
    failures = [(name, detail) for name, ok, detail in report.checks if not ok]
    assert not failures, failures
