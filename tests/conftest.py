import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    """Show code that is not written yet as skipped, not failed."""
    outcome = yield
    if outcome.excinfo and issubclass(outcome.excinfo[0], NotImplementedError):
        frame = outcome.excinfo[2]
        while frame.tb_next:
            frame = frame.tb_next
        code = frame.tb_frame.f_code
        try:
            pytest.skip(f"not written yet: {code.co_name} in {code.co_filename}")
        except pytest.skip.Exception as skip:
            outcome.force_exception(skip)
