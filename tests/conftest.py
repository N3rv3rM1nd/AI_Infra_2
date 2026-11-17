import pytest

from tests.fixture_utils import load_fixture, validate_case


@pytest.fixture(params=["hand_case_4t3e2", "hand_case_4t4e2_empty"])
def case(request):
    data = load_fixture(request.param)
    validate_case(data)
    return data
