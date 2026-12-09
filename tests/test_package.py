import chargedup


def test_version_is_a_string():
    assert isinstance(chargedup.__version__, str)
    assert chargedup.__version__
