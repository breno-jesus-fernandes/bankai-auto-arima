import bankai_auto_arima as baa


def test_native_module_imports():
    assert baa.__version__ == "0.2.0a2"
    assert hasattr(baa, "StatsForecast")
    assert hasattr(baa, "AutoARIMA")
    assert callable(baa.ndiffs)
    assert callable(baa.nsdiffs)
