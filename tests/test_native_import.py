import bankai_auto_arima as baa


def test_native_module_imports():
    assert baa.__version__ == "1.0.0"
    assert hasattr(baa, "StatsForecast")
    assert hasattr(baa, "AutoARIMA")
    assert callable(baa.ndiffs)
    assert callable(baa.nsdiffs)
