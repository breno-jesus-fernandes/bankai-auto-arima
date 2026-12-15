import bankai_auto_arima


def test_native_module_imports():
    assert callable(bankai_auto_arima.sarima_loglike)
