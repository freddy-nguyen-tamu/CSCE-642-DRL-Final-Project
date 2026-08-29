import pandas as pd
from rl_trading.features.scaling import FeatureStandardizer
def test_scaler_uses_fit_rows_only():
    train=pd.DataFrame({"x":[1.,2.,3.]}); test=pd.DataFrame({"x":[1000.]}); s=FeatureStandardizer(["x"]).fit(train); before=s.mean_["x"]; s.transform(test); assert s.mean_["x"]==before==2.0
