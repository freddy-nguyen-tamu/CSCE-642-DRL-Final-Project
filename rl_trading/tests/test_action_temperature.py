import numpy as np, pytest
from rl_trading.environments.constraints import normalize_long_only_weights
def test_lower_temperature_increases_concentration():
    a=np.array([-1.,0.,1.]); warm=normalize_long_only_weights(a,1.0); sharp=normalize_long_only_weights(a,0.25); assert sharp.max()>warm.max(); assert np.isclose(sharp.sum(),1); assert (sharp>=0).all()
@pytest.mark.parametrize("value",[0.0,-1.0])
def test_invalid_temperature_rejected(value):
    with pytest.raises(ValueError,match="temperature"): normalize_long_only_weights(np.array([0.,1.]),value)
