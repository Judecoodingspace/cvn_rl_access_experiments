"""Domain-matched generator, held-out selection, shared shape and immutable resume."""
import copy
from pathlib import Path
import shutil
import numpy as np
import pytest

from cvn_rl.experiments.r5c5_v1 import protocol, matched_occupancy as occ
from cvn_rl.experiments.r5c5_v1.physics_stream import physical_entry, StreamingPhysics

PROJECT=protocol.ROOT


@pytest.mark.parametrize("regime",["competitive","abundant"])
def test_markov_training_trace_is_bitwise_shared_physics_occupancy(regime):
    entry=protocol.read_json(PROJECT/protocol.CONFIG)
    trace=occ.idle_trace(entry,regime,43001,131,10)
    stream=StreamingPhysics(physical_entry(entry,10,regime),43001,131,1,"test",0,37)
    shared=np.concatenate([~chunk.arrays["occupancy"] for chunk in stream]).astype(np.float32)
    np.testing.assert_array_equal(trace,shared)


def test_occupancy_window_excludes_current_and_future_target():
    trace=np.arange(101)[:,None].astype(np.float32)
    dataset=occ.Windows([trace],10)
    x,y=dataset[0]
    np.testing.assert_array_equal(x.numpy()[:,0],np.arange(50))
    assert float(y[0])==50
    trace[51:]=999
    np.testing.assert_array_equal(dataset[0][0].numpy(),x.numpy())


def test_true_pilot_training_and_strict_domain_loading_resume(tmp_path,monkeypatch):
    entry=protocol.read_json(PROJECT/protocol.CONFIG)
    entry["execution_scope"]="pilot"
    entry["output_root"]="tmp/r5c5_preflight_v1_occ_test"
    entry["occupancy_training"].update(pilot_slots=250,pilot_epochs=1,pilot_seed_counts={"train":1,"val":1,"test":1})
    for rel in ("src/cvn_rl/simulation/traffic.py","src/cvn_rl/experiments/r5c5_v1/matched_occupancy.py"):
        path=tmp_path/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(PROJECT/rel,path)
    monkeypatch.setattr(protocol,"ROOT",tmp_path)
    value=dict(entry=entry,protocol_hash=protocol.digest(entry),devices={"training":"cpu","server":"cpu"})
    result=occ.train(value)
    folder=Path(result["root"])
    with pytest.raises(ValueError,match="pilot"):
        occ.MatchedOccupancy(folder,entry)
    model=occ.MatchedOccupancy(folder,entry,allow_pilot=True)
    assert model.meta["parameter_hash"]!=model.meta["initial_parameter_hash"]
    assert model.predict(np.zeros((50,45)),forecast_origin_slot=50,source_upper_slot=49).shape==(45,)
    assert occ.train(value,resume=True)["resumed"]
    wrong=copy.deepcopy(entry)
    wrong["regimes"]["competitive"]["p01"] = .3
    with pytest.raises(ValueError,match="regimes"):
        occ.MatchedOccupancy(folder,wrong,allow_pilot=True)
    with pytest.raises(ValueError,match="formal"):
        occ.train(value,stage="formal")
    with (folder/"model.pt").open("ab") as handle:
        handle.write(b"corrupt")
    with pytest.raises(ValueError,match="hash"):
        occ.train(value,resume=True)
