import numpy as np

from app.vector_store import VectorFaceIndex


def test_vector_index_match_and_threshold():
    v_alice = np.zeros(128, dtype=np.float32)
    v_alice[0] = 1.0
    v_bob = np.zeros(128, dtype=np.float32)
    v_bob[1] = 1.0

    index = VectorFaceIndex(threshold=0.5)
    index.build({"Alice": [v_alice], "Bob": [v_bob]})
    assert index.size == 2

    res_alice = index.search(v_alice)
    assert res_alice.matched is True
    assert res_alice.name == "Alice"
    assert res_alice.confidence == 100.0

    # Orthogonal vector should not match
    v_unknown = np.zeros(128, dtype=np.float32)
    v_unknown[2] = 1.0
    res_unknown = index.search(v_unknown)
    assert res_unknown.matched is False
    assert res_unknown.name is None
