import torch
from quant.quantize import pack_int4, unpack_int4

def test_round_trip():
    torch.manual_seed(0)
    w = torch.randint(-7, 8, (64, 128), dtype=torch.int8)
    assert torch.equal(w, unpack_int4(pack_int4(w))), "Round-trip packing/unpacking failed"

def test_edge_values():
    for v in (-7, 0, 7):
        q = torch.full((4, 16), v, dtype=torch.int8)
        assert torch.equal(unpack_int4(pack_int4(q)), q), f"Edge value packing/unpacking failed for value {v}"

def test_packed_shape_and_dtype():
    q = torch.randint(-7, 8, (5, 32), dtype=torch.int8)
    p = pack_int4(q)
    assert p.shape == (5, 16)
    assert p.dtype in (torch.uint8, torch.int8)

def test_hand_case():
    q = torch.tensor([[3, -5]], dtype=torch.int8)
    p = pack_int4(q)
    assert (p.item() & 0xFF) == 179