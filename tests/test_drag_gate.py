"""Phase 4.2 / T08 — DragGate (pure)."""



from holocontrol.platform.button import DragGate


def test_gate_blocks_small_movements():
    g = DragGate(8.0)
    for _ in range(5):
        assert g.allow(1.0, 0.0) is False
    assert g.engaged is False


def test_gate_opens_after_the_slop_and_stays_open():
    g = DragGate(8.0)
    # 8.0 pt total strictly greater than 8.0 slop opens the gate.
    crossed = False
    for dx in [4.0, 4.5]:
        if g.allow(dx, 0.0):
            crossed = True
            break
    assert crossed
    # Once crossed, every subsequent call (even a tiny one) is allowed.
    for dx in [0.1, 0.01, 5.0]:
        assert g.allow(dx, 0.0) is True
    assert g.engaged is True


def test_gate_resets_on_button_down():
    g = DragGate(8.0)
    for _ in range(20):
        g.allow(1.0, 0.0)
    assert g.engaged is True
    g.on_button_down()
    assert g.engaged is False
    assert g.travelled_points == 0.0


def test_zero_slop_allows_everything():
    g = DragGate(0.0)
    # Even a tiny non-zero move crosses (0.0 is not > 0.0, but hypot returns
    # 0.0 for (0, 0) which means the gate never engages for (0, 0)).
    assert g.allow(0.5, 0.0) is True
    assert g.engaged is True
