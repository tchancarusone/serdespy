import numpy as np
import pytest

import serdespy as sdp


def test_prbs_periods_and_balance():
    for gen, n in [(sdp.prbs7, 7), (sdp.prbs13, 13)]:
        seq = gen(1)
        assert seq.size == 2**n - 1
        # maximal-length sequence: one more 1 than 0
        assert int(seq.sum()) == 2 ** (n - 1)


def test_rlgc_returns_complex128_abcd():
    f = np.linspace(1e6, 50e9, 101)
    s = sdp.rlgc(10.0, 250e-9, 0.0, 100e-12, 0.1, f)
    assert s.shape == (f.size, 2, 2)
    assert s.dtype == np.complex128
    # reciprocal network: det(ABCD) = AD - BC = 1
    det = s[:, 0, 0] * s[:, 1, 1] - s[:, 0, 1] * s[:, 1, 0]
    np.testing.assert_allclose(det, 1.0, atol=1e-9)


def test_bin2int_full_10bit_range():
    # NumPy 2 regression: uint8 inputs used to overflow at the 512 weight
    bits = np.ones(10, dtype=np.uint8)
    assert sdp.bin2int(bits) == 1023
    for v in (0, 1, 512, 777, 1023):
        assert sdp.bin2int(sdp.int2bin(v).astype(np.uint8)) == v


@pytest.mark.parametrize("make_code, t", [(sdp.RS_KR4, 7), (sdp.RS_KP4, 15)])
def test_reed_solomon_corrects_up_to_t_symbol_errors(make_code, t):
    rng = np.random.default_rng(0)
    code = make_code()
    n_info_bits = (code.nsize - code.nsym) * 10
    data = rng.integers(0, 2, n_info_bits).astype(np.uint8)
    enc = sdp.rs_encode(data, code, pam4=False).copy()
    # corrupt t distinct 10-bit symbols
    for s in rng.choice(enc.size // 10, size=t, replace=False):
        enc[s * 10] ^= 1
    dec = sdp.rs_decode(enc, code, pam4=False)
    np.testing.assert_array_equal(np.asarray(dec)[:n_info_bits], data)


def test_tx_bandwidth_sets_requested_3db_point(monkeypatch):
    # NameError regression (sdp.freq2impulse inside the package) and units check
    import serdespy.transmitter as T

    captured = {}
    orig = T.freq2impulse

    def spy(H, f):
        h, t = orig(H, f)
        captured["h"] = h
        return h, t

    monkeypatch.setattr(T, "freq2impulse", spy)
    data = np.tile([0] * 64 + [1] * 64, 4).astype(np.uint8)
    tx = sdp.Transmitter(data, np.array([-1, 1]), 25e9)
    tx.oversample(64)
    tx.gaussian_jitter(1e-9)
    tx.tx_bandwidth(freq_bw=20e9)

    dt = tx.UI / 64
    h = captured["h"][: int(4 / (20e9 * dt))]
    n = 1 << 18
    H = np.abs(np.fft.rfft(h, n))
    f = np.fft.rfftfreq(n, dt)
    f3db = f[np.argmax(H / H[0] < 1 / np.sqrt(2))]
    assert f3db == pytest.approx(20e9, rel=0.02)
