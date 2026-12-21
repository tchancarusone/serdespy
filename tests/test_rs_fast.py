"""Tests for the fast Reed-Solomon codec (serdespy.rs_fast)."""
import numpy as np
import pytest

import serdespy as sdp
from serdespy.reedsolo import ReedSolomonError, rs_calc_syndromes

CODES = [("KR4", sdp.RS_KR4, sdp.RS_KR4_reference), ("KP4", sdp.RS_KP4, sdp.RS_KP4_reference)]


@pytest.fixture(params=CODES, ids=[c[0] for c in CODES])
def codes(request):
    _, fast, ref = request.param
    return fast(), ref()


def _ref_decode(ref, word, nsym):
    """Reference verdict: serdespy's reedsolo passes uncorrectable words through silently."""
    try:
        msg, full, _ = ref.decode([int(v) for v in word])
    except ReedSolomonError:
        return False, None
    full = np.array(full, dtype=np.int64)
    silent_fail = np.array_equal(full, word) and max(rs_calc_syndromes([int(v) for v in word], nsym, 0, 2)) > 0
    return (not silent_fail), np.array(msg, dtype=np.int64)


def test_parameters_match_ieee_802_3(codes):
    fast, _ = codes
    assert fast.m == 10 and fast.prim == 0x409 and fast.fcr == 0 and fast.generator == 2
    assert (fast.n, fast.k) in [(528, 514), (544, 514)]


def test_encoder_matches_reference(codes):
    fast, ref = codes
    rng = np.random.default_rng(1)
    M = rng.integers(0, 1024, (40, fast.k))
    C = fast.encode_batch(M)
    for m, c in zip(M, C):
        assert np.array_equal(c, np.array(ref.encode(list(m)), dtype=np.int64))
    assert not fast.syndromes_batch(C).any()


def test_corrects_up_to_t_errors(codes):
    fast, _ = codes
    rng = np.random.default_rng(2)
    M = rng.integers(0, 1024, (200, fast.k))
    W = fast.encode_batch(M)
    for i, row in enumerate(W):
        e = i % (fast.t + 1)
        pos = rng.choice(fast.n, size=e, replace=False)
        row[pos] ^= rng.integers(1, 1024, e)
    out, ok, ncorr = fast.decode_batch(W)
    assert ok.all()
    np.testing.assert_array_equal(out, M)
    np.testing.assert_array_equal(ncorr, np.arange(200) % (fast.t + 1))


def test_t_plus_one_errors_detected_not_miscorrected(codes):
    fast, _ = codes
    rng = np.random.default_rng(3)
    M = rng.integers(0, 1024, (300, fast.k))
    W = fast.encode_batch(M)
    for row in W:
        pos = rng.choice(fast.n, size=fast.t + 1, replace=False)
        row[pos] ^= rng.integers(1, 1024, fast.t + 1)
    out, ok, _ = fast.decode_batch(W)
    assert not ok.any()
    np.testing.assert_array_equal(out, W[:, : fast.k])   # passed through


def test_constructed_miscorrection_lands_on_neighbour(codes):
    fast, _ = codes
    rng = np.random.default_rng(4)
    g = fast.encode_batch(np.r_[np.zeros(fast.k - 1, np.int64), 1][None])[0]   # weight 2t+1
    support = np.nonzero(g)[0]
    assert support.size == 2 * fast.t + 1
    A = fast.encode_batch(rng.integers(0, 1024, (1, fast.k)))[0]
    B = A ^ g
    for j in range(1, fast.t + 1):
        w = A.copy()
        idx = rng.choice(support, size=support.size - j, replace=False)
        w[idx] = B[idx]
        out, ok, _ = fast.decode_batch(w[None])
        assert ok[0] and np.array_equal(out[0], B[: fast.k])


def test_sparse_and_dense_syndromes_agree(codes):
    fast, _ = codes
    rng = np.random.default_rng(5)
    E = np.zeros((50, fast.n), np.int64)
    mask = rng.random(E.shape) < 0.01
    E[mask] = rng.integers(1, 1024, mask.sum())
    S_sparse = fast.syndromes_batch(E)
    C = fast.encode_batch(rng.integers(1, 1024, (50, fast.k)))
    np.testing.assert_array_equal(fast.syndromes_batch(C ^ E), S_sparse)


def test_legacy_api_round_trip_pam4(codes):
    fast, ref = codes
    rng = np.random.default_rng(6)
    data = rng.integers(0, 2, fast.k * 10 * 2).astype(np.uint8)
    sym = sdp.rs_encode(data, fast, pam4=True)
    assert np.array_equal(sym, sdp.rs_encode(data, ref, pam4=True))
    rx = sym.copy()
    rx[rng.choice(rx.size, 5, replace=False)] ^= 1
    np.testing.assert_array_equal(sdp.rs_decode(rx, fast), data)


@pytest.mark.slow
def test_decoder_matches_reference_exhaustively(codes):
    fast, ref = codes
    rng = np.random.default_rng(7)
    C = fast.encode_batch(rng.integers(0, 1024, (50, fast.k)))
    words = []
    for e in range(0, 2 * fast.t + 2):
        for _ in range(25):
            w = C[rng.integers(len(C))].copy()
            pos = rng.choice(fast.n, size=e, replace=False)
            w[pos] ^= rng.integers(1, 1024, e)
            words.append(w)
    words += list(rng.integers(0, 1024, (40, fast.n)))
    W = np.array(words)
    out, ok, _ = fast.decode_batch(W)
    for w, o, k_ok in zip(W, out, ok):
        r_ok, r_msg = _ref_decode(ref, w, fast.nsym)
        assert r_ok == k_ok
        if r_msg is not None:
            np.testing.assert_array_equal(r_msg, o)


@pytest.mark.slow
def test_matches_galois_library(codes):
    galois = pytest.importorskip("galois")
    fast, _ = codes
    GF = galois.GF(2**10, irreducible_poly=0x409)
    parent = galois.ReedSolomon(1023, 1023 - fast.nsym, field=GF, alpha=GF(2), c=0, systematic=True)
    rng = np.random.default_rng(8)
    M = rng.integers(0, 1024, (60, fast.k))
    C = fast.encode_batch(M)
    assert np.array_equal(C, np.asarray(parent.encode(GF(M))).astype(np.int64))
    W = C.copy()
    for i, row in enumerate(W):
        e = i % (2 * fast.t + 1)
        pos = rng.choice(fast.n, size=e, replace=False)
        row[pos] ^= rng.integers(1, 1024, e)
    out, ok, _ = fast.decode_batch(W)
    gm, gn = parent.decode(GF(W), return_errors=True)
    np.testing.assert_array_equal(ok, np.asarray(gn) >= 0)
    np.testing.assert_array_equal(out[ok], np.asarray(gm).astype(np.int64)[ok])
