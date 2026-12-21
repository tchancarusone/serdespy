from .reedsolo import RSCodec, ReedSolomonError
import numpy as np
from .signal import *

from .rs_fast import ReedSolomon, RS_KR4, RS_KP4

# PAM4 Gray mapping used throughout serdespy: bits (b0, b1) -> symbol
_GRAY_ENC = np.array([[0, 1], [3, 2]], dtype=np.uint8)            # _GRAY_ENC[b0, b1]
_GRAY_DEC = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.uint8)


def RS_KR4_reference():
    """Pure-Python reference codec for RS(528,514); slow, kept for testing."""
    return RSCodec(nsym=14, nsize=528, c_exp=10)


def RS_KP4_reference():
    """Pure-Python reference codec for RS(544,514); slow, kept for testing."""
    return RSCodec(nsym=30, nsize=544, c_exp=10)


def bin_seq2int_seq(bin_seq):
    """Pack a bit sequence (MSB first) into 10-bit integer symbols."""
    bin_seq = np.asarray(bin_seq)
    if bin_seq.size % 10 != 0:
        print('Error: bin_seq must have length divisible by 10')
        return False
    words = bin_seq.reshape(-1, 10).astype(np.int64)
    return words @ (1 << np.arange(9, -1, -1, dtype=np.int64))


def int_seq2bin_seq(int_seq):
    """Unpack 10-bit integer symbols into a bit sequence (MSB first)."""
    int_seq = np.asarray(int_seq, dtype=np.int64).ravel()
    shifts = np.arange(9, -1, -1, dtype=np.int64)
    return ((int_seq[:, None] >> shifts) & 1).astype(np.uint8).ravel()


def bits_to_pam4_gray(bits):
    """Map bit pairs (b0, b1) to Gray-coded PAM4 symbols 0..3."""
    b = np.asarray(bits, dtype=np.int64).reshape(-1, 2)
    return _GRAY_ENC[b[:, 0], b[:, 1]]


def pam4_gray_to_bits(symbols):
    """Inverse of bits_to_pam4_gray."""
    return _GRAY_DEC[np.asarray(symbols, dtype=np.int64)].ravel()


def bin2int(x):
    x = [int(v) for v in x]
    y = 0
    y += x[0]*512
    y += x[1]*256
    y += x[2]*128
    y += x[3]*64
    y += x[4]*32
    y += x[5]*16
    y += x[6]*8
    y += x[7]*4
    y += x[8]*2
    y += x[9]*1
    return y

def int2bin(x):
    y = np.zeros(10,dtype = np.uint8)
    y[0] = x // 512
    r = x % 512
    y[1] = r // 256
    r = r % 256
    y[2] = r // 128
    r = r % 128
    y[3] = r // 64
    r = r % 64
    y[4] = r // 32
    r = r % 32
    y[5] = r // 16
    r = r % 16
    y[6] = r // 8
    r = r % 8
    y[7] = r // 4
    r = r % 4
    y[8] = r // 2
    r = r % 2
    y[9] = r // 1
    return y

def rs_encode(bin_seq, encoder, pam4=True):
    """RS-encode a bit sequence; returns bits, or Gray PAM4 symbols if pam4."""
    data_in_int = bin_seq2int_seq(bin_seq)
    data_in_enc = int_seq2bin_seq(np.asarray(encoder.encode(data_in_int)))
    if pam4:
        return bits_to_pam4_gray(data_in_enc).astype(np.uint8)
    return data_in_enc


def rs_decode(symbols_out_enc, encoder, pam4=True):
    """Decode bits (or Gray PAM4 symbols if pam4); returns the message bits.

    Uncorrectable codewords are passed through uncorrected, as before.
    For per-codeword success flags use encoder.decode_batch.
    """
    if pam4:
        data_out_enc = pam4_gray_to_bits(symbols_out_enc)
    else:
        data_out_enc = np.asarray(symbols_out_enc)
    data_out_enc_int = bin_seq2int_seq(data_out_enc)
    data_out_int = np.asarray(encoder.decode(data_out_enc_int)[0])
    return int_seq2bin_seq(data_out_int)
