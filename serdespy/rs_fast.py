"""Fast, vectorized Reed-Solomon codec over GF(2^m) for SerDes FEC studies.

Implements the IEEE 802.3 Clause 91 codes RS(528,514) "KR4" and
RS(544,514) "KP4" (m = 10, field polynomial x^10 + x^3 + 1, generator
alpha = 2, first consecutive root alpha^0), and any other shortened
narrow-sense code over GF(2^m).

Codewords are processed in batches with NumPy. Syndromes are computed for
the whole batch at once, so error-free codewords cost almost nothing; only
codewords with non-zero syndromes go through Berlekamp-Massey, a vectorized
Chien search and Forney's algorithm.

The decoder is a bounded-distance decoder: it corrects any pattern of up to
t = (n - k) // 2 symbol errors and otherwise either reports failure or,
rarely, miscorrects to a different valid codeword (as any RS decoder must).
Its output is identical to the reference pure-Python decoder in
``serdespy.reedsolo`` for every received word, including failures.

Symbol order follows reedsolo: index 0 is the highest-degree coefficient,
the k message symbols come first and the n - k parity symbols last.
"""

import numpy as np

from .reedsolo import ReedSolomonError

__all__ = ["ReedSolomon", "ReedSolomonError", "RS_KR4", "RS_KP4"]


class ReedSolomon:
    """Shortened Reed-Solomon code RS(n, k) over GF(2^m).

    Parameters
    ----------
    n, k : int
        Codeword and message length in symbols (n - k must be even).
    m : int
        Bits per symbol.
    prim : int
        Field polynomial, e.g. 0x409 for x^10 + x^3 + 1.
    fcr : int
        First consecutive root: g(x) = prod_{j=0}^{n-k-1} (x - alpha^(fcr+j)).
    generator : int
        Primitive element alpha (as an integer field element).
    """

    def __init__(self, n, k, m=10, prim=0x409, fcr=0, generator=2):
        q = 1 << m
        if not 0 < k < n <= q - 1:
            raise ValueError(f"need 0 < k < n <= {q - 1}")
        if (n - k) % 2:
            raise ValueError("n - k must be even")
        self.n, self.k, self.m, self.prim, self.fcr = n, k, m, prim, fcr
        self.nsym = n - k
        self.t = self.nsym // 2
        self.q1 = q - 1
        # reedsolo-compatible attribute names
        self.nsize, self.c_exp, self.generator = n, m, generator

        # log / antilog tables (exp table doubled to avoid a modulo)
        exp = np.zeros(2 * self.q1, dtype=np.int64)
        log = np.full(q, -1, dtype=np.int64)
        x = 1
        for i in range(self.q1):
            exp[i] = x
            if log[x] != -1:
                raise ValueError("generator is not primitive for this field polynomial")
            log[x] = i
            x = self._mul_slow(x, generator)
        exp[self.q1:] = exp[: self.q1]
        self._exp, self._log = exp, log

        # generator polynomial, highest degree first
        g = [1]
        for j in range(self.nsym):
            root = self._pow(generator, fcr + j)
            g = self._poly_mul(g, [1, root])
        self.gen = np.array(g, dtype=np.int64)          # length nsym + 1, g[0] = 1
        self._gen_log = self._log[self.gen[1:]]          # all non-zero for a valid code

        # syndrome evaluation: S_j = sum_i c_i * alpha^((fcr + j) * (n - 1 - i))
        deg = np.arange(n - 1, -1, -1, dtype=np.int64)
        j = np.arange(self.nsym, dtype=np.int64)[:, None]
        self._syn_exp = ((fcr + j) * deg[None, :]) % self.q1   # (nsym, n), in units of log(alpha)
        self._alpha_log = self._log[generator]
        # Chien search: candidate locator X_i = alpha^(n-1-i); evaluate Lambda(X_i^-1)
        self._pos_deg = deg

    # ----- scalar field helpers (used only at set-up and in Berlekamp-Massey)
    def _mul_slow(self, a, b):
        r = 0
        while b:
            if b & 1:
                r ^= a
            b >>= 1
            a <<= 1
            if a >> self.m:
                a ^= self.prim
        return r

    def _mul(self, a, b):
        if a == 0 or b == 0:
            return 0
        return int(self._exp[self._log[a] + self._log[b]])

    def _div(self, a, b):
        if b == 0:
            raise ZeroDivisionError
        if a == 0:
            return 0
        return int(self._exp[(self._log[a] - self._log[b]) % self.q1])

    def _pow(self, a, p):
        if a == 0:
            return 0
        return int(self._exp[(self._log[a] * p) % self.q1])

    def _poly_mul(self, p, r):
        out = [0] * (len(p) + len(r) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(r):
                out[i + j] ^= self._mul(a, b)
        return out

    # ----- vectorized field multiply of an array by a non-zero constant (given as log)
    def _vmul_const_log(self, a, clog):
        a = np.asarray(a, dtype=np.int64)
        out = self._exp[(self._log[a] + clog) % self.q1]
        return np.where(a == 0, 0, out)

    # ------------------------------------------------------------------ encode
    def encode_batch(self, msgs):
        """Encode a (B, k) array of message symbols; returns (B, n) codewords."""
        msgs = np.atleast_2d(np.asarray(msgs, dtype=np.int64))
        if msgs.shape[1] != self.k:
            raise ValueError(f"messages must have {self.k} symbols")
        if msgs.size and (msgs.min() < 0 or msgs.max() > self.q1):
            raise ValueError(f"symbols must be in [0, {self.q1}]")
        B = msgs.shape[0]
        reg = np.zeros((B, self.nsym), dtype=np.int64)      # remainder, highest degree first
        for i in range(self.k):
            fb = msgs[:, i] ^ reg[:, 0]
            reg[:, :-1] = reg[:, 1:]
            reg[:, -1] = 0
            nz = fb != 0
            if nz.any():
                prod = self._exp[(self._log[fb[nz]][:, None] + self._gen_log[None, :]) % self.q1]
                reg[nz] ^= prod
        return np.concatenate([msgs, reg], axis=1)

    # ------------------------------------------------------------------ decode
    def syndromes_batch(self, words):
        """Syndromes S_0..S_{n-k-1} of a (B, n) array of received words."""
        words = np.atleast_2d(np.asarray(words, dtype=np.int64))
        B = words.shape[0]
        S = np.zeros((B, self.nsym), dtype=np.int64)
        rows, cols = np.nonzero(words)
        if rows.size < 0.05 * words.size:
            # sparse path (e.g. Monte Carlo on the all-zeros codeword): only
            # non-zero symbols contribute, so cost scales with the error count
            if rows.size:
                lw = self._log[words[rows, cols]]
                e = (lw[:, None] + self._alpha_log * self._syn_exp[:, cols].T) % self.q1
                vals = self._exp[e]                                  # (nnz, nsym)
                for j in range(self.nsym):
                    np.bitwise_xor.at(S[:, j], rows, vals[:, j])
            return S
        chunk = max(1, 2_000_000 // (self.nsym * self.n))
        for s in range(0, B, chunk):
            w = words[s:s + chunk]
            lw = self._log[w]                                   # -1 where symbol == 0
            e = (lw[:, None, :] + self._alpha_log * self._syn_exp[None, :, :]) % self.q1
            terms = np.where(lw[:, None, :] >= 0, self._exp[e], 0)
            S[s:s + chunk] = np.bitwise_xor.reduce(terms, axis=2)
        return S

    def _berlekamp_massey(self, S):
        """Error-locator polynomial Lambda (lowest degree first) from syndromes."""
        C = [1]
        Bp = [1]
        L, mm, b = 0, 1, 1
        for nn in range(self.nsym):
            d = S[nn]
            for i in range(1, L + 1):
                if i < len(C) and C[i]:
                    d ^= self._mul(C[i], S[nn - i])
            if d == 0:
                mm += 1
                continue
            coef = self._div(d, b)
            T = list(C)
            need = len(Bp) + mm
            if len(C) < need:
                C = C + [0] * (need - len(C))
            for i, bv in enumerate(Bp):
                if bv:
                    C[i + mm] ^= self._mul(coef, bv)
            if 2 * L <= nn:
                L = nn + 1 - L
                Bp, b, mm = T, d, 1
            else:
                mm += 1
        while len(C) > 1 and C[-1] == 0:
            C.pop()
        return C, L

    def _correct_one(self, word, S):
        """Return the corrected word, or None if uncorrectable."""
        lam, L = self._berlekamp_massey(S)
        deg = len(lam) - 1
        if deg != L or deg == 0 or deg > self.t:
            return None
        lam_arr = np.array(lam, dtype=np.int64)
        # Chien search over the n valid positions: Lambda(alpha^-(n-1-i)) == 0
        lam_log = self._log[lam_arr]                            # (deg+1,)
        pw = np.arange(deg + 1, dtype=np.int64)[:, None]
        e = (lam_log[:, None] - self._alpha_log * pw * self._pos_deg[None, :]) % self.q1
        terms = np.where(lam_log[:, None] >= 0, self._exp[e], 0)
        vals = np.bitwise_xor.reduce(terms, axis=0)
        pos = np.nonzero(vals == 0)[0]
        if pos.size != deg:
            return None
        # Forney: Omega = S(x) * Lambda(x) mod x^(n-k)  (lowest degree first)
        omega = [0] * self.nsym
        for i, sv in enumerate(S):
            if sv:
                for j, lv in enumerate(lam):
                    if lv and i + j < self.nsym:
                        omega[i + j] ^= self._mul(sv, lv)
        # formal derivative: odd-power coefficients
        dlam = [lam[i] if i % 2 == 1 else 0 for i in range(1, len(lam))]
        out = np.array(word, dtype=np.int64)
        for p in pos:
            xlog = (self._alpha_log * int(self._pos_deg[p])) % self.q1   # log X
            xinv_log = (-xlog) % self.q1

            def ev(poly):
                acc = 0
                for i, c in enumerate(poly):
                    if c:
                        acc ^= int(self._exp[(self._log[c] + i * xinv_log) % self.q1])
                return acc

            num = ev(omega)
            den = ev(dlam)
            if den == 0:
                return None
            # e = X^(1 - fcr) * Omega(X^-1) / Lambda'(X^-1)
            mag = self._div(num, den)
            if mag:
                mag = int(self._exp[(self._log[mag] + (1 - self.fcr) * xlog) % self.q1])
            out[p] ^= mag
        # a valid correction must land on a codeword
        if np.any(self.syndromes_batch(out[None, :])[0]):
            return None
        return out

    def decode_batch(self, words):
        """Decode a (B, n) array of received words.

        Returns
        -------
        msgs : (B, k) int array
            Corrected message symbols (uncorrectable words are passed through
            uncorrected).
        ok : (B,) bool array
            False where the word was detected as uncorrectable.
        n_corrected : (B,) int array
            Number of symbols changed by the decoder.
        """
        words = np.atleast_2d(np.asarray(words, dtype=np.int64))
        if words.shape[1] != self.n:
            raise ValueError(f"received words must have {self.n} symbols")
        S = self.syndromes_batch(words)
        out = words.copy()
        ok = np.ones(words.shape[0], dtype=bool)
        ncorr = np.zeros(words.shape[0], dtype=np.int64)
        for r in np.nonzero(S.any(axis=1))[0]:
            fixed = self._correct_one(words[r], [int(v) for v in S[r]])
            if fixed is None:
                ok[r] = False
            else:
                ncorr[r] = int(np.count_nonzero(fixed != words[r]))
                out[r] = fixed
        return out[:, : self.k], ok, ncorr

    # ------------------------------------------- reedsolo-compatible interface
    def encode(self, msg):
        """Encode a 1-D symbol sequence (chunked into k-symbol pieces like reedsolo)."""
        msg = np.asarray(msg, dtype=np.int64).ravel()
        out = []
        for s in range(0, msg.size, self.k):
            chunk = msg[s:s + self.k]
            pad = self.k - chunk.size
            cw = self.encode_batch(np.concatenate([np.zeros(pad, np.int64), chunk])[None, :])[0]
            out.append(cw[pad:])
        return np.concatenate(out) if out else np.zeros(0, np.int64)

    def decode(self, data):
        """Decode a 1-D symbol sequence; returns (message, codeword, positions).

        Matches serdespy's bundled reedsolo: an uncorrectable chunk is passed
        through unchanged (as a real FEC forwards an uncorrectable frame)
        rather than raising. Use decode_batch to get per-codeword flags.
        """
        data = np.asarray(data, dtype=np.int64).ravel()
        msgs, cws, errpos = [], [], []
        for s in range(0, data.size, self.n):
            chunk = data[s:s + self.n]
            pad = self.n - chunk.size
            if chunk.size <= self.nsym:
                raise ValueError("chunk too short to contain a message")
            word = np.concatenate([np.zeros(pad, np.int64), chunk])
            m, ok, _ = self.decode_batch(word[None, :])
            if ok[0]:
                full = np.concatenate([m[0], self.encode_batch(m)[0, self.k:]])
            else:
                full = word
            msgs.append(m[0][pad:])
            cws.append(full[pad:])
            errpos.extend(int(i) - pad + s for i in np.nonzero(full != word)[0])
        return np.concatenate(msgs), np.concatenate(cws), errpos


def RS_KR4():
    """IEEE 802.3 Clause 91 RS(528,514), t = 7."""
    return ReedSolomon(528, 514)


def RS_KP4():
    """IEEE 802.3 Clause 91 RS(544,514), t = 15."""
    return ReedSolomon(544, 514)
