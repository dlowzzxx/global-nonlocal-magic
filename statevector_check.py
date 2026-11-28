#!/usr/bin/env python3
"""Independent state-vector check for the five-qubit perfect code results.

Python 3 standard library only (no NumPy). Unlike verify.py, which works with
phase-free Pauli strings and the symplectic picture, this script builds explicit
32-component codeword vectors, applies explicit 2x2 unitaries and Pauli strings,
and measures every one of the 4^5 Pauli expectation values directly.

Checked on 40 sampled (logical state, local frame) pairs:
  * reduced-state spectra: rho_A^2 = 2^-r rho_A with r = min(|A|, 5-|A|)   (AME)
  * unrotated fourth moment F = 16 + 16 q                                   (Eq. 7)
  * three-body formula Tr[(A_S A_S^T)^2] = q in every frame, triple, row    (Eq. 20)
  * F_S <= q for triples, F_S <= 3 - max d_i for four-site supports   (Eqs. 11-13)
  * F_5 <= (sqrt(6q) + sqrt(3(1-q) d_i d_j d_k))^2 for every triple        (Eq. 18)
  * rigidity bound F <= 16 + 16 q - D/5, and the sharper two-case bound     (Eq. 9)
Plus the named states of Corollary 6 and the Hamiltonian of Corollary 8.

These are floating-point spot checks. They support, and do not replace, the proof.
"""
import cmath
import math
import random
from itertools import combinations, product

N = 5
DIM = 1 << N
PAULI = 'IXYZ'
GENERATORS = ('XZZXI', 'IXZZX', 'XIXZZ', 'ZXIXZ')
STRINGS = [''.join(s) for s in product(PAULI, repeat=N)]
TOL = 1e-9


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def bit(index, site):
    """Value of qubit `site` (0 = leftmost tensor factor) in basis state `index`."""
    return (index >> (N - 1 - site)) & 1


def pauli_action(string):
    """Return (target, phase) lists with P|b> = phase[b] |target[b]>."""
    target, phase = [], []
    for b in range(DIM):
        t, ph = b, 1 + 0j
        for site, label in enumerate(string):
            if label == 'X':
                t ^= 1 << (N - 1 - site)
            elif label == 'Y':
                t ^= 1 << (N - 1 - site)
                ph *= -1j if bit(b, site) else 1j
            elif label == 'Z':
                ph *= -1 if bit(b, site) else 1
        target.append(t)
        phase.append(ph)
    return target, phase


ACTION = {s: pauli_action(s) for s in STRINGS}


def apply_pauli(string, vec):
    target, phase = ACTION[string]
    out = [0j] * DIM
    for b, amp in enumerate(vec):
        out[target[b]] += phase[b] * amp
    return out


def expectation(string, vec):
    target, phase = ACTION[string]
    value = sum((vec[target[b]].conjugate() * phase[b] * vec[b] for b in range(DIM)), 0j)
    require(abs(value.imag) < TOL, 'Pauli expectation is not real')
    return value.real


def normalize(vec):
    norm = math.sqrt(sum(abs(a) ** 2 for a in vec))
    return [a / norm for a in vec]


def codewords():
    """|0_L> = normalized projection of |00000> onto the code; |1_L> = XXXXX |0_L>."""
    vec = [0j] * DIM
    vec[0] = 1 + 0j
    for g in GENERATORS:
        moved = apply_pauli(g, vec)
        vec = [(a + b) / 2 for a, b in zip(vec, moved)]
    zero = normalize(vec)
    one = apply_pauli('XXXXX', zero)
    for g in GENERATORS:
        for v in (zero, one):
            diff = max(abs(a - b) for a, b in zip(apply_pauli(g, v), v))
            require(diff < TOL, 'codeword is not stabilized')
    require(abs(expectation('ZZZZZ', zero) - 1) < TOL, '|0_L> is not a +1 eigenstate of ZZZZZ')
    require(abs(expectation('ZZZZZ', one) + 1) < TOL, '|1_L> is not a -1 eigenstate of ZZZZZ')
    return zero, one


def logical_state(zero, one, alpha, beta):
    return normalize([alpha * a + beta * b for a, b in zip(zero, one)])


def unitary_from_quaternion(q):
    a, b, c, d = q
    return ((complex(a, b), complex(c, d)), (complex(-c, d), complex(a, -b)))


def random_unitary(rng, scale=None):
    """Haar-random SU(2) if scale is None, otherwise a rotation of size ~scale about a random axis."""
    if scale is None:
        q = [rng.gauss(0, 1) for _ in range(4)]
    else:
        axis = [rng.gauss(0, 1) for _ in range(3)]
        norm = math.sqrt(sum(x * x for x in axis))
        q = [1.0] + [scale * x / norm for x in axis]
    norm = math.sqrt(sum(x * x for x in q))
    return unitary_from_quaternion([x / norm for x in q])


def apply_local(unitary, site, vec):
    out = [0j] * DIM
    mask = 1 << (N - 1 - site)
    for b, amp in enumerate(vec):
        if amp == 0:
            continue
        s = bit(b, site)
        base = b & ~mask
        out[base] += unitary[0][s] * amp
        out[base | mask] += unitary[1][s] * amp
    return out


SIGMA = {
    'X': ((0, 1), (1, 0)),
    'Y': ((0, -1j), (1j, 0)),
    'Z': ((1, 0), (0, -1)),
}


def matmul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2)) for i in range(2))


def dagger(a):
    return tuple(tuple(complex(a[j][i]).conjugate() for j in range(2)) for i in range(2))


def rotation_defect(unitary):
    """d = 3 - sum_ab R_ab^4 for the SO(3) matrix R_ab = Tr(sigma_a U sigma_b U^dagger) / 2."""
    udag = dagger(unitary)
    total, row_norms = 0.0, [0.0, 0.0, 0.0]
    for i, a in enumerate('XYZ'):
        for b in 'XYZ':
            m = matmul(SIGMA[a], matmul(unitary, matmul(SIGMA[b], udag)))
            entry = (m[0][0] + m[1][1]) / 2
            require(abs(complex(entry).imag) < TOL, 'rotation matrix entry is not real')
            entry = complex(entry).real
            total += entry ** 4
            row_norms[i] += entry ** 2
    require(all(abs(r - 1) < TOL for r in row_norms), 'adjoint matrix is not orthogonal')
    return 3 - total


def reduced_density_matrix(vec, sites):
    rest = [s for s in range(N) if s not in sites]
    dim = 1 << len(sites)

    def index(a, c):
        idx = 0
        for k, s in enumerate(sites):
            idx |= ((a >> (len(sites) - 1 - k)) & 1) << (N - 1 - s)
        for k, s in enumerate(rest):
            idx |= ((c >> (len(rest) - 1 - k)) & 1) << (N - 1 - s)
        return idx

    rho = [[0j] * dim for _ in range(dim)]
    for c in range(1 << len(rest)):
        column = [vec[index(a, c)] for a in range(dim)]
        for a in range(dim):
            for b in range(dim):
                rho[a][b] += column[a] * column[b].conjugate()
    return rho


def check_flat_spectra(vec):
    """rho^2 = 2^-r rho and Tr rho = 1 hold iff the nonzero spectrum is 2^-r repeated 2^r times."""
    for k in range(1, N):
        r = min(k, N - k)
        for sites in combinations(range(N), k):
            rho = reduced_density_matrix(vec, sites)
            dim = len(rho)
            require(abs(sum(rho[a][a] for a in range(dim)) - 1) < TOL, 'reduced state has wrong trace')
            for a in range(dim):
                for b in range(dim):
                    square = sum(rho[a][c] * rho[c][b] for c in range(dim))
                    require(abs(square - rho[a][b] / 2 ** r) < TOL, f'spectrum on {sites} is not flat')


def support(string):
    return tuple(i for i, label in enumerate(string) if label != 'I')


BY_SUPPORT = {}
for _s in STRINGS:
    BY_SUPPORT.setdefault(support(_s), []).append(_s)


def three_body_invariant(values, triple, row_site):
    """Tr[(A A^T)^2] for the 3x9 flattening of the triple's correlation tensor."""
    rows = {label: [] for label in 'XYZ'}
    for s in sorted(BY_SUPPORT[triple]):
        rows[s[row_site]].append(values[s])
    gram = [[sum(x * y for x, y in zip(rows[a], rows[b])) for b in 'XYZ'] for a in 'XYZ']
    return sum(gram[i][j] ** 2 for i in range(3) for j in range(3))


def check_sample(vec, unitaries):
    """Run every per-sample check; return (q, D, F_rotated)."""
    raw = {s: expectation(s, vec) for s in STRINGS}
    x, y, z = raw['XXXXX'], raw['YYYYY'], raw['ZZZZZ']
    require(abs(x * x + y * y + z * z - 1) < TOL, 'logical Bloch vector is not unit length')
    q = x ** 4 + y ** 4 + z ** 4
    require(abs(sum(v ** 4 for v in raw.values()) - (16 + 16 * q)) < TOL, 'unrotated F != 16 + 16 q')

    rotated = vec
    for site, u in enumerate(unitaries):
        rotated = apply_local(u, site, rotated)
    check_flat_spectra(rotated)
    values = {s: expectation(s, rotated) for s in STRINGS}
    require(abs(sum(v * v for v in values.values()) - DIM) < 1e-8, 'purity sum rule failed')

    d = [rotation_defect(u) for u in unitaries]
    require(all(di > -TOL for di in d), 'negative frame defect')
    total_d = sum(d)

    moment = {S: sum(values[s] ** 4 for s in strings) for S, strings in BY_SUPPORT.items()}
    for S, f in moment.items():
        if len(S) in (1, 2):
            require(f < TOL, 'weight-one or weight-two correlation is nonzero')
        elif len(S) == 3:
            require(f <= q + TOL, 'three-body bound (11) violated')
            for row_site in S:
                require(abs(three_body_invariant(values, S, row_site) - q) < 1e-8,
                        'three-body formula (20) failed')
        elif len(S) == 4:
            require(f <= 3 - max(d[i] for i in S) + TOL, 'four-body bound (12) violated')
    f3 = sum(f for S, f in moment.items() if len(S) == 3)
    f4 = sum(f for S, f in moment.items() if len(S) == 4)
    f5 = moment[tuple(range(N))]
    require(f3 <= 10 * q + TOL, 'F_3 <= 10 q violated')
    require(f4 <= 15 - total_d + TOL, 'F_4 <= 15 - D violated')
    for i, j, k in combinations(range(N), 3):
        cap = (math.sqrt(6 * q) + math.sqrt(max(0.0, 3 * (1 - q) * d[i] * d[j] * d[k]))) ** 2
        require(f5 <= cap + TOL, 'five-body bound (18) violated')

    total = sum(moment.values())
    require(total <= 16 + 16 * q - total_d / 5 + TOL, 'rigidity bound (9) violated')
    sharp = 0.3 * total_d if total_d <= 2.5 else total_d - 2
    require(total <= 16 + 16 * q - sharp + TOL, 'two-case bound from the proof violated')
    return q, total_d, total


def main():
    rng = random.Random(513)
    zero, one = codewords()
    print('PASS: explicit codewords are stabilized by all four generators.')

    identity = [((1, 0), (0, 1))] * N
    tightest = math.inf
    samples = 40
    for n in range(samples):
        theta, phi = math.acos(rng.uniform(-1, 1)), rng.uniform(0, 2 * math.pi)
        vec = logical_state(zero, one, math.cos(theta / 2), cmath.exp(1j * phi) * math.sin(theta / 2))
        if n % 2:
            frame = [random_unitary(rng) for _ in range(N)]
        else:
            frame = [random_unitary(rng, scale=10 ** rng.uniform(-4, 0)) for _ in range(N)]
        q, total_d, total = check_sample(vec, frame)
        if total_d > 1e-6:
            tightest = min(tightest, (16 + 16 * q - total) / total_d)
    print(f'PASS: {samples} sampled logical states and local frames: flat spectra on all 30 subsystems, '
          'three-body formula, per-support bounds, rigidity bound.')
    print(f'      smallest observed (16 + 16q - F) / D = {tightest:.4f}  (the theorem guarantees >= 0.2).')

    # Corollary 6: |+_L> and |T_L>.
    for name, beta, q_expected, m_expected in (
            ('+_L', 1, 1.0, 0.0),
            ('T_L', cmath.exp(1j * math.pi / 4), 0.5, math.log2(4 / 3))):
        vec = logical_state(zero, one, 1, beta)
        q, _, total = check_sample(vec, identity)
        m2 = -math.log2(total / DIM)
        require(abs(q - q_expected) < TOL and abs(m2 - m_expected) < TOL, f'Corollary 6 value for {name}')
        print(f'PASS: {name}: q = {q:.12f}, M2 in the code frame = {m2:.12f}.')

    # Corollary 8: H = -YIIYZ acts as logical Z, and M2 follows Eq. (23) along the trajectory.
    def h_apply(v):
        return [-a for a in apply_pauli('YIIYZ', v)]

    require(max(abs(a - b) for a, b in zip(h_apply(zero), zero)) < TOL, 'H |0_L> != |0_L>')
    require(max(abs(a + b) for a, b in zip(h_apply(one), one)) < TOL, 'H |1_L> != -|1_L>')
    plus = logical_state(zero, one, 1, 1)
    h_plus = h_apply(plus)
    for step in range(13):
        phi = step * math.pi / 12
        vec = [math.cos(phi / 2) * a - 1j * math.sin(phi / 2) * b for a, b in zip(plus, h_plus)]
        _, _, total = check_sample(vec, identity)
        expected = -math.log2(1 - math.sin(2 * phi) ** 2 / 4)
        require(abs(-math.log2(total / DIM) - expected) < TOL, 'Eq. (23) failed')
    print('PASS: H = -YIIYZ acts as logical Z; Eq. (23) holds at 13 angles with flat spectra throughout.')


if __name__ == '__main__':
    main()
