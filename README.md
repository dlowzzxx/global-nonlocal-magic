# Exact global non-local magic of five-qubit absolutely maximally entangled states

Manuscript and verification code.

**Author:** Erin Krasniqi

## Result in one paragraph

For every pure state of the five-qubit perfect code with logical Bloch coordinates
(x, y, z), the order-two stabilizer Rényi entropy minimized over products of
single-qubit unitaries is

    M_NL = -log2[(1 + x^4 + y^4 + z^4) / 2],

and the minimizing frames are exactly the local Clifford images of the code's own
Pauli frame. Every bipartition of these states has zero bipartite non-local magic,
so the global quantity is not determined by the bipartite ones; five qubits is the
smallest system where that can happen.

## Contents

| File | What it is |
| --- | --- |
| `paper/global_nonlocal_magic.tex` | Manuscript source (REVTeX 4.2). Build with `tectonic paper/global_nonlocal_magic.tex`, or `pdflatex` twice. |
| `paper/global_nonlocal_magic.pdf` | Current manuscript, built from the source above. |
| `global_nonlocal_magic_revised.pdf` | Earlier draft, kept for reference. It predates the source, which updates two references and the code and AI-use statements. |
| `verify.py` | Exact certificate of the Pauli support structure (Lemma 3, Appendix A), standard library only. `--numeric` adds a floating-point stress test of the bounds (needs NumPy and SciPy). |
| `verification.txt` | Recorded output of `python verify.py --numeric`. |
| `statevector_check.py` | Independent check with explicit 32-component codeword vectors, 2x2 unitaries and all 1024 Pauli expectation values. Standard library only. |
| `statevector_check.txt` | Recorded output of `python statevector_check.py`. |

## Reproducing the checks

Python 3.9 or newer.

```
python verify.py                 # exact certificate, no dependencies
python statevector_check.py      # state-vector check, no dependencies
pip install numpy scipy
python verify.py --numeric       # adds random-rotation and optimization tests
```

Each script prints `PASS` lines and raises `AssertionError` on any failure.

The numerical checks are supplementary. The proofs in the manuscript do not
depend on them.

## What the scripts check

`verify.py` enumerates all 4^5 phase-free Pauli strings, builds the 64-element
normalizer of the code, and asserts the weight distribution, the three strings on
each weight-three and weight-four support, and the pairing structure of all ten
three-versus-two flattenings of the weight-five tensor.

`statevector_check.py` works from the other direction. On 40 sampled logical
states and local frames it asserts that all 30 reduced states have flat spectra,
that the unrotated fourth Pauli moment equals 16 + 16q, that the three-body
invariant equals q for every triple and row site in every frame, and that the
per-support bounds and the rigidity bound F <= 16 + 16q - D/5 hold. It also
checks the two named states of Corollary 6 and the Hamiltonian trajectory of
Corollary 8.
