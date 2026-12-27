import warnings

import numpy as np
import pytest

from powerfit_em.correlators.cpu import CPUCorrelator, build_ffts
from powerfit_em.correlators.shared import get_ft_shape
from powerfit_em.helpers import pyfftw_available

powerfit_rs = pytest.importorskip("powerfit_em.powerfit_rs", reason="Rust extension is not available")
CpuRustCorrelator = powerfit_rs.CpuRustCorrelator


def _make_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    target = np.zeros((8, 8, 8), dtype=np.float32)
    target[2:6, 2:6, 2:6] = 1.0
    template = target.copy()
    mask = np.ones_like(target)
    rotations = np.asarray(
        [
            np.eye(3, dtype=np.float32),
            np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32),
        ]
    )
    return target, template, mask, rotations


def _make_odd_inputs(shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create asymmetric float32 inputs that produce non-trivial LCC scores for odd shapes."""
    rng = np.random.default_rng(160)
    target = np.zeros(shape, dtype=np.float32)
    target[: min(5, shape[0]), : min(5, shape[1]), : min(6, shape[2])] = rng.uniform(
        0.2, 1.0, size=(min(5, shape[0]), min(5, shape[1]), min(6, shape[2]))
    ).astype(np.float32)
    template = target.copy()
    mask = np.ones(shape, dtype=np.float32)
    rotations = np.asarray(
        [
            np.eye(3, dtype=np.float32),
            np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32),
        ],
        dtype=np.float32,
    )
    return target, template, mask, rotations


def test_scan_matches_cpu_correlator_no_laplace():
    target, template, mask, rotations = _make_inputs()

    cpu_corr = CPUCorrelator(target, template, rotations, mask, laplace=False)
    rust_corr = CpuRustCorrelator(target, template, rotations, mask, False, 1)

    cpu_corr.scan()
    rust_corr.scan()

    assert np.allclose(cpu_corr.lcc, rust_corr.lcc, atol=1e-4, rtol=1e-4)
    assert np.array_equal(cpu_corr.rot, rust_corr.rot)


def test_scan_matches_cpu_correlator_with_laplace():
    target, template, mask, rotations = _make_inputs()

    cpu_corr = CPUCorrelator(target, template, rotations, mask, laplace=True)
    rust_corr = CpuRustCorrelator(target, template, rotations, mask, True, 1)

    cpu_corr.scan()
    rust_corr.scan()

    assert np.allclose(cpu_corr.lcc, rust_corr.lcc, atol=1e-4, rtol=1e-4)
    # Tie-breaking can differ at near-zero LCC values; compare rotation ids where
    # either backend has a meaningful score.
    meaningful = (np.abs(cpu_corr.lcc) > 1e-5) | (np.abs(rust_corr.lcc) > 1e-5)
    assert np.array_equal(cpu_corr.rot[meaningful], rust_corr.rot[meaningful])


def test_scan_nproc2_matches_nproc1():
    target, template, mask, rotations = _make_inputs()

    rust_nproc1 = CpuRustCorrelator(target, template, rotations, mask, False, 1)
    rust_nproc2 = CpuRustCorrelator(target, template, rotations, mask, False, 2)

    rust_nproc1.scan()
    rust_nproc2.scan()

    assert np.allclose(rust_nproc1.lcc, rust_nproc2.lcc, atol=1e-4, rtol=1e-4)
    assert np.array_equal(rust_nproc1.rot, rust_nproc2.rot)


@pytest.mark.parametrize("shape", [(8, 8, 9), (9, 7, 11)])
def test_build_ffts_numpy_fallback_odd_last_dimension(shape: tuple[int, int, int]) -> None:
    """NumPy FFT fallback must round-trip odd last dimensions without deprecation warnings."""
    rng = np.random.default_rng(160)
    target = rng.random(shape, dtype=np.float32)
    gcc = np.zeros(shape, dtype=np.float32)
    ft_gcc = np.zeros(get_ft_shape(target), dtype=np.complex64)
    recovered = np.zeros(shape, dtype=np.float32)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rfftn, irfftn = build_ffts(target, gcc, ft_gcc, fftw=False)
        rfftn(target, ft_gcc)
        irfftn(ft_gcc, recovered)

    deprecation_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not deprecation_warnings
    assert np.allclose(recovered, target, atol=1e-5)

    wrong_dst = np.zeros((shape[0], shape[1], shape[2] - 1), dtype=np.float32)
    with pytest.raises(ValueError, match="shape"):
        irfftn(ft_gcc, wrong_dst)


@pytest.mark.parametrize("shape", [(8, 8, 9), (9, 7, 11)])
@pytest.mark.parametrize("laplace", [False, True])
def test_scan_numpy_fallback_odd_last_dimension_matches_rust(shape: tuple[int, int, int], laplace: bool) -> None:
    """CPUCorrelator with NumPy fallback must match Rust (and pyFFTW if available) on odd last dimensions."""
    target, template, mask, rotations = _make_odd_inputs(shape)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cpu_corr = CPUCorrelator(target, template, rotations, mask, laplace=laplace, fftw=False)
        cpu_corr.scan()

    deprecation_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert not deprecation_warnings

    rust_corr = CpuRustCorrelator(target, template, rotations, mask, laplace, 1)
    rust_corr.scan()

    assert np.any(cpu_corr.lcc > 0)
    assert np.allclose(cpu_corr.lcc, rust_corr.lcc, atol=1e-4, rtol=1e-4)
    meaningful = (np.abs(cpu_corr.lcc) > 1e-5) | (np.abs(rust_corr.lcc) > 1e-5)
    assert np.array_equal(cpu_corr.rot[meaningful], rust_corr.rot[meaningful])

    if pyfftw_available():
        fftw_corr = CPUCorrelator(target, template, rotations, mask, laplace=laplace, fftw=True)
        fftw_corr.scan()
        assert np.allclose(cpu_corr.lcc, fftw_corr.lcc, atol=1e-4, rtol=1e-4)
        meaningful_fftw = (np.abs(cpu_corr.lcc) > 1e-5) | (np.abs(fftw_corr.lcc) > 1e-5)
        assert np.array_equal(cpu_corr.rot[meaningful_fftw], fftw_corr.rot[meaningful_fftw])
