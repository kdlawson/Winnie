import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from conftest import assert_close
from winnie import distortion
from winnie.distortion import _interp_image, _make_coord_grid, distort_image, get_siaf_aper, undistort_image


def make_image(shape=(30, 34)):
    yy, xx = np.indices(shape)
    return np.exp(-0.5*((xx - 15.3)**2 + (yy - 14.1)**2)/25.) + 0.1 + 0.02*np.sin(xx/4.)*np.cos(yy/5.)


@pytest.mark.parametrize('osamp', [1, 2])
@pytest.mark.parametrize('method', ['linear', 'nearest'])
def test_interpolation_matches_scipy(device, rtol, osamp, method):
    im = make_image((30*osamp, 34*osamp))
    x_grid, y_grid = _make_coord_grid(im.shape, osamp=osamp)
    rng = np.random.default_rng(osamp)
    x_samp = x_grid + rng.uniform(-3, 3, im.shape) # some samples will fall outside of the grid
    y_samp = y_grid + rng.uniform(-3, 3, im.shape)
    interpolator = RegularGridInterpolator((y_grid[:, 0], x_grid[0]), im, method=method, bounds_error=False, fill_value=-1.)
    expected = interpolator(np.array([y_samp.ravel(), x_samp.ravel()]).T).reshape(im.shape)
    out = _interp_image(im, x_grid, y_grid, x_samp, y_samp, method=method, fill_value=-1., prop_nans=False, device=device)
    if method == 'linear':
        assert_close(out, expected, rtol)
    else: # nearest neighbor choices can differ for samples (to within rounding) at the half pixel
        np.testing.assert_array_equal(out == -1., expected == -1.)
        assert np.sum(np.abs(out - expected) > 1e-6) <= 2


def test_cubic_interpolation_propagates_nans(device):
    im = make_image()
    im[10:14, 12:16] = np.nan
    x_grid, y_grid = _make_coord_grid(im.shape)
    rng = np.random.default_rng(3)
    x_samp, y_samp = x_grid + rng.uniform(-1, 1, im.shape), y_grid + rng.uniform(-1, 1, im.shape)
    out = _interp_image(im, x_grid, y_grid, x_samp, y_samp, method='cubic', fill_value=np.nan, prop_nans=True, prop_threshold=0.1, device=device)

    nans = np.isnan(im).astype(float) # NaN wherever the linearly interpolated NaN indicator exceeds the threshold
    indicator = RegularGridInterpolator((y_grid[:, 0], x_grid[0]), nans, method='linear', bounds_error=False, fill_value=0)
    expected_nans = indicator(np.array([y_samp.ravel(), x_samp.ravel()]).T).reshape(im.shape) > 0.1
    expected_nans |= (x_samp < 0) | (x_samp > im.shape[1] - 1) | (y_samp < 0) | (y_samp > im.shape[0] - 1) # fill_value
    assert np.sum(np.isnan(out) != expected_nans) <= 2 # (samples exactly at the threshold can differ in float32)
    assert np.isfinite(out[~expected_nans]).all()


def test_unknown_interpolation_methods_are_rejected():
    im = make_image()
    x_grid, y_grid = _make_coord_grid(im.shape)
    with pytest.raises(ValueError, match='method'):
        _interp_image(im, x_grid, y_grid, x_grid, y_grid, method='quintic')


@pytest.fixture(scope='module')
def siaf_aper():
    return get_siaf_aper('NRCA5_MASK335R', 'NIRCam')


@pytest.fixture
def coordinate_cache():
    """The cache of pySIAF sampling coordinates, emptied for the test and restored afterwards."""
    size = distortion.coordinate_cache_info()['max_bytes']
    distortion.clear_coordinate_cache()
    yield distortion
    distortion.set_coordinate_cache_size(size)
    distortion.clear_coordinate_cache()


def distortion_calls(aper, device='cpu', **changes):
    """
    The results of distort_image and undistort_image for a standard geometry, modified by the keyword arguments given in
    changes (any of: aperture, shape, osamp, c_ref, c_star, pxscale, posang).
    """
    options = dict(shape=(60, 64), osamp=1, c_ref=np.array([30.3, 31.1]), c_star=np.array([29.4, 30.2]), pxscale=0.063, posang=40.)
    options.update(changes)
    aper = options.pop('aperture', aper)
    rng = np.random.default_rng(1)
    image = rng.normal(size=options['shape']).astype(np.float32) + 3.
    image[10:13, 20:23] = np.nan
    common = dict(osamp=options['osamp'], c_star=options['c_star'], method='cubic', fill_value=np.nan, device=device)
    undistorted = undistort_image(image, aper, options['c_ref'], pxscale_out=options['pxscale'], posang_in=options['posang'], **common)
    distorted = distort_image(image, aper, options['c_ref'], pxscale_in=options['pxscale'], posang_out=options['posang'], **common)
    return [*undistorted, *distorted]


def assert_calls_equal(a, b):
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_cached_coordinates_give_the_same_results_as_computing_them(device, siaf_aper, coordinate_cache):
    coordinate_cache.set_coordinate_cache_size(0)
    expected = distortion_calls(siaf_aper, device)
    assert coordinate_cache.coordinate_cache_info()['entries'] == 0 # (nothing is cached when the cache is disabled)

    coordinate_cache.set_coordinate_cache_size(2**27)
    for _ in range(2):
        assert_calls_equal(distortion_calls(siaf_aper, device), expected)
    info = coordinate_cache.coordinate_cache_info()
    assert (info['entries'], info['misses'], info['hits']) == (2, 2, 2) # one entry each for distort_image and undistort_image


@pytest.mark.parametrize('change', ['coefficients', 'reference position', 'shape', 'osamp', 'c_ref', 'c_star', 'no c_star', 'pxscale', 'posang'])
def test_cached_coordinates_are_not_reused_when_the_geometry_changes(siaf_aper, coordinate_cache, change):
    changed_aper = copy.deepcopy(siaf_aper)
    changes = dict(coefficients=dict(aperture=changed_aper), shape=dict(shape=(60, 66)), osamp=dict(osamp=2), c_ref=dict(c_ref=np.array([30.3, 31.4])),
                   c_star=dict(c_star=np.array([29.6, 30.2])), pxscale=dict(pxscale=0.0631), posang=dict(posang=40.1))
    changes['reference position'] = changes['coefficients']
    changes['no c_star'] = dict(c_star=None)
    if change == 'coefficients':
        changed_aper.Idl2SciX10 *= 1.02
        changed_aper.Sci2IdlX10 *= 1.02
    if change == 'reference position':
        changed_aper.XSciRef += 0.3

    coordinate_cache.set_coordinate_cache_size(0)
    original = distortion_calls(siaf_aper)
    expected = distortion_calls(siaf_aper, **changes[change]) # (computed directly, without the cache)
    coordinate_cache.set_coordinate_cache_size(2**27)
    distortion_calls(siaf_aper) # fills the cache for the original geometry
    assert coordinate_cache.coordinate_cache_info()['entries'] == 2
    misses = coordinate_cache.coordinate_cache_info()['misses']
    assert_calls_equal(distortion_calls(siaf_aper, **changes[change]), expected)
    assert coordinate_cache.coordinate_cache_info()['misses'] == misses + 2 # (the entries for the original geometry were not reused)
    assert not all(np.array_equal(x, y) for x, y in zip(original, expected)) # (the change makes a difference, so the test is meaningful)


def test_coordinate_cache_is_bounded_and_discards_the_least_recently_used(siaf_aper, coordinate_cache):
    distortion_calls(siaf_aper)
    entry_bytes = coordinate_cache.coordinate_cache_info()['bytes']//2
    coordinate_cache.clear_coordinate_cache()
    coordinate_cache.set_coordinate_cache_size(5*entry_bytes//2) # room for two entries (of the same size) but not three

    a, b, c = (distortion_calls(siaf_aper, posang=posang) for posang in [10., 20., 30.]) # (each fills one entry per function)
    info = coordinate_cache.coordinate_cache_info()
    assert info['entries'] == 2 and info['bytes'] <= info['max_bytes']

    hits = info['hits']
    assert_calls_equal(distortion_calls(siaf_aper, posang=30.), c) # the most recent are still there
    assert coordinate_cache.coordinate_cache_info()['hits'] == hits + 2
    assert_calls_equal(distortion_calls(siaf_aper, posang=10.), a) # evicted: recomputed, and correctly
    assert coordinate_cache.coordinate_cache_info()['bytes'] <= info['max_bytes']

    coordinate_cache.set_coordinate_cache_size(entry_bytes//2) # smaller than any entry: nothing is kept
    assert coordinate_cache.coordinate_cache_info()['entries'] == 0
    assert_calls_equal(distortion_calls(siaf_aper, posang=20.), b)
    assert coordinate_cache.coordinate_cache_info()['entries'] == 0


def test_cached_coordinates_are_not_shared_with_callers(siaf_aper, coordinate_cache):
    image = np.ones((40, 44), dtype=np.float32)
    c_star = np.array([20.2, 21.1])
    kwargs = dict(pxscale_out=0.063, posang_in=25., c_star=c_star, return_info=True)
    first = undistort_image(image, siaf_aper, [22., 20.], **kwargs)
    expected = [np.array(first[1]), *(np.array(v) for v in first[2].values() if np.ndim(v) > 0)]
    first[1][:] = -1 # callers are free to modify what they were given
    for v in first[2].values():
        if isinstance(v, np.ndarray):
            v[...] = -1
    second = undistort_image(image, siaf_aper, [22., 20.], **kwargs)
    assert coordinate_cache.coordinate_cache_info()['hits'] == 1
    got = [second[1], *(v for v in second[2].values() if np.ndim(v) > 0)]
    for x, y in zip(expected, got):
        np.testing.assert_array_equal(x, y)
    assert c_star.flags.writeable and np.array_equal(c_star, [20.2, 21.1]) # (arguments are not modified or made read-only)


def test_cached_coordinates_can_be_used_from_several_threads(siaf_aper, coordinate_cache):
    posangs = [5., 15., 25., 35.]
    coordinate_cache.set_coordinate_cache_size(0)
    expected = {posang: distortion_calls(siaf_aper, posang=posang) for posang in posangs}
    coordinate_cache.set_coordinate_cache_size(2**27)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda posang: (posang, distortion_calls(siaf_aper, posang=posang)), posangs*6))
    for posang, result in results:
        assert_calls_equal(result, expected[posang])
