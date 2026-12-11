from deepfake_detector.baseline import SPECTRUM_SIZE, radial_spectrum, run_baseline


def test_radial_spectrum_has_one_value_per_frequency_ring(noise_data):
    spectrum = radial_spectrum(noise_data / "train" / "real" / "0.jpg")
    assert spectrum.shape == (SPECTRUM_SIZE // 2,)


def test_baseline_writes_metrics_and_spectrum_plot(noise_data, tmp_path):
    metrics = run_baseline(noise_data, tmp_path / "baseline", workers=1)
    assert metrics["num_images"] == 17
    assert (tmp_path / "baseline" / "spectrum.png").exists()
