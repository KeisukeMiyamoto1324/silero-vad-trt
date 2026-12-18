from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray

from silero_vad_trt import SileroVADClient, SpeechOptions, SpeechSegment
from silero_vad_trt.audio.vad.segments import speech_segments


@pytest.fixture
def audio() -> NDArray[np.float32]:
    time = np.arange(6521) / 16000
    signal = 0.22 * (np.sin(2 * np.pi * 167 * time) + 0.5 * np.sin(2 * np.pi * 334 * time)) * np.sin(2 * np.pi * 3 * time) ** 2
    signal[512:1536] = 0
    return signal.astype(np.float32)


@pytest.mark.parametrize("block_frames", [1, 3, 256])
def test_probabilities_match_official_frame_model(audio: NDArray[np.float32], block_frames: int) -> None:
    client = SileroVADClient(block_frames=block_frames)
    with patch.object(sf, "read", side_effect=AssertionError("Array inference attempted to read a file")):
        result = client.audio.vad.create(audio=audio, sample_rate=16000)
    # ---------------------------------------------------------
    # Reference probabilities from Silero v6.3 frame ONNX.
    # ---------------------------------------------------------
    reference = np.array(
        [
            0.66670394,
            0.37584221,
            0.08970755,
            0.87603605,
            0.93525863,
            0.88077593,
            0.90595007,
            0.95052266,
            0.95277083,
            0.97180837,
            0.97530687,
            0.95720756,
            0.80803728,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(result.probabilities, reference, rtol=0, atol=1e-5)
    assert result.segments == (SpeechSegment(0, audio.size / 16000),)


def test_batch_order_and_independent_state(audio: NDArray[np.float32]) -> None:
    client = SileroVADClient(batch_size=2, block_frames=3).audio.vad
    files = [audio, np.zeros_like(audio), audio[:1000], np.empty(0, dtype=np.float32)]
    sequential = [client.create(audio=samples, sample_rate=16000) for samples in files]
    for _ in range(2):
        parallel = client.create_batch(files=files, sample_rate=16000, workers=3)
        for expected, actual in zip(sequential, parallel, strict=True):
            np.testing.assert_allclose(actual.probabilities, expected.probabilities, rtol=0, atol=1e-5)
            assert actual.segments == expected.segments
        assert not parallel[-1].probabilities.size
        assert not parallel[-1].segments


def test_stereo_pcm_and_file_resampling(audio: NDArray[np.float32], tmp_path: Path) -> None:
    pcm = (audio * 32768).astype(np.int16)
    stereo = np.repeat(pcm[:, None], 2, axis=1)
    path = tmp_path / "speech.wav"
    sf.write(path, stereo, 22050, subtype="PCM_16")
    vad = SileroVADClient().audio.vad
    file_result = vad.create(file=path)
    array_result = vad.create(audio=stereo, sample_rate=22050)
    np.testing.assert_array_equal(file_result.probabilities, array_result.probabilities)
    assert file_result.probabilities.size == 10
    mixed_results = vad.create_batch(files=[path, stereo], sample_rate=22050, workers=2)
    for result in mixed_results:
        np.testing.assert_allclose(result.probabilities, file_result.probabilities, rtol=0, atol=1e-5)


def test_short_silence_limits_padding_and_last_segment_is_clipped() -> None:
    probabilities = np.array([0.01, 0.9, 0.6, 0.25, 0.9, 0.8], dtype=np.float32)
    result = speech_segments(
        probabilities,
        5 * 512 + 416,
        SpeechOptions(min_speech_duration_ms=20, min_silence_duration_ms=0, speech_pad_ms=25),
    )
    assert result == (SpeechSegment(0.007, 0.112), SpeechSegment(0.112, 0.186))


def test_invalid_array_rejected() -> None:
    vad = SileroVADClient().audio.vad
    with pytest.raises(ValueError, match="sample_rate"):
        vad.create(audio=np.zeros(512, dtype=np.float32))


def test_create_requires_one_input(audio: NDArray[np.float32]) -> None:
    vad = SileroVADClient().audio.vad
    with pytest.raises(ValueError, match="exactly one"):
        vad.create()
    with pytest.raises(ValueError, match="exactly one"):
        vad.create(file="speech.wav", audio=audio, sample_rate=16000)


def test_context_manager_closes_gpu_runtime(audio: NDArray[np.float32]) -> None:
    with SileroVADClient() as client:
        client.audio.vad.create(audio=audio, sample_rate=16000)
    with pytest.raises(RuntimeError, match="closed"):
        client.audio.vad.create(audio=audio, sample_rate=16000)
