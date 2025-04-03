import argparse
import logging
import os
import sys
import traceback
import warnings
from datetime import datetime, timedelta, timezone
from queue import Queue
from sys import platform
from time import sleep
from typing import TYPE_CHECKING, List

import numpy as np  # pylint: disable=import-error  # type: ignore[reportMissingImports]
import speech_recognition as sr  # type: ignore[import-untyped]
import torch  # pylint: disable=import-error  # type: ignore[reportMissingImports]
from rich.logging import RichHandler

from .tokenizer import LANGUAGES, TO_LANGUAGE_CODE
from .transcribe import transcribe
from .utils import get_writer, optional_float, optional_int, str2bool

if TYPE_CHECKING:
    pass


LOGGER = logging.getLogger(__name__)


def _cli() -> int:
    """Command-line interface for Whisper."""

    LOGGER.info("Whisper: Speech-to-Text Transcription and Translation")
    LOGGER.info("Parsing arguments and checking for available models.")

    # fmt: off
    # pylint: disable=line-too-long
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("audio", nargs="*", type=str, help="audio file(s) to transcribe")

    from . import available_models
    def valid_model_name(name: str) -> str:
        if name in available_models() or os.path.exists(name):
            return name
        raise ValueError(
            f"model should be one of {available_models()} or path to a model checkpoint"
        )
    parser.add_argument("--model", default="turbo", type=valid_model_name, help="name of the Whisper model to use")

    parser.add_argument("--model_dir", type=str, default=None, help="the path to save model files; uses ~/.cache/whisper by default")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="device to use for PyTorch inference")
    parser.add_argument("--output_dir", "-o", type=str, default=".", help="directory to save the outputs")
    parser.add_argument("--output_format", "-f", type=str, default="all", choices=["txt", "vtt", "srt", "tsv", "json", "all"], help="format of the output file; if not specified, all available formats will be produced")
    parser.add_argument("--verbose", type=str2bool, default=True, help="whether to print out the progress and debug messages")

    parser.add_argument("--task", type=str, default="transcribe", choices=["transcribe", "translate"], help="whether to perform X->X speech recognition ('transcribe') or X->English translation ('translate')")
    parser.add_argument("--language", type=str, default=None, choices=sorted(LANGUAGES.keys()) + sorted([k.title() for k in TO_LANGUAGE_CODE.keys()]), help="language spoken in the audio, specify None to perform language detection")

    parser.add_argument("--temperature", type=float, default=0, help="temperature to use for sampling")
    parser.add_argument("--best_of", type=optional_int, default=5, help="number of candidates when sampling with non-zero temperature")
    parser.add_argument("--beam_size", type=optional_int, default=5, help="number of beams in beam search, only applicable when temperature is zero")
    parser.add_argument("--patience", type=float, default=None, help="optional patience value to use in beam decoding, as in https://arxiv.org/abs/2204.05424, the default (1.0) is equivalent to conventional beam search")
    parser.add_argument("--length_penalty", type=float, default=None, help="optional token length penalty coefficient (alpha) as in https://arxiv.org/abs/1609.08144, uses simple length normalization by default")

    parser.add_argument("--suppress_tokens", type=str, default="-1", help="comma-separated list of token ids to suppress during sampling; '-1' will suppress most special characters except common punctuations")
    parser.add_argument("--initial_prompt", type=str, default=None, help="optional text to provide as a prompt for the first window.")
    parser.add_argument("--carry_initial_prompt", type=str2bool, default=False, help="if True, prepend initial_prompt to every internal decode() call. May reduce the effectiveness of condition_on_previous_text")

    parser.add_argument("--condition_on_previous_text", type=str2bool, default=True, help="if True, provide the previous output of the model as a prompt for the next window; disabling may make the text inconsistent across windows, but the model becomes less prone to getting stuck in a failure loop")
    parser.add_argument("--fp16", type=str2bool, default=True, help="whether to perform inference in fp16; True by default")

    parser.add_argument("--temperature_increment_on_fallback", type=optional_float, default=0.2, help="temperature to increase when falling back when the decoding fails to meet either of the thresholds below")
    parser.add_argument("--compression_ratio_threshold", type=optional_float, default=2.4, help="if the gzip compression ratio is higher than this value, treat the decoding as failed")
    parser.add_argument("--logprob_threshold", type=optional_float, default=-1.0, help="if the average log probability is lower than this value, treat the decoding as failed")
    parser.add_argument("--no_speech_threshold", type=optional_float, default=0.6, help="if the probability of the <|nospeech|> token is higher than this value AND the decoding has failed due to `logprob_threshold`, consider the segment as silence")
    parser.add_argument("--word_timestamps", type=str2bool, default=False, help="(experimental) extract word-level timestamps and refine the results based on them")
    parser.add_argument("--prepend_punctuations", type=str, default="\"\'“¿([{-", help="if word_timestamps is True, merge these punctuation symbols with the next word")
    parser.add_argument("--append_punctuations", type=str, default="\"\'.。,，!！?？:：”)]}、", help="if word_timestamps is True, merge these punctuation symbols with the previous word")
    parser.add_argument("--highlight_words", type=str2bool, default=False, help="(requires --word_timestamps True) underline each word as it is spoken in srt and vtt")
    parser.add_argument("--max_line_width", type=optional_int, default=None, help="(requires --word_timestamps True) the maximum number of characters in a line before breaking the line")
    parser.add_argument("--max_line_count", type=optional_int, default=None, help="(requires --word_timestamps True) the maximum number of lines in a segment")
    parser.add_argument("--max_words_per_line", type=optional_int, default=None, help="(requires --word_timestamps True, no effect with --max_line_width) the maximum number of words in a segment")
    parser.add_argument("--threads", type=optional_int, default=0, help="number of threads used by torch for CPU inference; supercedes MKL_NUM_THREADS/OMP_NUM_THREADS")
    parser.add_argument("--clip_timestamps", type=str, default="0", help="comma-separated list start,end,start,end,... timestamps (in seconds) of clips to process, where the last end timestamp defaults to the end of the file")
    parser.add_argument("--hallucination_silence_threshold", type=optional_float, help="(requires --word_timestamps True) skip silent periods longer than this threshold (in seconds) when a possible hallucination is detected")

    parser.add_argument("--non_english", action='store_true',
                        help="Don't use the english model.")
    parser.add_argument("--energy_threshold", default=1000,
                        help="Energy level for mic to detect.", type=int)
    parser.add_argument("--record_timeout", default=2,
                        help="How real time the recording is in seconds.", type=float)
    parser.add_argument("--phrase_timeout", default=3,
                        help="How much empty space between recordings before we "
                             "consider it a new line in the transcription.", type=float)

    if 'linux' in sys.platform:
        parser.add_argument("--default_microphone", default='pulse',
                            help="Default microphone name for SpeechRecognition. "
                                 "Run this with 'list' to view available Microphones.", type=str)
    # fmt: on

    args = parser.parse_args().__dict__
    model_name: str = args.pop("model")
    model_dir: str = args.pop("model_dir")
    output_dir: str = args.pop("output_dir")
    output_format: str = args.pop("output_format")
    device: str = args.pop("device")
    os.makedirs(output_dir, exist_ok=True)

    if model_name.endswith(".en") and args["language"] not in {"en", "English"}:
        if args["language"] is not None:
            warnings.warn(
                f"{model_name} is an English-only model but receipted '{args['language']}'; using English instead."
            )
        args["language"] = "en"

    temperature = args.pop("temperature")
    if (increment := args.pop("temperature_increment_on_fallback")) is not None:
        temperature = tuple(np.arange(temperature, 1.0 + 1e-6, increment))
    else:
        temperature = [temperature]

    if (threads := args.pop("threads")) > 0:
        torch.set_num_threads(threads)

    from . import load_model

    model = load_model(model_name, device=device, download_root=model_dir)

    def transcribe_microphone() -> None:
        """Modified version from 'davabase' on GitHub.

        Source: https://github.com/davabase/whisper_real_time/blob/master/transcribe_demo.py
        """

        # The last time a recording was retrieved from the queue.
        phrase_time = None
        # Thread safe Queue for passing data from the threaded recording callback.
        data_queue = Queue()

        def record_callback(_, audio: sr.AudioData) -> None:
            """
            Threaded callback function to receive audio data when recordings finish.
            audio: An AudioData containing the recorded bytes.
            """
            # Grab the raw bytes and push it into the thread safe queue.
            data = audio.get_raw_data()
            data_queue.put(data)

        # We use SpeechRecognizer to record our audio because it has a nice feature where it can detect when speech ends.
        recorder = sr.Recognizer()
        recorder.energy_threshold = args["energy_threshold"]
        # Definitely do this, dynamic energy compensation lowers the energy threshold dramatically to a point where the SpeechRecognizer never stops recording.
        recorder.dynamic_energy_threshold = False

        # Important for linux users.
        # Prevents permanent application hang and crash by using the wrong Microphone
        if "linux" in platform:
            mic_name = args["default_microphone"]
            if not mic_name or mic_name == "list":
                LOGGER.info("Available microphone devices are: ")
                for _, name in enumerate(sr.Microphone.list_microphone_names()):
                    LOGGER.info('Microphone with name "%s" found', name)
                return
            else:
                for index, name in enumerate(sr.Microphone.list_microphone_names()):
                    if mic_name in name:
                        source = sr.Microphone(sample_rate=16000, device_index=index)
                        break
        else:
            source = sr.Microphone(sample_rate=16000)
            LOGGER.info("Microphone: %s", source)

        audio_model = model

        record_timeout = args["record_timeout"]
        phrase_timeout = args["phrase_timeout"]

        transcription = [""]

        recorder.adjust_for_ambient_noise(source)

        # Create a background thread that will pass us raw audio bytes.
        # We could do this manually but SpeechRecognizer provides a nice helper.
        recorder.listen_in_background(
            source, record_callback, phrase_time_limit=record_timeout
        )

        # Cue the user that we're ready to go.
        LOGGER.info("Model loaded.\n")

        while True:
            try:
                now = datetime.now(timezone.utc)
                # Pull raw recorded audio from the queue.
                if not data_queue.empty():
                    phrase_complete = False
                    # If enough time has passed between recordings, consider the phrase complete.
                    # Clear the current working audio buffer to start over with the new data.
                    if phrase_time and now - phrase_time > timedelta(
                        seconds=phrase_timeout
                    ):
                        phrase_complete = True
                    # This is the last time we received new audio data from the queue.
                    phrase_time = now

                    # Combine audio data from queue
                    audio_data = b"".join(data_queue.queue)
                    data_queue.queue.clear()

                    # Convert in-ram buffer to something the model can use directly without needing a temp file.
                    # Convert data from 16 bit wide integers to floating point with a width of 32 bits.
                    # Clamp the audio stream frequency to a PCM wavelength compatible default of 32768hz max.
                    audio_np = (
                        np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
                        / 32768.0
                    )

                    # Read the transcription.
                    result = audio_model.transcribe(
                        audio_np, fp16=torch.cuda.is_available()
                    )
                    text = result["text"].strip()

                    # If we detected a pause between recordings, add a new item to our transcription.
                    # Otherwise edit the existing one.
                    if phrase_complete:
                        transcription.append(text)
                    else:
                        transcription[-1] = text

                    # Clear the console to reprint the updated transcription.
                    os.system("cls" if os.name == "nt" else "clear")
                    for line in transcription:
                        LOGGER.info(line)
                    # Flush stdout.
                    sys.stdout.flush()
                else:
                    # Infinite loops are bad for processors, must sleep.
                    sleep(0.25)
            except KeyboardInterrupt:
                break

        os.system("cls" if os.name == "nt" else "clear")
        LOGGER.info("\n\nTranscription:")
        for line in transcription:
            LOGGER.info(line)

    def transcribe_audio(audio_file_paths: List[str], settings: dict) -> None:
        writer = get_writer(output_format, output_dir)
        word_options = [
            "highlight_words",
            "max_line_count",
            "max_line_width",
            "max_words_per_line",
        ]
        if not settings["word_timestamps"]:
            for option in word_options:
                if settings[option]:
                    parser.error(f"--{option} requires --word_timestamps True")
        if settings["max_line_count"] and not settings["max_line_width"]:
            warnings.warn("--max_line_count has no effect without --max_line_width")
        if settings["max_words_per_line"] and settings["max_line_width"]:
            warnings.warn("--max_words_per_line has no effect with --max_line_width")

        def _get_audio_processor(audio_writer_args):
            def _process_audio_file(audio_file_path) -> None | dict[str, str]:
                if isinstance(audio_file_path, str):
                    output_file = audio_file_path.replace(
                        os.path.splitext(audio_file_path)[1], ".out"
                    )

                    if os.path.exists(output_file):
                        LOGGER.debug(
                            "Skipped '%s' as transcript already exists", audio_file_path
                        )
                        return None

                try:
                    LOGGER.info('Transcribing file: "%s"', audio_file_path)
                    result = transcribe(
                        model,
                        audio_file_path,
                        temperature=temperature,  # type: ignore[arg-type]
                        **audio_writer_args,
                    )
                    writer_args = {}
                    for key, value in settings.items():
                        if key in word_options:
                            writer_args[key] = value
                    writer(result, audio_file_path, **writer_args)
                    result["audio_file_path"] = audio_file_path
                    result["transcription_file_path"] = output_file
                    return result
                except Exception:  # pylint: disable=broad-except
                    LOGGER.warning('Failed to transcribe file: "%s"', audio_file_path)
                    return None

            return _process_audio_file

        _audio_processor_settings = {}
        for key, value in settings.items():
            if key not in word_options + [
                "non_english",
                "energy_threshold",
                "record_timeout",
                "phrase_timeout",
                "default_microphone",
            ]:
                _audio_processor_settings[key] = value
        _process_audio = _get_audio_processor(_audio_processor_settings)

        audio_files: List[str] = []
        for audio_path in audio_file_paths:
            if isinstance(audio_path, str) and os.path.isdir(audio_path):
                for root, _, files in os.walk(audio_path):
                    audio_files.extend(
                        [
                            os.path.join(root, file)
                            for file in reversed(files)
                            if file.endswith((".wav", ".mp3", ".flac", ".m4a"))
                        ]
                    )
            elif os.path.exists(audio_path):
                audio_files.append(os.path.abspath(audio_path))

        for audio_file in audio_files:
            try:
                result = _process_audio(audio_file)
                if result is not None:
                    LOGGER.info(
                        'Transcription complete: "%s"',
                        result["transcription_file_path"],
                    )
                    break
            except Exception as e:  # pylint: disable=broad-except
                traceback.print_exc()
                LOGGER.warning(
                    "Skipping %s due to %s: %s", audio_file, type(e).__name__, str(e)
                )

    audio_files = []
    while "audio" in args and args["audio"]:
        audio_files += args.pop("audio")

    if audio_files:
        transcribe_audio(audio_files, args)
    else:
        transcribe_microphone()

    return 0


def cli() -> int:
    """Command-line interface for Whisper."""
    try:
        logging.basicConfig(
            level=logging.INFO,
            format="%(message)s",
            handlers=[RichHandler(rich_tracebacks=True)],
        )
        return _cli()
    except KeyboardInterrupt:
        LOGGER.warning("Interrupted by user. Exiting gracefully.")
        return 1
    except Exception:  # pylint: disable=broad-except
        traceback.print_exc()
        LOGGER.exception("Whisper runtime error.")
        return 2


if __name__ == "__main__":
    sys.exit(cli())
