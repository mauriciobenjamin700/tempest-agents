"""Speech synthesis and transcription through an Ollama daemon.

Since v0.40.11 Ollama serves text-to-speech on the OpenAI-compatible
``POST /v1/audio/speech`` endpoint (``phonon``; ``lfm3-audio`` arrived in
v0.40.12), and models with the ``audio`` capability (``lfm3-audio``)
transcribe on
``POST /v1/audio/transcriptions``. :class:`OllamaSpeech` wraps both, plus the
voice list that ``/api/show`` exposes, with the same HTTP client, retry and
error handling as :class:`~tempest_agents.genai.OllamaGenerator`. The
only dependency is ``httpx`` (the ``[ollama]`` extra); no ``torch``, no
weights in this process.

Behaviour measured against Ollama 0.40.13 (2026-10-31) that shapes this
module:

* ``/v1/audio/speech`` streams a WAV whose RIFF and ``data`` sizes are
  ``0xFFFFFFFF``, because the length is unknown when the header is written.
  Python's :mod:`wave` then reports ``2147483647`` frames. Since
  :meth:`OllamaSpeech.synthesize` buffers the whole body, it rewrites both
  sizes to the real ones.
* The transcription endpoint accepts ``language`` but only echoes it back as
  a label: English audio sent with ``language=pt`` came back as English
  text tagged ``"portuguese"``. ``prompt`` had no visible effect. Neither is
  exposed here, so the returned ``language`` is always empty rather than a
  label the daemon did not derive from the audio.
* The OpenAI-compatible endpoints ignore ``keep_alive``: the model stayed
  resident after a request that sent ``keep_alive: 0``. The constructor
  therefore does not take it.

Example:

    >>> speech = OllamaSpeech("lfm3-audio")
    >>> wav = await speech.synthesize("Olá!", voice="female-portuguese")
    >>> result = await speech.transcribe(wav)
    >>> result.text

Refusals are built by :func:`~tempest_agents.errors.make_error`: the
package's own :class:`~tempest_agents.errors.InvalidInputError` unless a web
layer registered a factory (``tempest-fastapi-sdk`` registers its
``ValidationException``, which answers ``422``).
"""

from __future__ import annotations

import asyncio
import struct
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from tempest_agents.errors import ErrorKindEnum, make_error
from tempest_agents.genai.audio.schemas import (
    Transcription,
    TranscriptionSegment,
)
from tempest_agents.genai.ollama import (
    DEFAULT_OLLAMA_URL,
    OllamaError,
    _OllamaClientMixin,
    _require_httpx,
)
from tempest_agents.genai.tracing import genai_span

if TYPE_CHECKING:
    import httpx
    from starlette.responses import StreamingResponse
    from tempest_common.http import HTTPClient, RetryPolicy

SpeechFormat = Literal["wav", "pcm"]

PCM_MEDIA_TYPE: str = "audio/L16; rate=24000; channels=1"
"""Media type of the raw PCM Ollama streams (16-bit mono 24 kHz, RFC 2586)."""


class PrimedSpeechStream(NamedTuple):
    """Audio chunks whose first chunk was already pulled, with their type.

    Attributes:
        chunks (AsyncIterator[bytes]): The audio, first chunk included.
        media_type (str): The ``Content-Type`` to serve it with.
    """

    chunks: AsyncIterator[bytes]
    media_type: str


STREAMED_WAV_SIZE: int = 0xFFFFFFFF
"""The placeholder Ollama writes in the RIFF and ``data`` size fields.

Measured on Ollama 0.40.13: the header is written before synthesis ends, so
both 32-bit sizes carry the maximum value.
"""


def _json_body(model: str, response: httpx.Response) -> dict[str, Any]:
    """Decode a success body, or raise when it is not a JSON object.

    Args:
        model (str): The model tag, used in the error.
        response (httpx.Response): The success response.

    Returns:
        dict[str, Any]: The decoded object.

    Raises:
        OllamaError: When the body is not JSON, or is JSON but not an object.
    """
    try:
        body: Any = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise OllamaError(
            model,
            f"expected a JSON object, got: {response.text[:200]!r}",
        )
    return body


def _refuse_language(language: str | None) -> None:
    """Refuse a language Ollama would silently drop.

    The speech endpoints take the language from the voice
    (``female-portuguese``), and the transcription endpoint only echoes a
    ``language`` back as a label. Accepting the keyword and ignoring it
    would answer a request that asked for something it did not get.

    Args:
        language (str | None): The requested language.

    Raises:
        InvalidInputError: When ``language`` is not ``None`` (``422``,
            ``details={"field": "language"}``).
    """
    if language is not None:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            message=(
                "This Ollama speech backend does not take a language: pick a "
                "voice for synthesis, and transcription detects it from the audio"
            ),
            details={"field": "language"},
        )


def _refuse_transcription_hints(
    prompt: str | None,
    temperature: float | None,
) -> None:
    """Refuse a transcription hint this backend does not forward.

    Whether the daemon honours ``prompt`` or ``temperature`` on
    ``/v1/audio/transcriptions`` has not been measured, so they are not
    sent. Accepting them and dropping them would hand back a transcript
    that looks conditioned on a vocabulary it never saw.

    Args:
        prompt (str | None): The requested prompt.
        temperature (float | None): The requested temperature.

    Raises:
        InvalidInputError: When either is not ``None`` (``422``,
            ``details={"field": "prompt"}`` or ``{"field": "temperature"}``).
    """
    for field, value in (("prompt", prompt), ("temperature", temperature)):
        if value is not None:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                message=(
                    f"This Ollama speech backend does not forward {field} to "
                    "the transcription endpoint"
                ),
                details={"field": field},
            )


def _raise_for_response(model: str, response: httpx.Response) -> None:
    """Raise the right error for a non-success daemon response.

    A ``400`` is the daemon refusing the request itself (unknown voice, empty or
    over-long input, an unsupported format, audio that does not decode, a model without
    the capability), so it becomes an :class:`~tempest_agents.errors.InvalidInputError`
    (or the registered factory's error) -- ``422`` behind ``make_genai_router`` instead
    of a ``500``. Anything else (model not pulled, daemon failure) is the deployment's
    problem and stays an :class:`~tempest_agents.genai.OllamaError`.

    Args:
        model (str): The model tag, used in the error.
        response (httpx.Response): The response to check.

    Raises:
        InvalidInputError: On a ``400``, with the daemon's message and
            ``details={"backend": "ollama", "model": model}``.
        OllamaError: On any other non-success status.
    """
    if not response.is_error:
        return
    detail = _error_detail(response)
    if response.status_code == 400:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            message=detail,
            details={"backend": "ollama", "model": model},
        )
    raise OllamaError(model, detail)


def _error_detail(response: httpx.Response) -> str:
    """Extract the daemon's error message from a non-success response.

    Ollama answers in two shapes: the native API uses
    ``{"error": "<message>"}`` and the OpenAI-compatible endpoints use
    ``{"error": {"message": "<message>", ...}}``. Anything else falls back to
    the status line and the raw body.

    Args:
        response (httpx.Response): The non-success response.

    Returns:
        str: The most specific message available.
    """
    try:
        body: Any = response.json()
    except ValueError:
        return f"HTTP {response.status_code}: {response.text}".strip()
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    if isinstance(error, str) and error:
        return error
    return f"HTTP {response.status_code}: {response.text}".strip()


def fix_streamed_wav_sizes(audio: bytes) -> bytes:
    """Rewrite the RIFF and ``data`` sizes of a fully-buffered streamed WAV.

    Only sizes equal to :data:`STREAMED_WAV_SIZE` are replaced, so a WAV that
    already carries real sizes, PCM, or any non-WAV payload comes back
    unchanged. A placeholder ``data`` size becomes everything after the chunk
    header, which assumes ``data`` is the last chunk -- the layout Ollama
    writes, since the samples are what streams.

    Args:
        audio (bytes): The complete response body.

    Returns:
        bytes: The same audio with real chunk sizes in the header.
    """
    if len(audio) < 12 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        return audio
    fixed = bytearray(audio)
    if struct.unpack_from("<I", fixed, 4)[0] == STREAMED_WAV_SIZE:
        struct.pack_into("<I", fixed, 4, len(fixed) - 8)
    offset = 12
    while offset + 8 <= len(fixed):
        chunk_id = bytes(fixed[offset : offset + 4])
        size = struct.unpack_from("<I", fixed, offset + 4)[0]
        if chunk_id == b"data":
            if size == STREAMED_WAV_SIZE:
                struct.pack_into("<I", fixed, offset + 4, len(fixed) - offset - 8)
            break
        offset += 8 + size + (size % 2)
    return bytes(fixed)


class OllamaSpeech(_OllamaClientMixin):
    """Text-to-speech and speech-to-text backed by an Ollama daemon.

    Pull the model first (``ollama pull phonon`` for English speech, ``ollama pull
    lfm3-audio`` for 18 languages and transcription). A request the daemon refuses with
    ``400`` (a model without the ``speech`` or ``audio`` capability, an unknown voice,
    bad input) raises :class:`~tempest_agents.errors.InvalidInputError` (or the
    registered factory's error) with the daemon's message; a model that is not pulled,
    or a daemon failure, raises :class:`~tempest_agents.genai.OllamaError`. It satisfies
    :class:`~tempest_agents.genai.audio.SpeechTranscriber` and
    :class:`~tempest_agents.genai.audio.SpeechSynthesizer`, so it backs ``/transcribe``
    and ``/tts`` in the SDK's ``make_genai_router``.

    ``keep_alive``, ``metrics`` and ``generation_cache`` from the shared
    Ollama client stay ``None``: the speech endpoints ignore ``keep_alive``,
    and there is no text generation to meter or cache.

    Attributes:
        model (str): The Ollama model tag.
        base_url (str): The daemon base URL.
        timeout (float): Per-request HTTP timeout in seconds.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = 120.0,
        http_client: HTTPClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        """Configure the connection to the Ollama daemon.

        Args:
            model (str): The Ollama model tag (e.g. ``"phonon"`` or
                ``"lfm3-audio"``).
            base_url (str): Base URL of the Ollama daemon.
            timeout (float): Per-request HTTP timeout in seconds. The first
                request after a pull loads the model and can be slow:
                measured at 116 s for ``phonon`` and 55 s for ``lfm3-audio``
                on an RTX 4070 Ti SUPER, against 1.4 s for a later reload.
            http_client (HTTPClient | None): An injected client (connection
                reuse). When ``None``, one is created lazily and owned here.
            transport (httpx.AsyncBaseTransport | None): Explicit transport
                for the lazily-created client, such as an
                ``httpx.MockTransport`` in tests.
            retry_policy (RetryPolicy | None): Retry configuration for the
                lazily-created client; ``None`` keeps the Ollama default of
                not retrying a read timeout. A retryable status (``5xx``)
                is still retried, and each retry redoes the whole synthesis
                or transcription.
        """
        super().__init__(
            model,
            base_url=base_url,
            timeout=timeout,
            http_client=http_client,
            transport=transport,
            retry_policy=retry_policy,
        )

    async def synthesize(
        self,
        text: str,
        /,
        *,
        voice: str | None = None,
        speaker: str | None = None,
        language: str | None = None,
        response_format: SpeechFormat = "wav",
        out_path: str | Path | None = None,
    ) -> bytes:
        """Generate speech audio from ``text``.

        Args:
            text (str): The text to speak. The daemon rejects empty or
                blank input and input over 4096 characters with ``400``.
            voice (str | None): A voice name from :meth:`voices`
                (case-insensitive on the daemon). ``None`` uses the model's
                ``default`` voice.
            speaker (str | None): The same as ``voice``, under the name
                :class:`~tempest_agents.genai.audio.TextToSpeech` and
                the ``/tts`` route use, so this class satisfies
                :class:`~tempest_agents.genai.audio.SpeechSynthesizer`.
            language (str | None): Must stay ``None``; the voice decides
                the language.
            response_format (SpeechFormat): ``"wav"`` (16-bit mono 24 kHz
                with real header sizes) or ``"pcm"`` (the same samples, raw
                little-endian, no header). The daemon refuses other formats.
            out_path (str | Path | None): When given, also write the audio
                there (exactly the returned bytes, so raw samples for
                ``"pcm"``); the parent directory must exist. The bytes are
                returned either way.

        Returns:
            bytes: The synthesized audio.

        Raises:
            InvalidInputError: When ``language`` is given, when ``voice``
                and ``speaker`` name different voices, or when the daemon
                refuses the request with ``400`` (unknown voice, model
                without speech, empty input or input over 4096 characters).
            OllamaError: When the model is not pulled or the daemon fails.
            httpx.HTTPError: When the daemon cannot be reached or does not
                answer in time.
        """
        payload = self._speech_payload(text, voice, speaker, language, response_format)
        async with genai_span("speech", self.model):
            response = await self._http().post(
                f"{self.base_url}/v1/audio/speech",
                json=payload,
            )
            _raise_for_response(self.model, response)
            audio = response.content
        if response_format == "wav":
            audio = fix_streamed_wav_sizes(audio)
        if out_path is not None:
            await asyncio.to_thread(Path(out_path).write_bytes, audio)
        return audio

    def _speech_payload(
        self,
        text: str,
        voice: str | None,
        speaker: str | None,
        language: str | None,
        response_format: SpeechFormat,
    ) -> dict[str, Any]:
        """Validate the voice arguments and build the speech request body.

        Args:
            text (str): The text to speak.
            voice (str | None): The voice name.
            speaker (str | None): The same as ``voice``.
            language (str | None): Must be ``None``.
            response_format (SpeechFormat): ``"wav"`` or ``"pcm"``.

        Returns:
            dict[str, Any]: The JSON body for ``/v1/audio/speech``.

        Raises:
            InvalidInputError: When ``language`` is given, or ``voice`` and
                ``speaker`` name different voices.
        """
        _refuse_language(language)
        if voice is not None and speaker is not None and voice != speaker:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                message="voice and speaker name different voices",
                details={"field": "speaker"},
            )
        chosen = voice if voice is not None else speaker
        payload: dict[str, Any] = {
            "model": self.model,
            "input": text,
            "response_format": response_format,
        }
        if chosen is not None:
            payload["voice"] = chosen
        return payload

    async def stream_speech(
        self,
        text: str,
        /,
        *,
        voice: str | None = None,
        speaker: str | None = None,
        language: str | None = None,
        response_format: SpeechFormat = "pcm",
    ) -> AsyncGenerator[bytes, None]:
        """Yield the speech audio as the daemon generates it.

        Where :meth:`synthesize` waits for the whole clip, this yields each
        chunk as the daemon flushes it, so a player (or a
        ``StreamingResponse``) starts before synthesis ends. ``"pcm"`` (the
        default here) is raw 16-bit mono 24 kHz with no header, the format a
        streaming player wants; ``"wav"`` starts with a header whose sizes
        are the streamed ``0xFFFFFFFF`` placeholder, since the length is not
        known up front.

        Args:
            text (str): The text to speak.
            voice (str | None): A voice name from :meth:`voices`.
            speaker (str | None): The same as ``voice``.
            language (str | None): Must stay ``None``; the voice decides the
                language.
            response_format (SpeechFormat): ``"pcm"`` or ``"wav"``.

        Closing the iterator early (a client that disconnects from a
        ``StreamingResponse``) closes the daemon connection right away. There
        is no tracing span here, unlike :meth:`synthesize`: a span held across
        ``yield`` is closed by whoever finalizes the generator, and a consumer
        that breaks out of the loop without closing it leaves that to the event loop, in
        another context -- measured with OpenTelemetry installed, every such
        stream logged ``Failed to detach context``. A ``"wav"`` stream is
        passed through as the daemon sends it; only :meth:`synthesize`, which
        holds the whole clip, can rewrite the header sizes.

        Yields:
            bytes: The audio, chunk by chunk.

        Raises:
            InvalidInputError: Before any request when ``language`` is
                given or ``voice`` and ``speaker`` disagree; before the
                first chunk when the daemon refuses with ``400``.
            OllamaError: When the model is not pulled or the daemon fails.
            httpx.HTTPError: When the daemon cannot be reached or does not
                answer in time.
        """
        payload = self._speech_payload(text, voice, speaker, language, response_format)
        httpx = _require_httpx()
        chunks = self._http().stream_bytes(
            "POST",
            f"{self.base_url}/v1/audio/speech",
            json=payload,
        )
        async with aclosing(chunks):
            try:
                async for chunk in chunks:
                    yield chunk
            except httpx.HTTPStatusError as exc:
                _raise_for_response(self.model, exc.response)
                raise

    async def primed_speech_stream(
        self,
        text: str,
        /,
        *,
        voice: str | None = None,
        speaker: str | None = None,
        language: str | None = None,
        response_format: SpeechFormat = "pcm",
    ) -> PrimedSpeechStream:
        """Pull the first chunk of :meth:`stream_speech`, then hand back the rest.

        A streaming HTTP response sends its status and headers before
        reading the first chunk, so an error raised by :meth:`stream_speech`
        on its first chunk (an unknown voice) reaches the client as ``200``
        with an empty body -- measured with Starlette's
        ``StreamingResponse``. Priming the stream here makes a refusal
        raise before any response exists, where the web layer's error
        handler turns it into a ``422``, and the audio that follows still
        streams. Framework-free: wrap the result in Starlette's
        ``StreamingResponse`` (:meth:`speech_response` does) or Django's
        ``StreamingHttpResponse``.

        Args:
            text (str): The text to speak.
            voice (str | None): A voice name from :meth:`voices`.
            speaker (str | None): The same as ``voice``.
            language (str | None): Must stay ``None``.
            response_format (SpeechFormat): ``"pcm"`` (served as
                ``audio/L16; rate=24000; channels=1``) or ``"wav"``
                (``audio/wav``).

        Returns:
            PrimedSpeechStream: The chunks, first one included, and the
            media type to serve them with.

        Raises:
            InvalidInputError: When the request or the daemon refuses (see
                :meth:`stream_speech`), or the registered factory's error.
            OllamaError: When the model is not pulled or the daemon fails.
        """
        chunks = self.stream_speech(
            text,
            voice=voice,
            speaker=speaker,
            language=language,
            response_format=response_format,
        )
        try:
            first = await anext(chunks)
        except StopAsyncIteration:
            first = b""
        except BaseException:
            await chunks.aclose()
            raise

        async def _rest() -> AsyncIterator[bytes]:
            """Replay the primed chunk, then stream the rest.

            Yields:
                bytes: The audio chunks.
            """
            async with aclosing(chunks):
                if first:
                    yield first
                async for chunk in chunks:
                    yield chunk

        media_type = "audio/wav" if response_format == "wav" else PCM_MEDIA_TYPE
        return PrimedSpeechStream(chunks=_rest(), media_type=media_type)

    async def speech_response(
        self,
        text: str,
        /,
        *,
        voice: str | None = None,
        speaker: str | None = None,
        language: str | None = None,
        response_format: SpeechFormat = "pcm",
    ) -> StreamingResponse:
        """Return a Starlette ``StreamingResponse`` that fails as ``422`` early.

        :meth:`primed_speech_stream` wrapped in Starlette's
        ``StreamingResponse``, for FastAPI and Starlette apps. Starlette is
        imported when this method runs, never at module import, so the
        module stays framework-free; calling it without Starlette installed
        raises ``ImportError``.

        Args:
            text (str): The text to speak.
            voice (str | None): A voice name from :meth:`voices`.
            speaker (str | None): The same as ``voice``.
            language (str | None): Must stay ``None``.
            response_format (SpeechFormat): ``"pcm"`` or ``"wav"``.

        Returns:
            StreamingResponse: The audio, streamed.

        Raises:
            InvalidInputError: When the request or the daemon refuses, or
                the registered factory's error.
            OllamaError: When the model is not pulled or the daemon fails.
        """
        from starlette.responses import StreamingResponse

        primed = await self.primed_speech_stream(
            text,
            voice=voice,
            speaker=speaker,
            language=language,
            response_format=response_format,
        )
        return StreamingResponse(primed.chunks, media_type=primed.media_type)

    async def transcribe(
        self,
        audio: str | Path | bytes,
        /,
        *,
        language: str | None = None,
        prompt: str | None = None,
        temperature: float | None = None,
    ) -> Transcription:
        """Transcribe speech with a model that has the ``audio`` capability.

        The daemon sniffs the container itself: MP3 bytes uploaded under a
        ``.wav`` name, and a WAV uploaded with no extension, were both
        transcribed. Ollama 0.40.13 returns a single segment spanning the
        whole clip, and no language is reported (see the module docstring).

        Args:
            audio (str | Path | bytes): A local file path or the audio
                bytes. A string is always a path; it is never fetched.
            language (str | None): Must stay ``None``; present so this class
                satisfies
                :class:`~tempest_agents.genai.audio.SpeechTranscriber`.
            prompt (str | None): Must stay ``None``, for the same reason.
            temperature (float | None): Must stay ``None``, for the same
                reason.

        Returns:
            Transcription: The text, the duration the daemon measured, and
                its segments.

        Raises:
            InvalidInputError: When ``language``, ``prompt`` or
                ``temperature`` is given, or when the daemon refuses the
                request with ``400`` (audio that does not decode, model
                without audio input).
            FileNotFoundError: When ``audio`` is not an existing regular
                file. The message carries the file name only, never the full
                path, since the string may come from a form field.
            OllamaError: When the model is not pulled, the daemon fails, or
                it answers with something other than a JSON object.
            httpx.HTTPError: When the daemon cannot be reached or does not
                answer in time.
        """
        _refuse_language(language)
        _refuse_transcription_hints(prompt, temperature)
        if isinstance(audio, bytes):
            content, filename = audio, "audio"
        else:
            path = Path(audio)
            if not await asyncio.to_thread(path.is_file):
                raise FileNotFoundError(
                    f"audio must be a local file, got {path.name!r}",
                )
            content = await asyncio.to_thread(path.read_bytes)
            filename = path.name
        async with genai_span("transcribe", self.model):
            response = await self._http().post(
                f"{self.base_url}/v1/audio/transcriptions",
                data={"model": self.model, "response_format": "verbose_json"},
                files={"file": (filename, content)},
            )
            _raise_for_response(self.model, response)
            data = _json_body(self.model, response)
        return Transcription(
            text=str(data.get("text") or "").strip(),
            duration=float(data.get("duration") or 0.0),
            segments=[
                TranscriptionSegment(
                    start=float(segment.get("start") or 0.0),
                    end=float(segment.get("end") or 0.0),
                    text=str(segment.get("text") or "").strip(),
                )
                for segment in data.get("segments") or []
            ],
        )

    async def voices(self) -> list[str]:
        """List the voices the model offers, as ``/api/show`` reports them.

        Returns:
            list[str]: The voice names, in the daemon's order; empty for a
                model without voices.

        Raises:
            OllamaError: When the daemon rejects the request (model not
                pulled) or answers with something other than a JSON object.
            httpx.HTTPError: When the daemon cannot be reached or does not
                answer in time.
        """
        async with genai_span("voices", self.model):
            response = await self._http().post(
                f"{self.base_url}/api/show",
                json={"model": self.model},
            )
            _raise_for_response(self.model, response)
            data = _json_body(self.model, response)
        return [str(voice) for voice in data.get("voices") or []]


__all__: list[str] = [
    "PCM_MEDIA_TYPE",
    "STREAMED_WAV_SIZE",
    "OllamaSpeech",
    "PrimedSpeechStream",
    "SpeechFormat",
    "fix_streamed_wav_sizes",
]
