"""Self-hosted audio — speech-to-text and text-to-speech on your hardware.

`SpeechToText` (faster-whisper) interprets audio into text; `TextToSpeech`
(Coqui TTS) generates audio from text. Both load lazily and run inference
in worker threads. The engines live behind the ``[audio]`` extra and
import lazily, so this package imports without it.

Names load on first access (PEP 562) through :func:`__getattr__`, so
importing this package does not import every submodule it re-exports.
Type checkers read the names from the
``TYPE_CHECKING`` block.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tempest_agents._lazy import load_lazy_attribute

if TYPE_CHECKING:
    from tempest_agents.genai.audio.backends import (
        SpeechSynthesizer as SpeechSynthesizer,
    )
    from tempest_agents.genai.audio.backends import (
        SpeechTranscriber as SpeechTranscriber,
    )
    from tempest_agents.genai.audio.backends import (
        StreamingSpeechSynthesizer as StreamingSpeechSynthesizer,
    )
    from tempest_agents.genai.audio.bark import (
        DEFAULT_BARK_MODEL as DEFAULT_BARK_MODEL,
    )
    from tempest_agents.genai.audio.bark import BarkSpeech as BarkSpeech
    from tempest_agents.genai.audio.bark import split_for_bark as split_for_bark
    from tempest_agents.genai.audio.conversation import (
        ConversationTranscriber as ConversationTranscriber,
    )
    from tempest_agents.genai.audio.conversation import (
        IdentifiedVoice as IdentifiedVoice,
    )
    from tempest_agents.genai.audio.conversation import (
        VoiceIdentifier as VoiceIdentifier,
    )
    from tempest_agents.genai.audio.conversation import align_turns as align_turns
    from tempest_agents.genai.audio.decoding import (
        DEFAULT_MAX_AUDIO_SECONDS as DEFAULT_MAX_AUDIO_SECONDS,
    )
    from tempest_agents.genai.audio.decoding import MAX_CHANNELS as MAX_CHANNELS
    from tempest_agents.genai.audio.decoding import (
        MAX_SOURCE_RATE as MAX_SOURCE_RATE,
    )
    from tempest_agents.genai.audio.decoding import (
        MIN_SOURCE_RATE as MIN_SOURCE_RATE,
    )
    from tempest_agents.genai.audio.diarization import (
        DEFAULT_CLUSTERING_THRESHOLD as DEFAULT_CLUSTERING_THRESHOLD,
    )
    from tempest_agents.genai.audio.diarization import (
        DIARIZATION_SAMPLE_RATE as DIARIZATION_SAMPLE_RATE,
    )
    from tempest_agents.genai.audio.diarization import (
        EMBEDDING_MODEL as EMBEDDING_MODEL,
    )
    from tempest_agents.genai.audio.diarization import (
        SEGMENTATION_MODEL as SEGMENTATION_MODEL,
    )
    from tempest_agents.genai.audio.diarization import (
        DiarizationModel as DiarizationModel,
    )
    from tempest_agents.genai.audio.diarization import (
        SpeakerDiarizer as SpeakerDiarizer,
    )
    from tempest_agents.genai.audio.diarization import (
        default_cache_dir as default_cache_dir,
    )
    from tempest_agents.genai.audio.diarization import (
        ensure_models as ensure_models,
    )
    from tempest_agents.genai.audio.language import LanguageEnum as LanguageEnum
    from tempest_agents.genai.audio.language import (
        LanguagePreset as LanguagePreset,
    )
    from tempest_agents.genai.audio.language import preset_for as preset_for
    from tempest_agents.genai.audio.pcm import PCM_CHANNELS as PCM_CHANNELS
    from tempest_agents.genai.audio.pcm import PCM_CHUNK_BYTES as PCM_CHUNK_BYTES
    from tempest_agents.genai.audio.pcm import PCM_SAMPLE_RATE as PCM_SAMPLE_RATE
    from tempest_agents.genai.audio.pcm import (
        PCM_SAMPLE_WIDTH as PCM_SAMPLE_WIDTH,
    )
    from tempest_agents.genai.audio.pcm import PCMAligner as PCMAligner
    from tempest_agents.genai.audio.pcm import float_to_pcm16 as float_to_pcm16
    from tempest_agents.genai.audio.pcm import pcm_to_wav as pcm_to_wav
    from tempest_agents.genai.audio.pcm import split_pcm as split_pcm
    from tempest_agents.genai.audio.pcm import wav_to_pcm as wav_to_pcm
    from tempest_agents.genai.audio.schemas import (
        DiarizedTranscription as DiarizedTranscription,
    )
    from tempest_agents.genai.audio.schemas import (
        SpeakerTurn as SpeakerTurn,
    )
    from tempest_agents.genai.audio.schemas import (
        Transcription as Transcription,
    )
    from tempest_agents.genai.audio.schemas import (
        TranscriptionSegment as TranscriptionSegment,
    )
    from tempest_agents.genai.audio.schemas import (
        TranscriptionWord as TranscriptionWord,
    )
    from tempest_agents.genai.audio.speaker_count import (
        DEFAULT_AFFINITY_PERCENTILE as DEFAULT_AFFINITY_PERCENTILE,
    )
    from tempest_agents.genai.audio.speaker_count import (
        DEFAULT_MAX_SPEAKERS as DEFAULT_MAX_SPEAKERS,
    )
    from tempest_agents.genai.audio.speaker_count import (
        affinity_report as affinity_report,
    )
    from tempest_agents.genai.audio.speaker_count import (
        estimate_speaker_count as estimate_speaker_count,
    )
    from tempest_agents.genai.audio.stt import SpeechToText as SpeechToText
    from tempest_agents.genai.audio.stt import (
        resolve_audio_device as resolve_audio_device,
    )
    from tempest_agents.genai.audio.tts import TTS_DTYPES as TTS_DTYPES
    from tempest_agents.genai.audio.tts import TextToSpeech as TextToSpeech
    from tempest_agents.genai.audio.tts import TTSDtype as TTSDtype
    from tempest_agents.genai.audio.tts import (
        half_xtts_transformer as half_xtts_transformer,
    )
    from tempest_agents.genai.audio.tts import split_for_xtts as split_for_xtts
    from tempest_agents.genai.audio.voiceprint import (
        DEFAULT_MATCH_THRESHOLD as DEFAULT_MATCH_THRESHOLD,
    )
    from tempest_agents.genai.audio.voiceprint import (
        EMBEDDING_DIMENSIONS as EMBEDDING_DIMENSIONS,
    )
    from tempest_agents.genai.audio.voiceprint import (
        MIN_ENROLLMENT_SECONDS as MIN_ENROLLMENT_SECONDS,
    )
    from tempest_agents.genai.audio.voiceprint import (
        VoiceEmbedder as VoiceEmbedder,
    )
    from tempest_agents.genai.audio.voiceprint import VoiceMatch as VoiceMatch
    from tempest_agents.genai.audio.voiceprint import (
        cosine_similarity as cosine_similarity,
    )
    from tempest_agents.genai.audio.voiceprint import (
        pack_embedding as pack_embedding,
    )
    from tempest_agents.genai.audio.voiceprint import (
        unpack_embedding as unpack_embedding,
    )
    from tempest_agents.genai.audio.xtts_tuning import (
        XTTS_WHOLE_PAUSE_MS as XTTS_WHOLE_PAUSE_MS,
    )
    from tempest_agents.genai.audio.xtts_tuning import XTTSSampling as XTTSSampling
    from tempest_agents.genai.audio.xtts_tuning import (
        drop_final_period as drop_final_period,
    )
    from tempest_agents.genai.audio.xtts_tuning import silence_pcm as silence_pcm

_LAZY_ATTRIBUTES: dict[str, str] = {
    "affinity_report": "tempest_agents.genai.audio.speaker_count",
    "align_turns": "tempest_agents.genai.audio.conversation",
    "BarkSpeech": "tempest_agents.genai.audio.bark",
    "ConversationTranscriber": "tempest_agents.genai.audio.conversation",
    "IdentifiedVoice": "tempest_agents.genai.audio.conversation",
    "VoiceIdentifier": "tempest_agents.genai.audio.conversation",
    "cosine_similarity": "tempest_agents.genai.audio.voiceprint",
    "DEFAULT_AFFINITY_PERCENTILE": "tempest_agents.genai.audio.speaker_count",
    "DEFAULT_BARK_MODEL": "tempest_agents.genai.audio.bark",
    "default_cache_dir": "tempest_agents.genai.audio.diarization",
    "DEFAULT_CLUSTERING_THRESHOLD": "tempest_agents.genai.audio.diarization",
    "DEFAULT_MATCH_THRESHOLD": "tempest_agents.genai.audio.voiceprint",
    "DEFAULT_MAX_AUDIO_SECONDS": "tempest_agents.genai.audio.decoding",
    "DEFAULT_MAX_SPEAKERS": "tempest_agents.genai.audio.speaker_count",
    "DIARIZATION_SAMPLE_RATE": "tempest_agents.genai.audio.diarization",
    "DiarizationModel": "tempest_agents.genai.audio.diarization",
    "DiarizedTranscription": "tempest_agents.genai.audio.schemas",
    "drop_final_period": "tempest_agents.genai.audio.xtts_tuning",
    "EMBEDDING_DIMENSIONS": "tempest_agents.genai.audio.voiceprint",
    "EMBEDDING_MODEL": "tempest_agents.genai.audio.diarization",
    "ensure_models": "tempest_agents.genai.audio.diarization",
    "estimate_speaker_count": "tempest_agents.genai.audio.speaker_count",
    "float_to_pcm16": "tempest_agents.genai.audio.pcm",
    "half_xtts_transformer": "tempest_agents.genai.audio.tts",
    "LanguageEnum": "tempest_agents.genai.audio.language",
    "LanguagePreset": "tempest_agents.genai.audio.language",
    "MAX_CHANNELS": "tempest_agents.genai.audio.decoding",
    "MAX_SOURCE_RATE": "tempest_agents.genai.audio.decoding",
    "MIN_ENROLLMENT_SECONDS": "tempest_agents.genai.audio.voiceprint",
    "MIN_SOURCE_RATE": "tempest_agents.genai.audio.decoding",
    "pack_embedding": "tempest_agents.genai.audio.voiceprint",
    "PCM_CHANNELS": "tempest_agents.genai.audio.pcm",
    "PCM_CHUNK_BYTES": "tempest_agents.genai.audio.pcm",
    "PCM_SAMPLE_RATE": "tempest_agents.genai.audio.pcm",
    "PCM_SAMPLE_WIDTH": "tempest_agents.genai.audio.pcm",
    "pcm_to_wav": "tempest_agents.genai.audio.pcm",
    "PCMAligner": "tempest_agents.genai.audio.pcm",
    "preset_for": "tempest_agents.genai.audio.language",
    "resolve_audio_device": "tempest_agents.genai.audio.stt",
    "SEGMENTATION_MODEL": "tempest_agents.genai.audio.diarization",
    "silence_pcm": "tempest_agents.genai.audio.xtts_tuning",
    "SpeakerDiarizer": "tempest_agents.genai.audio.diarization",
    "SpeakerTurn": "tempest_agents.genai.audio.schemas",
    "SpeechSynthesizer": "tempest_agents.genai.audio.backends",
    "SpeechToText": "tempest_agents.genai.audio.stt",
    "SpeechTranscriber": "tempest_agents.genai.audio.backends",
    "split_for_bark": "tempest_agents.genai.audio.bark",
    "split_for_xtts": "tempest_agents.genai.audio.tts",
    "split_pcm": "tempest_agents.genai.audio.pcm",
    "StreamingSpeechSynthesizer": "tempest_agents.genai.audio.backends",
    "TextToSpeech": "tempest_agents.genai.audio.tts",
    "Transcription": "tempest_agents.genai.audio.schemas",
    "TranscriptionSegment": "tempest_agents.genai.audio.schemas",
    "TranscriptionWord": "tempest_agents.genai.audio.schemas",
    "TTS_DTYPES": "tempest_agents.genai.audio.tts",
    "TTSDtype": "tempest_agents.genai.audio.tts",
    "unpack_embedding": "tempest_agents.genai.audio.voiceprint",
    "VoiceEmbedder": "tempest_agents.genai.audio.voiceprint",
    "VoiceMatch": "tempest_agents.genai.audio.voiceprint",
    "wav_to_pcm": "tempest_agents.genai.audio.pcm",
    "XTTS_WHOLE_PAUSE_MS": "tempest_agents.genai.audio.xtts_tuning",
    "XTTSSampling": "tempest_agents.genai.audio.xtts_tuning",
}
"""Exported name → submodule that defines it, for :func:`__getattr__`."""

if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        """Import an exported name on first access and cache it.

        Defined only when not type checking: a module-level ``__getattr__``
        makes a checker type **every** unknown attribute as ``Any``, so a
        misspelled name would stop being an error in the consumer's code.
        Checkers read the names from the ``TYPE_CHECKING`` block instead.

        Args:
            name (str): The attribute being looked up.

        Returns:
            Any: The object the defining submodule exports under ``name``,
            or the submodule itself.

        Raises:
            AttributeError: When ``name`` is neither exported nor a
                submodule.
        """
        return load_lazy_attribute(__name__, name, _LAZY_ATTRIBUTES, globals())


def __dir__() -> list[str]:
    """List the exported names, loaded or not.

    Returns:
        list[str]: :data:`__all__` plus the module's own globals.
    """
    return sorted({*globals(), *__all__})


__all__: list[str] = [
    "DEFAULT_AFFINITY_PERCENTILE",
    "DEFAULT_BARK_MODEL",
    "DEFAULT_CLUSTERING_THRESHOLD",
    "DEFAULT_MATCH_THRESHOLD",
    "DEFAULT_MAX_AUDIO_SECONDS",
    "DEFAULT_MAX_SPEAKERS",
    "DIARIZATION_SAMPLE_RATE",
    "EMBEDDING_DIMENSIONS",
    "EMBEDDING_MODEL",
    "MAX_CHANNELS",
    "MAX_SOURCE_RATE",
    "MIN_ENROLLMENT_SECONDS",
    "MIN_SOURCE_RATE",
    "PCM_CHANNELS",
    "PCM_CHUNK_BYTES",
    "PCM_SAMPLE_RATE",
    "PCM_SAMPLE_WIDTH",
    "SEGMENTATION_MODEL",
    "TTS_DTYPES",
    "XTTS_WHOLE_PAUSE_MS",
    "BarkSpeech",
    "ConversationTranscriber",
    "DiarizationModel",
    "DiarizedTranscription",
    "IdentifiedVoice",
    "LanguageEnum",
    "LanguagePreset",
    "PCMAligner",
    "SpeakerDiarizer",
    "SpeakerTurn",
    "SpeechSynthesizer",
    "SpeechToText",
    "SpeechTranscriber",
    "StreamingSpeechSynthesizer",
    "TTSDtype",
    "TextToSpeech",
    "Transcription",
    "TranscriptionSegment",
    "TranscriptionWord",
    "VoiceEmbedder",
    "VoiceIdentifier",
    "VoiceMatch",
    "XTTSSampling",
    "affinity_report",
    "align_turns",
    "cosine_similarity",
    "default_cache_dir",
    "drop_final_period",
    "ensure_models",
    "estimate_speaker_count",
    "float_to_pcm16",
    "half_xtts_transformer",
    "pack_embedding",
    "pcm_to_wav",
    "preset_for",
    "resolve_audio_device",
    "silence_pcm",
    "split_for_bark",
    "split_for_xtts",
    "split_pcm",
    "unpack_embedding",
    "wav_to_pcm",
]
