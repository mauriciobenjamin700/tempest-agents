"""Self-hosted generative AI — run HuggingFace models on your own hardware.

The first slice ships the **capacity check**: before you download and
load a model, ask whether the host can actually run it. Everything here
imports without the ``[local]`` extra; ``torch`` / ``transformers`` are
only needed to probe real GPUs and (later) run inference.

Names load on first access (PEP 562) through :func:`__getattr__`, so
importing this package does not import every submodule it re-exports:
a provider or a RAG helper loads its own module and nothing else. Type
checkers read the names from the
``TYPE_CHECKING`` block.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tempest_agents._lazy import load_lazy_attribute

if TYPE_CHECKING:
    from tempest_agents.genai.anthropic import (
        ANTHROPIC_STOP_REASONS as ANTHROPIC_STOP_REASONS,
    )
    from tempest_agents.genai.anthropic import ANTHROPIC_VERSION as ANTHROPIC_VERSION
    from tempest_agents.genai.anthropic import (
        DEFAULT_ANTHROPIC_MAX_TOKENS as DEFAULT_ANTHROPIC_MAX_TOKENS,
    )
    from tempest_agents.genai.anthropic import (
        DEFAULT_ANTHROPIC_MODEL as DEFAULT_ANTHROPIC_MODEL,
    )
    from tempest_agents.genai.anthropic import (
        DEFAULT_ANTHROPIC_URL as DEFAULT_ANTHROPIC_URL,
    )
    from tempest_agents.genai.anthropic import AnthropicGenerator as AnthropicGenerator
    from tempest_agents.genai.anthropic import (
        to_anthropic_document as to_anthropic_document,
    )
    from tempest_agents.genai.anthropic import to_anthropic_image as to_anthropic_image
    from tempest_agents.genai.audio_generation import (
        AudioDiffusionPipeline as AudioDiffusionPipeline,
    )
    from tempest_agents.genai.audio_generation import AudioGenerator as AudioGenerator
    from tempest_agents.genai.audio_generation import (
        AudioPipelineOutput as AudioPipelineOutput,
    )
    from tempest_agents.genai.audio_generation import (
        SupportsAudioGeneration as SupportsAudioGeneration,
    )
    from tempest_agents.genai.batching import BatchScheduler as BatchScheduler
    from tempest_agents.genai.calibration import ThresholdChoice as ThresholdChoice
    from tempest_agents.genai.calibration import choose_threshold as choose_threshold
    from tempest_agents.genai.catalog import EmbeddingModelEnum as EmbeddingModelEnum
    from tempest_agents.genai.catalog import ImageModelEnum as ImageModelEnum
    from tempest_agents.genai.catalog import RerankerModelEnum as RerankerModelEnum
    from tempest_agents.genai.catalog import (
        SpeechToTextModelEnum as SpeechToTextModelEnum,
    )
    from tempest_agents.genai.catalog import TextModelEnum as TextModelEnum
    from tempest_agents.genai.catalog import (
        TextToSpeechModelEnum as TextToSpeechModelEnum,
    )
    from tempest_agents.genai.catalog import VideoModelEnum as VideoModelEnum
    from tempest_agents.genai.catalog import VisionModelEnum as VisionModelEnum
    from tempest_agents.genai.cli import CLI_BINARY_NOT_FOUND as CLI_BINARY_NOT_FOUND
    from tempest_agents.genai.cli import CLI_EXIT_ERROR as CLI_EXIT_ERROR
    from tempest_agents.genai.cli import CLI_INVALID_INPUT as CLI_INVALID_INPUT
    from tempest_agents.genai.cli import CLI_MALFORMED_OUTPUT as CLI_MALFORMED_OUTPUT
    from tempest_agents.genai.cli import CLI_NOT_AUTHENTICATED as CLI_NOT_AUTHENTICATED
    from tempest_agents.genai.cli import CLI_PROVIDERS as CLI_PROVIDERS
    from tempest_agents.genai.cli import CLI_RATE_LIMITED as CLI_RATE_LIMITED
    from tempest_agents.genai.cli import CLI_TIMEOUT as CLI_TIMEOUT
    from tempest_agents.genai.cli import (
        DEFAULT_CLI_ENV_ALLOWLIST as DEFAULT_CLI_ENV_ALLOWLIST,
    )
    from tempest_agents.genai.cli import (
        DEFAULT_CLI_MAX_OUTPUT_BYTES as DEFAULT_CLI_MAX_OUTPUT_BYTES,
    )
    from tempest_agents.genai.cli import DEFAULT_CLI_TIMEOUT as DEFAULT_CLI_TIMEOUT
    from tempest_agents.genai.cli import AgyCLIGenerator as AgyCLIGenerator
    from tempest_agents.genai.cli import ClaudeCLIGenerator as ClaudeCLIGenerator
    from tempest_agents.genai.cli import CLIGenerator as CLIGenerator
    from tempest_agents.genai.cli import CLIProcessResult as CLIProcessResult
    from tempest_agents.genai.cli import CLIProvider as CLIProvider
    from tempest_agents.genai.cli import CLIRunner as CLIRunner
    from tempest_agents.genai.cli import SubprocessCLIRunner as SubprocessCLIRunner
    from tempest_agents.genai.cli import build_cli_env as build_cli_env
    from tempest_agents.genai.cli import cli_generator as cli_generator
    from tempest_agents.genai.cli import format_cli_messages as format_cli_messages
    from tempest_agents.genai.cli import resolve_cli_binary as resolve_cli_binary
    from tempest_agents.genai.cli_testing import FakeCLIRunner as FakeCLIRunner
    from tempest_agents.genai.cli_testing import RecordedCLICall as RecordedCLICall
    from tempest_agents.genai.cli_testing import cli_error_reply as cli_error_reply
    from tempest_agents.genai.cli_testing import cli_json_reply as cli_json_reply
    from tempest_agents.genai.cli_testing import cli_timeout_reply as cli_timeout_reply
    from tempest_agents.genai.cli_testing import fake_which as fake_which
    from tempest_agents.genai.completion import (
        DEFAULT_DOCUMENT_FILENAME as DEFAULT_DOCUMENT_FILENAME,
    )
    from tempest_agents.genai.completion import (
        DOCUMENT_MEDIA_TYPES as DOCUMENT_MEDIA_TYPES,
    )
    from tempest_agents.genai.completion import PDF_MEDIA_TYPE as PDF_MEDIA_TYPE
    from tempest_agents.genai.completion import Effort as Effort
    from tempest_agents.genai.completion import StopReason as StopReason
    from tempest_agents.genai.completion import (
        StructuredCompletion as StructuredCompletion,
    )
    from tempest_agents.genai.completion import (
        StructuredCompletionBackend as StructuredCompletionBackend,
    )
    from tempest_agents.genai.completion import (
        build_structured_completion as build_structured_completion,
    )
    from tempest_agents.genai.completion import document_part as document_part
    from tempest_agents.genai.completion import image_part as image_part
    from tempest_agents.genai.completion import is_document_part as is_document_part
    from tempest_agents.genai.embedding_prefixes import (
        MULTILINGUAL_E5_PREFIXES as MULTILINGUAL_E5_PREFIXES,
    )
    from tempest_agents.genai.embedding_prefixes import (
        NOMIC_EMBED_TEXT_PREFIXES as NOMIC_EMBED_TEXT_PREFIXES,
    )
    from tempest_agents.genai.embedding_prefixes import (
        EmbeddingPrefixes as EmbeddingPrefixes,
    )
    from tempest_agents.genai.embeddings import (
        AsyncEmbeddingCache as AsyncEmbeddingCache,
    )
    from tempest_agents.genai.embeddings import Embedder as Embedder
    from tempest_agents.genai.embeddings import EmbeddingCache as EmbeddingCache
    from tempest_agents.genai.embeddings import (
        InMemoryEmbeddingCache as InMemoryEmbeddingCache,
    )
    from tempest_agents.genai.embeddings import (
        RedisEmbeddingCache as RedisEmbeddingCache,
    )
    from tempest_agents.genai.embeddings import cosine_similarity as cosine_similarity
    from tempest_agents.genai.generation_cache import (
        AsyncGenerationCache as AsyncGenerationCache,
    )
    from tempest_agents.genai.generation_cache import GenerationCache as GenerationCache
    from tempest_agents.genai.generation_cache import (
        InMemoryGenerationCache as InMemoryGenerationCache,
    )
    from tempest_agents.genai.generation_cache import (
        RedisGenerationCache as RedisGenerationCache,
    )
    from tempest_agents.genai.generation_cache import cached_generate as cached_generate
    from tempest_agents.genai.generation_cache import (
        is_deterministic as is_deterministic,
    )
    from tempest_agents.genai.generation_cache import (
        make_generation_key as make_generation_key,
    )
    from tempest_agents.genai.grounding import (
        LOCATE_ANYTHING_BOXES as LOCATE_ANYTHING_BOXES,
    )
    from tempest_agents.genai.grounding import QWEN2_VL_BOXES as QWEN2_VL_BOXES
    from tempest_agents.genai.grounding import BoundingBox as BoundingBox
    from tempest_agents.genai.grounding import BoxFormat as BoxFormat
    from tempest_agents.genai.grounding import (
        GroundingFormatError as GroundingFormatError,
    )
    from tempest_agents.genai.grounding import GroundingResult as GroundingResult
    from tempest_agents.genai.grounding import SupportsVisionChat as SupportsVisionChat
    from tempest_agents.genai.grounding import VisionLocator as VisionLocator
    from tempest_agents.genai.grounding import parse_boxes as parse_boxes
    from tempest_agents.genai.hardware import (
        DEFAULT_DESKTOP_VRAM_MARGIN_BYTES as DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    )
    from tempest_agents.genai.hardware import bytes_per_param as bytes_per_param
    from tempest_agents.genai.hardware import can_run as can_run
    from tempest_agents.genai.hardware import (
        estimate_model_bytes as estimate_model_bytes,
    )
    from tempest_agents.genai.hardware import fetch_num_params as fetch_num_params
    from tempest_agents.genai.hardware import probe_hardware as probe_hardware
    from tempest_agents.genai.hardware import recommend as recommend
    from tempest_agents.genai.hosted import HostedAPIError as HostedAPIError
    from tempest_agents.genai.hosted import (
        HostedAuthenticationError as HostedAuthenticationError,
    )
    from tempest_agents.genai.hosted import HostedRateLimitError as HostedRateLimitError
    from tempest_agents.genai.hosted import HostedServerError as HostedServerError
    from tempest_agents.genai.hub import CachedModel as CachedModel
    from tempest_agents.genai.hub import CachedRevision as CachedRevision
    from tempest_agents.genai.hub import ModelRef as ModelRef
    from tempest_agents.genai.hub import ModelSnapshot as ModelSnapshot
    from tempest_agents.genai.hub import cache_size_bytes as cache_size_bytes
    from tempest_agents.genai.hub import download_model as download_model
    from tempest_agents.genai.hub import list_cached_models as list_cached_models
    from tempest_agents.genai.hub import model_disk_bytes as model_disk_bytes
    from tempest_agents.genai.hub import remove_cached_model as remove_cached_model
    from tempest_agents.genai.hub import resolve_revision as resolve_revision
    from tempest_agents.genai.image import CPU_OFFLOAD_MODES as CPU_OFFLOAD_MODES
    from tempest_agents.genai.image import CpuOffloadMode as CpuOffloadMode
    from tempest_agents.genai.image import (
        ImageDiffusionPipeline as ImageDiffusionPipeline,
    )
    from tempest_agents.genai.image import ImageGenerator as ImageGenerator
    from tempest_agents.genai.image import ImagePipelineOutput as ImagePipelineOutput
    from tempest_agents.genai.image import ImageSource as ImageSource
    from tempest_agents.genai.image_models import (
        IMAGE_MODEL_PROFILES as IMAGE_MODEL_PROFILES,
    )
    from tempest_agents.genai.image_models import (
        IMAGE_VRAM_OVERHEAD_MULTIPLIER as IMAGE_VRAM_OVERHEAD_MULTIPLIER,
    )
    from tempest_agents.genai.image_models import (
        ImageLicenseKindEnum as ImageLicenseKindEnum,
    )
    from tempest_agents.genai.image_models import ImageModelProfile as ImageModelProfile
    from tempest_agents.genai.image_models import (
        ImageModelRecommendation as ImageModelRecommendation,
    )
    from tempest_agents.genai.image_models import ImageUsageEnum as ImageUsageEnum
    from tempest_agents.genai.image_models import (
        ResolvedOffloadMode as ResolvedOffloadMode,
    )
    from tempest_agents.genai.image_models import (
        get_image_model_profile as get_image_model_profile,
    )
    from tempest_agents.genai.image_models import list_image_models as list_image_models
    from tempest_agents.genai.image_models import (
        recommend_image_model as recommend_image_model,
    )
    from tempest_agents.genai.image_models import (
        resolve_cpu_offload_mode as resolve_cpu_offload_mode,
    )
    from tempest_agents.genai.image_models import (
        should_use_cpu_offload as should_use_cpu_offload,
    )
    from tempest_agents.genai.inventory import LoadedModel as LoadedModel
    from tempest_agents.genai.inventory import ModelRuntimeReport as ModelRuntimeReport
    from tempest_agents.genai.inventory import describe_model as describe_model
    from tempest_agents.genai.inventory import runtime_report as runtime_report
    from tempest_agents.genai.metrics import GenAIMetrics as GenAIMetrics
    from tempest_agents.genai.moderation import (
        ClassifierModerator as ClassifierModerator,
    )
    from tempest_agents.genai.moderation import ModerationBackend as ModerationBackend
    from tempest_agents.genai.moderation import ModerationResult as ModerationResult
    from tempest_agents.genai.moderation import RuleModerator as RuleModerator
    from tempest_agents.genai.music_generation import MusicGenerator as MusicGenerator
    from tempest_agents.genai.ollama import DEFAULT_OLLAMA_URL as DEFAULT_OLLAMA_URL
    from tempest_agents.genai.ollama import (
        OllamaContextExceededError as OllamaContextExceededError,
    )
    from tempest_agents.genai.ollama import OllamaEmbedder as OllamaEmbedder
    from tempest_agents.genai.ollama import OllamaError as OllamaError
    from tempest_agents.genai.ollama import (
        OllamaFormatIgnoredError as OllamaFormatIgnoredError,
    )
    from tempest_agents.genai.ollama import OllamaGenerator as OllamaGenerator
    from tempest_agents.genai.ollama import (
        OllamaThinkingUnsupportedError as OllamaThinkingUnsupportedError,
    )
    from tempest_agents.genai.ollama import ThinkLevel as ThinkLevel
    from tempest_agents.genai.ollama_speech import OllamaSpeech as OllamaSpeech
    from tempest_agents.genai.ollama_speech import (
        PrimedSpeechStream as PrimedSpeechStream,
    )
    from tempest_agents.genai.ollama_speech import SpeechFormat as SpeechFormat
    from tempest_agents.genai.onnx_embed import OnnxEmbedder as OnnxEmbedder
    from tempest_agents.genai.openai_compat import (
        DEFAULT_DEEPSEEK_MODEL as DEFAULT_DEEPSEEK_MODEL,
    )
    from tempest_agents.genai.openai_compat import (
        DEFAULT_DEEPSEEK_URL as DEFAULT_DEEPSEEK_URL,
    )
    from tempest_agents.genai.openai_compat import (
        DEFAULT_OPENAI_URL as DEFAULT_OPENAI_URL,
    )
    from tempest_agents.genai.openai_compat import (
        OPENAI_FINISH_REASONS as OPENAI_FINISH_REASONS,
    )
    from tempest_agents.genai.openai_compat import (
        OpenAICompatEmbedder as OpenAICompatEmbedder,
    )
    from tempest_agents.genai.openai_compat import (
        OpenAICompatGenerator as OpenAICompatGenerator,
    )
    from tempest_agents.genai.openai_compat import (
        StructuredOutputMode as StructuredOutputMode,
    )
    from tempest_agents.genai.openai_compat_speech import (
        DEFAULT_SPEECH_MODEL as DEFAULT_SPEECH_MODEL,
    )
    from tempest_agents.genai.openai_compat_speech import (
        SPEECH_RESPONSE_FORMAT as SPEECH_RESPONSE_FORMAT,
    )
    from tempest_agents.genai.openai_compat_speech import STREAM_FORMAT as STREAM_FORMAT
    from tempest_agents.genai.openai_compat_speech import (
        STREAM_RESPONSE_FORMAT as STREAM_RESPONSE_FORMAT,
    )
    from tempest_agents.genai.openai_compat_speech import (
        TRANSCRIPTION_RESPONSE_FORMAT as TRANSCRIPTION_RESPONSE_FORMAT,
    )
    from tempest_agents.genai.openai_compat_speech import (
        OpenAICompatSpeech as OpenAICompatSpeech,
    )
    from tempest_agents.genai.openai_compat_speech import (
        SpeechHealthResult as SpeechHealthResult,
    )
    from tempest_agents.genai.pipeline import AIChatPipeline as AIChatPipeline
    from tempest_agents.genai.pipeline import AIChatResult as AIChatResult
    from tempest_agents.genai.pipeline import StreamModeration as StreamModeration
    from tempest_agents.genai.pipeline import Tool as Tool
    from tempest_agents.genai.providers import (
        DEFAULT_GOOGLE_OPENAI_URL as DEFAULT_GOOGLE_OPENAI_URL,
    )
    from tempest_agents.genai.providers import DOCUMENT_PROVIDERS as DOCUMENT_PROVIDERS
    from tempest_agents.genai.providers import (
        GOOGLE_EFFORT_VALUES as GOOGLE_EFFORT_VALUES,
    )
    from tempest_agents.genai.providers import HOSTED_PROVIDERS as HOSTED_PROVIDERS
    from tempest_agents.genai.providers import MODEL_PREFIXES as MODEL_PREFIXES
    from tempest_agents.genai.providers import (
        OPENAI_MAX_TOKENS_FIELD as OPENAI_MAX_TOKENS_FIELD,
    )
    from tempest_agents.genai.providers import HostedProvider as HostedProvider
    from tempest_agents.genai.providers import hosted_generator as hosted_generator
    from tempest_agents.genai.providers import resolve_provider as resolve_provider
    from tempest_agents.genai.providers import supports_documents as supports_documents
    from tempest_agents.genai.recommendations import (
        ENERGY_BENCH_16GB_FREE_BYTES as ENERGY_BENCH_16GB_FREE_BYTES,
    )
    from tempest_agents.genai.recommendations import (
        ENERGY_BENCH_16GB_TOTAL_BYTES as ENERGY_BENCH_16GB_TOTAL_BYTES,
    )
    from tempest_agents.genai.recommendations import (
        ENERGY_BENCH_CPU_FALLBACK as ENERGY_BENCH_CPU_FALLBACK,
    )
    from tempest_agents.genai.recommendations import (
        ENERGY_BENCH_OLLAMA_16GB_ACCURATE as ENERGY_BENCH_OLLAMA_16GB_ACCURATE,
    )
    from tempest_agents.genai.recommendations import (
        ENERGY_BENCH_OLLAMA_16GB_BALANCED as ENERGY_BENCH_OLLAMA_16GB_BALANCED,
    )
    from tempest_agents.genai.recommendations import (
        ENERGY_BENCH_RAG_EMBEDDERS as ENERGY_BENCH_RAG_EMBEDDERS,
    )
    from tempest_agents.genai.recommendations import (
        ENERGY_BENCH_SOURCE as ENERGY_BENCH_SOURCE,
    )
    from tempest_agents.genai.recommendations import (
        ENERGY_BENCH_TRANSFORMERS_16GB as ENERGY_BENCH_TRANSFORMERS_16GB,
    )
    from tempest_agents.genai.recommendations import MODEL_BACKENDS as MODEL_BACKENDS
    from tempest_agents.genai.recommendations import ModelBackend as ModelBackend
    from tempest_agents.genai.recommendations import (
        ModelRecommendation as ModelRecommendation,
    )
    from tempest_agents.genai.recommendations import ServingHints as ServingHints
    from tempest_agents.genai.recommendations import TaskEnum as TaskEnum
    from tempest_agents.genai.recommendations import recommend_model as recommend_model
    from tempest_agents.genai.registry import ModelRegistry as ModelRegistry
    from tempest_agents.genai.schemas import (
        AudioGenerationConfig as AudioGenerationConfig,
    )
    from tempest_agents.genai.schemas import CapacityReport as CapacityReport
    from tempest_agents.genai.schemas import GenAIRequestLimits as GenAIRequestLimits
    from tempest_agents.genai.schemas import GeneratedAudio as GeneratedAudio
    from tempest_agents.genai.schemas import GeneratedImage as GeneratedImage
    from tempest_agents.genai.schemas import GeneratedVideo as GeneratedVideo
    from tempest_agents.genai.schemas import GenerationConfig as GenerationConfig
    from tempest_agents.genai.schemas import GPUInfo as GPUInfo
    from tempest_agents.genai.schemas import HardwareInfo as HardwareInfo
    from tempest_agents.genai.schemas import (
        ImageGenerationConfig as ImageGenerationConfig,
    )
    from tempest_agents.genai.schemas import ModelDtypeEnum as ModelDtypeEnum
    from tempest_agents.genai.schemas import (
        VideoGenerationConfig as VideoGenerationConfig,
    )
    from tempest_agents.genai.structured import (
        PrefixAllowedTokensFn as PrefixAllowedTokensFn,
    )
    from tempest_agents.genai.structured import (
        StructuredFormatError as StructuredFormatError,
    )
    from tempest_agents.genai.structured import (
        StructuredTokenizer as StructuredTokenizer,
    )
    from tempest_agents.genai.structured import TokenIdSequence as TokenIdSequence
    from tempest_agents.genai.structured import (
        build_prefix_allowed_tokens_fn as build_prefix_allowed_tokens_fn,
    )
    from tempest_agents.genai.structured import extract_json_list as extract_json_list
    from tempest_agents.genai.structured import (
        extract_json_object as extract_json_object,
    )
    from tempest_agents.genai.structured import (
        generate_structured_list as generate_structured_list,
    )
    from tempest_agents.genai.structured import parse_structured as parse_structured
    from tempest_agents.genai.structured import (
        parse_structured_list as parse_structured_list,
    )
    from tempest_agents.genai.text import ChatStreamingBackend as ChatStreamingBackend
    from tempest_agents.genai.text import (
        GenerationStoppedError as GenerationStoppedError,
    )
    from tempest_agents.genai.text import StructuredTextBackend as StructuredTextBackend
    from tempest_agents.genai.text import TextBackend as TextBackend
    from tempest_agents.genai.text import TextGenerator as TextGenerator
    from tempest_agents.genai.text import auto_dtype_name as auto_dtype_name
    from tempest_agents.genai.text import resolve_device as resolve_device
    from tempest_agents.genai.tokens import TokenEncoder as TokenEncoder
    from tempest_agents.genai.tokens import TokenUsage as TokenUsage
    from tempest_agents.genai.tokens import count_message_tokens as count_message_tokens
    from tempest_agents.genai.tokens import count_tokens as count_tokens
    from tempest_agents.genai.tokens import truncate_messages as truncate_messages
    from tempest_agents.genai.tool_streaming import ChatStreamEvent as ChatStreamEvent
    from tempest_agents.genai.tool_streaming import StreamTextDelta as StreamTextDelta
    from tempest_agents.genai.tool_streaming import StreamToolCalls as StreamToolCalls
    from tempest_agents.genai.tool_streaming import (
        ToolStreamingBackend as ToolStreamingBackend,
    )
    from tempest_agents.genai.tracing import genai_span as genai_span
    from tempest_agents.genai.video import (
        VideoDiffusionPipeline as VideoDiffusionPipeline,
    )
    from tempest_agents.genai.video import VideoGenerator as VideoGenerator
    from tempest_agents.genai.video import VideoPipelineOutput as VideoPipelineOutput
    from tempest_agents.genai.video_models import (
        VIDEO_MODEL_PROFILES as VIDEO_MODEL_PROFILES,
    )
    from tempest_agents.genai.video_models import (
        VIDEO_VRAM_OVERHEAD_MULTIPLIER as VIDEO_VRAM_OVERHEAD_MULTIPLIER,
    )
    from tempest_agents.genai.video_models import (
        VideoLicenseKindEnum as VideoLicenseKindEnum,
    )
    from tempest_agents.genai.video_models import VideoModelProfile as VideoModelProfile
    from tempest_agents.genai.video_models import (
        VideoModelRecommendation as VideoModelRecommendation,
    )
    from tempest_agents.genai.video_models import VideoUsageEnum as VideoUsageEnum
    from tempest_agents.genai.video_models import (
        get_video_model_profile as get_video_model_profile,
    )
    from tempest_agents.genai.video_models import list_video_models as list_video_models
    from tempest_agents.genai.video_models import (
        recommend_video_model as recommend_video_model,
    )
    from tempest_agents.genai.video_models import (
        resolve_video_cpu_offload_mode as resolve_video_cpu_offload_mode,
    )
    from tempest_agents.genai.video_models import (
        should_use_video_cpu_offload as should_use_video_cpu_offload,
    )
    from tempest_agents.genai.vision_text import (
        VisionTextGenerator as VisionTextGenerator,
    )

_LAZY_ATTRIBUTES: dict[str, str] = {
    "AIChatPipeline": "tempest_agents.genai.pipeline",
    "AIChatResult": "tempest_agents.genai.pipeline",
    "ANTHROPIC_STOP_REASONS": "tempest_agents.genai.anthropic",
    "ANTHROPIC_VERSION": "tempest_agents.genai.anthropic",
    "AnthropicGenerator": "tempest_agents.genai.anthropic",
    "AsyncEmbeddingCache": "tempest_agents.genai.embeddings",
    "AsyncGenerationCache": "tempest_agents.genai.generation_cache",
    "AudioDiffusionPipeline": "tempest_agents.genai.audio_generation",
    "AudioGenerationConfig": "tempest_agents.genai.schemas",
    "AudioGenerator": "tempest_agents.genai.audio_generation",
    "AudioPipelineOutput": "tempest_agents.genai.audio_generation",
    "auto_dtype_name": "tempest_agents.genai.text",
    "BatchScheduler": "tempest_agents.genai.batching",
    "BoundingBox": "tempest_agents.genai.grounding",
    "BoxFormat": "tempest_agents.genai.grounding",
    "build_prefix_allowed_tokens_fn": "tempest_agents.genai.structured",
    "build_structured_completion": "tempest_agents.genai.completion",
    "bytes_per_param": "tempest_agents.genai.hardware",
    "cache_size_bytes": "tempest_agents.genai.hub",
    "cached_generate": "tempest_agents.genai.generation_cache",
    "CachedModel": "tempest_agents.genai.hub",
    "CachedRevision": "tempest_agents.genai.hub",
    "can_run": "tempest_agents.genai.hardware",
    "CapacityReport": "tempest_agents.genai.schemas",
    "ChatStreamEvent": "tempest_agents.genai.tool_streaming",
    "ChatStreamingBackend": "tempest_agents.genai.text",
    "ClassifierModerator": "tempest_agents.genai.moderation",
    "choose_threshold": "tempest_agents.genai.calibration",
    "AgyCLIGenerator": "tempest_agents.genai.cli",
    "build_cli_env": "tempest_agents.genai.cli",
    "CLI_BINARY_NOT_FOUND": "tempest_agents.genai.cli",
    "cli_error_reply": "tempest_agents.genai.cli_testing",
    "CLI_EXIT_ERROR": "tempest_agents.genai.cli",
    "cli_generator": "tempest_agents.genai.cli",
    "CLI_INVALID_INPUT": "tempest_agents.genai.cli",
    "cli_json_reply": "tempest_agents.genai.cli_testing",
    "CLI_MALFORMED_OUTPUT": "tempest_agents.genai.cli",
    "CLI_NOT_AUTHENTICATED": "tempest_agents.genai.cli",
    "CLI_PROVIDERS": "tempest_agents.genai.cli",
    "CLI_RATE_LIMITED": "tempest_agents.genai.cli",
    "CLI_TIMEOUT": "tempest_agents.genai.cli",
    "cli_timeout_reply": "tempest_agents.genai.cli_testing",
    "CLIGenerator": "tempest_agents.genai.cli",
    "CLIProcessResult": "tempest_agents.genai.cli",
    "CLIProvider": "tempest_agents.genai.cli",
    "CLIRunner": "tempest_agents.genai.cli",
    "ClaudeCLIGenerator": "tempest_agents.genai.cli",
    "DEFAULT_CLI_ENV_ALLOWLIST": "tempest_agents.genai.cli",
    "DEFAULT_CLI_MAX_OUTPUT_BYTES": "tempest_agents.genai.cli",
    "DEFAULT_CLI_TIMEOUT": "tempest_agents.genai.cli",
    "fake_which": "tempest_agents.genai.cli_testing",
    "FakeCLIRunner": "tempest_agents.genai.cli_testing",
    "format_cli_messages": "tempest_agents.genai.cli",
    "RecordedCLICall": "tempest_agents.genai.cli_testing",
    "resolve_cli_binary": "tempest_agents.genai.cli",
    "SubprocessCLIRunner": "tempest_agents.genai.cli",
    "cosine_similarity": "tempest_agents.genai.embeddings",
    "count_message_tokens": "tempest_agents.genai.tokens",
    "count_tokens": "tempest_agents.genai.tokens",
    "DEFAULT_ANTHROPIC_MAX_TOKENS": "tempest_agents.genai.anthropic",
    "DEFAULT_ANTHROPIC_MODEL": "tempest_agents.genai.anthropic",
    "DEFAULT_ANTHROPIC_URL": "tempest_agents.genai.anthropic",
    "DEFAULT_DEEPSEEK_MODEL": "tempest_agents.genai.openai_compat",
    "DEFAULT_DEEPSEEK_URL": "tempest_agents.genai.openai_compat",
    "DEFAULT_DESKTOP_VRAM_MARGIN_BYTES": "tempest_agents.genai.hardware",
    "DEFAULT_DOCUMENT_FILENAME": "tempest_agents.genai.completion",
    "DEFAULT_GOOGLE_OPENAI_URL": "tempest_agents.genai.providers",
    "DEFAULT_OLLAMA_URL": "tempest_agents.genai.ollama",
    "DEFAULT_OPENAI_URL": "tempest_agents.genai.openai_compat",
    "DEFAULT_SPEECH_MODEL": "tempest_agents.genai.openai_compat_speech",
    "describe_model": "tempest_agents.genai.inventory",
    "DOCUMENT_MEDIA_TYPES": "tempest_agents.genai.completion",
    "document_part": "tempest_agents.genai.completion",
    "DOCUMENT_PROVIDERS": "tempest_agents.genai.providers",
    "download_model": "tempest_agents.genai.hub",
    "Effort": "tempest_agents.genai.completion",
    "Embedder": "tempest_agents.genai.embeddings",
    "EmbeddingCache": "tempest_agents.genai.embeddings",
    "EmbeddingModelEnum": "tempest_agents.genai.catalog",
    "EmbeddingPrefixes": "tempest_agents.genai.embedding_prefixes",
    "ENERGY_BENCH_16GB_FREE_BYTES": "tempest_agents.genai.recommendations",
    "ENERGY_BENCH_16GB_TOTAL_BYTES": "tempest_agents.genai.recommendations",
    "ENERGY_BENCH_CPU_FALLBACK": "tempest_agents.genai.recommendations",
    "ENERGY_BENCH_OLLAMA_16GB_ACCURATE": "tempest_agents.genai.recommendations",
    "ENERGY_BENCH_OLLAMA_16GB_BALANCED": "tempest_agents.genai.recommendations",
    "ENERGY_BENCH_RAG_EMBEDDERS": "tempest_agents.genai.recommendations",
    "ENERGY_BENCH_SOURCE": "tempest_agents.genai.recommendations",
    "ENERGY_BENCH_TRANSFORMERS_16GB": "tempest_agents.genai.recommendations",
    "estimate_model_bytes": "tempest_agents.genai.hardware",
    "extract_json_list": "tempest_agents.genai.structured",
    "extract_json_object": "tempest_agents.genai.structured",
    "fetch_num_params": "tempest_agents.genai.hardware",
    "genai_span": "tempest_agents.genai.tracing",
    "GenAIMetrics": "tempest_agents.genai.metrics",
    "GenAIRequestLimits": "tempest_agents.genai.schemas",
    "generate_structured_list": "tempest_agents.genai.structured",
    "GeneratedAudio": "tempest_agents.genai.schemas",
    "GeneratedImage": "tempest_agents.genai.schemas",
    "GeneratedVideo": "tempest_agents.genai.schemas",
    "GenerationCache": "tempest_agents.genai.generation_cache",
    "GenerationConfig": "tempest_agents.genai.schemas",
    "GenerationStoppedError": "tempest_agents.genai.text",
    "GOOGLE_EFFORT_VALUES": "tempest_agents.genai.providers",
    "GPUInfo": "tempest_agents.genai.schemas",
    "GroundingFormatError": "tempest_agents.genai.grounding",
    "GroundingResult": "tempest_agents.genai.grounding",
    "HardwareInfo": "tempest_agents.genai.schemas",
    "hosted_generator": "tempest_agents.genai.providers",
    "HOSTED_PROVIDERS": "tempest_agents.genai.providers",
    "HostedAPIError": "tempest_agents.genai.hosted",
    "HostedAuthenticationError": "tempest_agents.genai.hosted",
    "HostedProvider": "tempest_agents.genai.providers",
    "HostedRateLimitError": "tempest_agents.genai.hosted",
    "HostedServerError": "tempest_agents.genai.hosted",
    "CPU_OFFLOAD_MODES": "tempest_agents.genai.image",
    "CpuOffloadMode": "tempest_agents.genai.image",
    "get_image_model_profile": "tempest_agents.genai.image_models",
    "get_video_model_profile": "tempest_agents.genai.video_models",
    "IMAGE_MODEL_PROFILES": "tempest_agents.genai.image_models",
    "IMAGE_VRAM_OVERHEAD_MULTIPLIER": "tempest_agents.genai.image_models",
    "image_part": "tempest_agents.genai.completion",
    "ImageDiffusionPipeline": "tempest_agents.genai.image",
    "ImageGenerationConfig": "tempest_agents.genai.schemas",
    "ImageGenerator": "tempest_agents.genai.image",
    "ImageLicenseKindEnum": "tempest_agents.genai.image_models",
    "ImageModelEnum": "tempest_agents.genai.catalog",
    "ImageModelProfile": "tempest_agents.genai.image_models",
    "ImageModelRecommendation": "tempest_agents.genai.image_models",
    "ImagePipelineOutput": "tempest_agents.genai.image",
    "ImageSource": "tempest_agents.genai.image",
    "ImageUsageEnum": "tempest_agents.genai.image_models",
    "list_image_models": "tempest_agents.genai.image_models",
    "list_video_models": "tempest_agents.genai.video_models",
    "InMemoryEmbeddingCache": "tempest_agents.genai.embeddings",
    "InMemoryGenerationCache": "tempest_agents.genai.generation_cache",
    "is_deterministic": "tempest_agents.genai.generation_cache",
    "is_document_part": "tempest_agents.genai.completion",
    "list_cached_models": "tempest_agents.genai.hub",
    "LoadedModel": "tempest_agents.genai.inventory",
    "LOCATE_ANYTHING_BOXES": "tempest_agents.genai.grounding",
    "make_generation_key": "tempest_agents.genai.generation_cache",
    "model_disk_bytes": "tempest_agents.genai.hub",
    "MODEL_BACKENDS": "tempest_agents.genai.recommendations",
    "MODEL_PREFIXES": "tempest_agents.genai.providers",
    "ModelBackend": "tempest_agents.genai.recommendations",
    "ModelDtypeEnum": "tempest_agents.genai.schemas",
    "ModelRecommendation": "tempest_agents.genai.recommendations",
    "ModelRef": "tempest_agents.genai.hub",
    "ModelRegistry": "tempest_agents.genai.registry",
    "ModelRuntimeReport": "tempest_agents.genai.inventory",
    "ModelSnapshot": "tempest_agents.genai.hub",
    "ModerationBackend": "tempest_agents.genai.moderation",
    "ModerationResult": "tempest_agents.genai.moderation",
    "MULTILINGUAL_E5_PREFIXES": "tempest_agents.genai.embedding_prefixes",
    "MusicGenerator": "tempest_agents.genai.music_generation",
    "NOMIC_EMBED_TEXT_PREFIXES": "tempest_agents.genai.embedding_prefixes",
    "OllamaContextExceededError": "tempest_agents.genai.ollama",
    "OllamaEmbedder": "tempest_agents.genai.ollama",
    "OllamaError": "tempest_agents.genai.ollama",
    "OllamaFormatIgnoredError": "tempest_agents.genai.ollama",
    "OllamaGenerator": "tempest_agents.genai.ollama",
    "OllamaSpeech": "tempest_agents.genai.ollama_speech",
    "parse_boxes": "tempest_agents.genai.grounding",
    "PrimedSpeechStream": "tempest_agents.genai.ollama_speech",
    "OllamaThinkingUnsupportedError": "tempest_agents.genai.ollama",
    "OnnxEmbedder": "tempest_agents.genai.onnx_embed",
    "OPENAI_FINISH_REASONS": "tempest_agents.genai.openai_compat",
    "OPENAI_MAX_TOKENS_FIELD": "tempest_agents.genai.providers",
    "OpenAICompatEmbedder": "tempest_agents.genai.openai_compat",
    "OpenAICompatGenerator": "tempest_agents.genai.openai_compat",
    "OpenAICompatSpeech": "tempest_agents.genai.openai_compat_speech",
    "parse_structured": "tempest_agents.genai.structured",
    "parse_structured_list": "tempest_agents.genai.structured",
    "PDF_MEDIA_TYPE": "tempest_agents.genai.completion",
    "PrefixAllowedTokensFn": "tempest_agents.genai.structured",
    "probe_hardware": "tempest_agents.genai.hardware",
    "QWEN2_VL_BOXES": "tempest_agents.genai.grounding",
    "recommend": "tempest_agents.genai.hardware",
    "recommend_image_model": "tempest_agents.genai.image_models",
    "recommend_model": "tempest_agents.genai.recommendations",
    "recommend_video_model": "tempest_agents.genai.video_models",
    "should_use_cpu_offload": "tempest_agents.genai.image_models",
    "should_use_video_cpu_offload": "tempest_agents.genai.video_models",
    "RedisEmbeddingCache": "tempest_agents.genai.embeddings",
    "RedisGenerationCache": "tempest_agents.genai.generation_cache",
    "remove_cached_model": "tempest_agents.genai.hub",
    "RerankerModelEnum": "tempest_agents.genai.catalog",
    "resolve_cpu_offload_mode": "tempest_agents.genai.image_models",
    "resolve_video_cpu_offload_mode": "tempest_agents.genai.video_models",
    "ResolvedOffloadMode": "tempest_agents.genai.image_models",
    "resolve_device": "tempest_agents.genai.text",
    "resolve_provider": "tempest_agents.genai.providers",
    "resolve_revision": "tempest_agents.genai.hub",
    "RuleModerator": "tempest_agents.genai.moderation",
    "runtime_report": "tempest_agents.genai.inventory",
    "ServingHints": "tempest_agents.genai.recommendations",
    "SPEECH_RESPONSE_FORMAT": "tempest_agents.genai.openai_compat_speech",
    "SpeechHealthResult": "tempest_agents.genai.openai_compat_speech",
    "SpeechFormat": "tempest_agents.genai.ollama_speech",
    "SpeechToTextModelEnum": "tempest_agents.genai.catalog",
    "StopReason": "tempest_agents.genai.completion",
    "STREAM_FORMAT": "tempest_agents.genai.openai_compat_speech",
    "STREAM_RESPONSE_FORMAT": "tempest_agents.genai.openai_compat_speech",
    "StreamModeration": "tempest_agents.genai.pipeline",
    "StreamTextDelta": "tempest_agents.genai.tool_streaming",
    "StreamToolCalls": "tempest_agents.genai.tool_streaming",
    "StructuredCompletion": "tempest_agents.genai.completion",
    "StructuredCompletionBackend": "tempest_agents.genai.completion",
    "StructuredFormatError": "tempest_agents.genai.structured",
    "StructuredOutputMode": "tempest_agents.genai.openai_compat",
    "StructuredTextBackend": "tempest_agents.genai.text",
    "StructuredTokenizer": "tempest_agents.genai.structured",
    "supports_documents": "tempest_agents.genai.providers",
    "SupportsAudioGeneration": "tempest_agents.genai.audio_generation",
    "SupportsVisionChat": "tempest_agents.genai.grounding",
    "TaskEnum": "tempest_agents.genai.recommendations",
    "TextBackend": "tempest_agents.genai.text",
    "TextGenerator": "tempest_agents.genai.text",
    "TextModelEnum": "tempest_agents.genai.catalog",
    "TextToSpeechModelEnum": "tempest_agents.genai.catalog",
    "ThinkLevel": "tempest_agents.genai.ollama",
    "to_anthropic_document": "tempest_agents.genai.anthropic",
    "to_anthropic_image": "tempest_agents.genai.anthropic",
    "ThresholdChoice": "tempest_agents.genai.calibration",
    "TokenEncoder": "tempest_agents.genai.tokens",
    "TokenIdSequence": "tempest_agents.genai.structured",
    "TokenUsage": "tempest_agents.genai.tokens",
    "Tool": "tempest_agents.genai.pipeline",
    "ToolStreamingBackend": "tempest_agents.genai.tool_streaming",
    "TRANSCRIPTION_RESPONSE_FORMAT": "tempest_agents.genai.openai_compat_speech",
    "truncate_messages": "tempest_agents.genai.tokens",
    "VIDEO_MODEL_PROFILES": "tempest_agents.genai.video_models",
    "VIDEO_VRAM_OVERHEAD_MULTIPLIER": "tempest_agents.genai.video_models",
    "VideoDiffusionPipeline": "tempest_agents.genai.video",
    "VideoGenerationConfig": "tempest_agents.genai.schemas",
    "VideoGenerator": "tempest_agents.genai.video",
    "VideoLicenseKindEnum": "tempest_agents.genai.video_models",
    "VideoModelEnum": "tempest_agents.genai.catalog",
    "VideoModelProfile": "tempest_agents.genai.video_models",
    "VideoModelRecommendation": "tempest_agents.genai.video_models",
    "VideoPipelineOutput": "tempest_agents.genai.video",
    "VideoUsageEnum": "tempest_agents.genai.video_models",
    "VisionLocator": "tempest_agents.genai.grounding",
    "VisionModelEnum": "tempest_agents.genai.catalog",
    "VisionTextGenerator": "tempest_agents.genai.vision_text",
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
    "ANTHROPIC_STOP_REASONS",
    "ANTHROPIC_VERSION",
    "CLI_BINARY_NOT_FOUND",
    "CLI_EXIT_ERROR",
    "CLI_INVALID_INPUT",
    "CLI_MALFORMED_OUTPUT",
    "CLI_NOT_AUTHENTICATED",
    "CLI_PROVIDERS",
    "CLI_RATE_LIMITED",
    "CLI_TIMEOUT",
    "CPU_OFFLOAD_MODES",
    "DEFAULT_ANTHROPIC_MAX_TOKENS",
    "DEFAULT_ANTHROPIC_MODEL",
    "DEFAULT_ANTHROPIC_URL",
    "DEFAULT_CLI_ENV_ALLOWLIST",
    "DEFAULT_CLI_MAX_OUTPUT_BYTES",
    "DEFAULT_CLI_TIMEOUT",
    "DEFAULT_DEEPSEEK_MODEL",
    "DEFAULT_DEEPSEEK_URL",
    "DEFAULT_DESKTOP_VRAM_MARGIN_BYTES",
    "DEFAULT_DOCUMENT_FILENAME",
    "DEFAULT_GOOGLE_OPENAI_URL",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_OPENAI_URL",
    "DEFAULT_SPEECH_MODEL",
    "DOCUMENT_MEDIA_TYPES",
    "DOCUMENT_PROVIDERS",
    "ENERGY_BENCH_16GB_FREE_BYTES",
    "ENERGY_BENCH_16GB_TOTAL_BYTES",
    "ENERGY_BENCH_CPU_FALLBACK",
    "ENERGY_BENCH_OLLAMA_16GB_ACCURATE",
    "ENERGY_BENCH_OLLAMA_16GB_BALANCED",
    "ENERGY_BENCH_RAG_EMBEDDERS",
    "ENERGY_BENCH_SOURCE",
    "ENERGY_BENCH_TRANSFORMERS_16GB",
    "GOOGLE_EFFORT_VALUES",
    "HOSTED_PROVIDERS",
    "IMAGE_MODEL_PROFILES",
    "IMAGE_VRAM_OVERHEAD_MULTIPLIER",
    "LOCATE_ANYTHING_BOXES",
    "MODEL_BACKENDS",
    "MODEL_PREFIXES",
    "MULTILINGUAL_E5_PREFIXES",
    "NOMIC_EMBED_TEXT_PREFIXES",
    "OPENAI_FINISH_REASONS",
    "OPENAI_MAX_TOKENS_FIELD",
    "PDF_MEDIA_TYPE",
    "QWEN2_VL_BOXES",
    "SPEECH_RESPONSE_FORMAT",
    "STREAM_FORMAT",
    "STREAM_RESPONSE_FORMAT",
    "TRANSCRIPTION_RESPONSE_FORMAT",
    "VIDEO_MODEL_PROFILES",
    "VIDEO_VRAM_OVERHEAD_MULTIPLIER",
    "AIChatPipeline",
    "AIChatResult",
    "AgyCLIGenerator",
    "AnthropicGenerator",
    "AsyncEmbeddingCache",
    "AsyncGenerationCache",
    "AudioDiffusionPipeline",
    "AudioGenerationConfig",
    "AudioGenerator",
    "AudioPipelineOutput",
    "BatchScheduler",
    "BoundingBox",
    "BoxFormat",
    "CLIGenerator",
    "CLIProcessResult",
    "CLIProvider",
    "CLIRunner",
    "CachedModel",
    "CachedRevision",
    "CapacityReport",
    "ChatStreamEvent",
    "ChatStreamingBackend",
    "ClassifierModerator",
    "ClaudeCLIGenerator",
    "CpuOffloadMode",
    "Effort",
    "Embedder",
    "EmbeddingCache",
    "EmbeddingModelEnum",
    "EmbeddingPrefixes",
    "FakeCLIRunner",
    "GPUInfo",
    "GenAIMetrics",
    "GenAIRequestLimits",
    "GeneratedAudio",
    "GeneratedImage",
    "GeneratedVideo",
    "GenerationCache",
    "GenerationConfig",
    "GenerationStoppedError",
    "GroundingFormatError",
    "GroundingResult",
    "HardwareInfo",
    "HostedAPIError",
    "HostedAuthenticationError",
    "HostedProvider",
    "HostedRateLimitError",
    "HostedServerError",
    "ImageDiffusionPipeline",
    "ImageGenerationConfig",
    "ImageGenerator",
    "ImageLicenseKindEnum",
    "ImageModelEnum",
    "ImageModelProfile",
    "ImageModelRecommendation",
    "ImagePipelineOutput",
    "ImageSource",
    "ImageUsageEnum",
    "InMemoryEmbeddingCache",
    "InMemoryGenerationCache",
    "LoadedModel",
    "ModelBackend",
    "ModelDtypeEnum",
    "ModelRecommendation",
    "ModelRef",
    "ModelRegistry",
    "ModelRuntimeReport",
    "ModelSnapshot",
    "ModerationBackend",
    "ModerationResult",
    "MusicGenerator",
    "OllamaContextExceededError",
    "OllamaEmbedder",
    "OllamaError",
    "OllamaFormatIgnoredError",
    "OllamaGenerator",
    "OllamaSpeech",
    "OllamaThinkingUnsupportedError",
    "OnnxEmbedder",
    "OpenAICompatEmbedder",
    "OpenAICompatGenerator",
    "OpenAICompatSpeech",
    "PrefixAllowedTokensFn",
    "PrimedSpeechStream",
    "RecordedCLICall",
    "RedisEmbeddingCache",
    "RedisGenerationCache",
    "RerankerModelEnum",
    "ResolvedOffloadMode",
    "RuleModerator",
    "ServingHints",
    "SpeechFormat",
    "SpeechHealthResult",
    "SpeechToTextModelEnum",
    "StopReason",
    "StreamModeration",
    "StreamTextDelta",
    "StreamToolCalls",
    "StructuredCompletion",
    "StructuredCompletionBackend",
    "StructuredFormatError",
    "StructuredOutputMode",
    "StructuredTextBackend",
    "StructuredTokenizer",
    "SubprocessCLIRunner",
    "SupportsAudioGeneration",
    "SupportsVisionChat",
    "TaskEnum",
    "TextBackend",
    "TextGenerator",
    "TextModelEnum",
    "TextToSpeechModelEnum",
    "ThinkLevel",
    "ThresholdChoice",
    "TokenEncoder",
    "TokenIdSequence",
    "TokenUsage",
    "Tool",
    "ToolStreamingBackend",
    "VideoDiffusionPipeline",
    "VideoGenerationConfig",
    "VideoGenerator",
    "VideoLicenseKindEnum",
    "VideoModelEnum",
    "VideoModelProfile",
    "VideoModelRecommendation",
    "VideoPipelineOutput",
    "VideoUsageEnum",
    "VisionLocator",
    "VisionModelEnum",
    "VisionTextGenerator",
    "auto_dtype_name",
    "build_cli_env",
    "build_prefix_allowed_tokens_fn",
    "build_structured_completion",
    "bytes_per_param",
    "cache_size_bytes",
    "cached_generate",
    "can_run",
    "choose_threshold",
    "cli_error_reply",
    "cli_generator",
    "cli_json_reply",
    "cli_timeout_reply",
    "cosine_similarity",
    "count_message_tokens",
    "count_tokens",
    "describe_model",
    "document_part",
    "download_model",
    "estimate_model_bytes",
    "extract_json_list",
    "extract_json_object",
    "fake_which",
    "fetch_num_params",
    "format_cli_messages",
    "genai_span",
    "generate_structured_list",
    "get_image_model_profile",
    "get_video_model_profile",
    "hosted_generator",
    "image_part",
    "is_deterministic",
    "is_document_part",
    "list_cached_models",
    "list_image_models",
    "list_video_models",
    "make_generation_key",
    "model_disk_bytes",
    "parse_boxes",
    "parse_structured",
    "parse_structured_list",
    "probe_hardware",
    "recommend",
    "recommend_image_model",
    "recommend_model",
    "recommend_video_model",
    "remove_cached_model",
    "resolve_cli_binary",
    "resolve_cpu_offload_mode",
    "resolve_device",
    "resolve_provider",
    "resolve_revision",
    "resolve_video_cpu_offload_mode",
    "runtime_report",
    "should_use_cpu_offload",
    "should_use_video_cpu_offload",
    "supports_documents",
    "to_anthropic_document",
    "to_anthropic_image",
    "truncate_messages",
]
