"""Packing a voiceprint for storage and describing a match.

Pure functions over the vector: no model, no audio.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from tempest_agents.genai.audio import VoiceMatch, pack_embedding, unpack_embedding


class TestPacking:
    def test_round_trips(self) -> None:
        """A stored vector must read back identical."""
        vector = [0.5, -0.25, 1.0]
        assert unpack_embedding(pack_embedding(vector), 3) == vector

    def test_a_truncated_row_is_refused(self) -> None:
        """Comparing half a vector would produce a plausible number."""
        with pytest.raises(ValueError, match="expected"):
            unpack_embedding(pack_embedding([1.0, 2.0]), 3)

    def test_byte_order_is_explicit(self) -> None:
        """A profile written on one machine is read on another."""
        assert pack_embedding([1.0]) == b"\x00\x00\x80\x3f"


class TestVoiceMatch:
    def test_the_label_is_optional(self) -> None:
        """A profile without a label still describes a match."""
        match = VoiceMatch(profile_id=uuid4(), user_id=uuid4(), similarity=0.7)
        assert match.label is None
        assert match.model_dump()["similarity"] == 0.7
