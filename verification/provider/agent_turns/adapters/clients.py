"""Official SDK clients pinned to the loopback provider without proxy discovery."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import anthropic
import openai
from google import genai
from google.genai import types

from ..ports import LiveContext


@contextmanager
def openai_client(context: LiveContext) -> Iterator[openai.OpenAI]:
    with (
        openai.DefaultHttpxClient(trust_env=False, timeout=context.timeout_s) as http,
        openai.OpenAI(
            base_url=context.urls["openai"] + "/v1",
            api_key=context.api_key,
            timeout=context.timeout_s,
            max_retries=0,
            http_client=http,
        ) as client,
    ):
        yield client


@contextmanager
def anthropic_client(context: LiveContext) -> Iterator[anthropic.Anthropic]:
    with (
        anthropic.DefaultHttpxClient(trust_env=False, timeout=context.timeout_s) as http,
        anthropic.Anthropic(
            base_url=context.urls["anthropic"],
            api_key=context.api_key,
            timeout=context.timeout_s,
            max_retries=0,
            http_client=http,
        ) as client,
    ):
        yield client


@contextmanager
def gemini_client(context: LiveContext) -> Iterator[genai.Client]:
    options = types.HttpOptions(
        base_url=context.urls["gemini"],
        api_version="v1beta",
        timeout=int(context.timeout_s * 1000),
        client_args={"trust_env": False},
    )
    with genai.Client(api_key=context.api_key, http_options=options) as client:
        yield client
