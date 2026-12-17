# SPDX-License-Identifier: Apache-2.0
"""Entry-point module: importing it registers the `idemcore` model provider with Inspect."""
from inspect_ai.model import ModelAPI, modelapi


@modelapi(name="idemcore")
def idemcore() -> type[ModelAPI]:
    # imported lazily, as Inspect's own providers do, so that registration stays cheap
    from .provider import IdemcoreAPI

    return IdemcoreAPI
