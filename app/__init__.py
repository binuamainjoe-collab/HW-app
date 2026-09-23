"""Handwriting Studio.

This module runs before anything imports transformers or huggingface_hub, which
matters for one setting: HF_HUB_OFFLINE is read into a module constant when
huggingface_hub is first imported, so setting it any later has no effect. When
the Eruku weights are already cached, going offline here turns a two-minute
stall of failing Hub HEAD requests into a 7-second local load.
"""
import os
import pathlib


def _hf_cache_has(repo_id):
    """Filesystem check only -- importing huggingface_hub here would be too late."""
    home = os.environ.get("HF_HOME")
    root = pathlib.Path(home) if home else pathlib.Path.home() / ".cache" / "huggingface"
    return (root / "hub" / ("models--" + repo_id.replace("/", "--"))).is_dir()


# Only a default: an explicit HF_HUB_OFFLINE (including "0") always wins, so a
# deliberate download still works.
if "HF_HUB_OFFLINE" not in os.environ and _hf_cache_has("blowing-up-groundhogs/eruku"):
    os.environ["HF_HUB_OFFLINE"] = "1"
