"""Multi-stream attention residuals using the LM Hub macro implementation."""
from lmhub.models.config import LMConfig


def config_overrides(config):
    result = {"residual": "msar"}
    if "msar_block_size_layers" in LMConfig.__dataclass_fields__:
        result["msar_block_size_layers"] = config.option("block_size_layers")
    return result


def check(config):
    if type(config.option("block_size_layers")) is not int or config.option("block_size_layers") < 1:
        raise ValueError("block_size_layers must be a positive integer")


from lmhub.methods import freeze_unused_shell as init
