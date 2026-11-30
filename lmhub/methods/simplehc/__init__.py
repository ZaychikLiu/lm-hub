"""SimpleHC with shared sublayer gate inputs in the LM Hub residual shell."""


def config_overrides(config):
    return {"residual": "simple_hc", "hc_streams": config.option("streams"),
            "simplehc_group": config.option("group")}


def check(config):
    for key in ("streams", "group"):
        if type(config.option(key)) is not int or config.option(key) < 1:
            raise ValueError(f"{key} must be a positive integer")


from lmhub.methods import freeze_unused_shell as init
