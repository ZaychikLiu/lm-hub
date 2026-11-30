"""Opt-in method packages discovered from declarative method.json manifests."""


def freeze_unused_shell(model):
    """Exclude shell gates whose optional paths are absent from this method."""
    for name, parameter in model.named_parameters():
        if name.endswith("value_mix_logit") and model.config.residual != "value_residual":
            parameter.requires_grad_(False)
        if model.config.residual == "msar" and name.endswith("previous_bias"):
            parameter.requires_grad_(False)
