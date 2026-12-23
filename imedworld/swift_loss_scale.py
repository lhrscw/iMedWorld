def custom_loss_scale():
    from swift.loss_scale.base import ConfigLossScale

    class IgnoreEmptyThinkAndLossScale(ConfigLossScale):
        is_binary = False
        loss_scale_config = "ignore_empty_think.json"

        def __init__(self, base_strategy="default"):
            super().__init__("default")

        def _inner_call(self, context, context_type, query, loss, loss_scale, is_last_round):
            new_context, weights = super()._inner_call(
                context, context_type, query, loss, loss_scale, is_last_round,
            )
            if loss_scale is None and isinstance(loss, (int, float)) and not isinstance(loss, bool):
                weights = [weight * float(loss) for weight in weights]
            return new_context, weights

    return IgnoreEmptyThinkAndLossScale


def register(loss_scale_map):
    loss_scale_map.setdefault("ignore_empty_think_and_lossscale", custom_loss_scale())
    return loss_scale_map


def main():
    from swift.loss_scale.mapping import loss_scale_map

    register(loss_scale_map)
    from swift.megatron import megatron_sft_main

    megatron_sft_main()


if __name__ == "__main__":
    main()
