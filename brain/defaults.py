"""Public defaults for the visual-language navigation stack."""

# The public entrypoint uses a provider-neutral OpenAI-compatible API.
# ``deepseek`` remains available as an explicit compatibility choice.
DEFAULT_VLM_BACKEND = 'api'
DEFAULT_PPO_POLICY = 'outputs/training/jetbot_ppo/jetbot_16g_v2_run01/exported/policy.pt'
