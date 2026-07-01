"""Copy this file to .ev.py and fill in local credentials."""

# Agent framework settings.
MOVIE_SQL_AGENT_FRAMEWORK = "crewai_v2"  # default; also accepts crewai/v1, cewai, or google_adk
MOVIE_SQL_CREW_V2_USE_KNOWLEDGE = "false"
GOOGLE_ADK_MODEL = "gemini-2.0-flash"

# LLM provider settings.
LLM_PROVIDER = "openrouter"
OPENROUTER_MODEL = "openai/gpt-oss-120b:free"
OPENROUTER_DEEPSEEK_MODEL = "deepseek/deepseek-chat-v3.1"
OPENROUTER_HUGGINGFACE_MODEL = "meta-llama/llama-3.3-70b-instruct"
OPENAI_MODEL = "gpt-4.1-mini"
ANTHROPIC_MODEL = "claude-opus-4-7"
DEEPSEEK_MODEL = "deepseek-chat"
HUGGINGFACE_MODEL = "meta-llama/Llama-3.1-8B-Instruct:novita"

OPENROUTER_API_KEY = ""
OPENAI_API_KEY = ""
ANTHROPIC_API_KEY = ""
DEEPSEEK_API_KEY = ""
HUGGINGFACE_API_KEY = ""
