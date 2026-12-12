"""Stable, machine-readable error codes returned in `error.code`.

These are part of the API contract with callers (nest-boilerplate uses the same
generic codes): never rename or reuse a code. Messages are English and may
change; clients should switch on codes. Module-specific codes are added here,
grouped by module, so the full list stays discoverable.
"""

from enum import StrEnum


class ErrorCode(StrEnum):
    # ── Generic (shared with nest-boilerplate) ───────────────────────────────
    INTERNAL_ERROR = "INTERNAL_ERROR"
    BAD_REQUEST = "BAD_REQUEST"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    UNAUTHORIZED = "UNAUTHORIZED"
    FORBIDDEN = "FORBIDDEN"
    NOT_FOUND = "NOT_FOUND"
    ROUTE_NOT_FOUND = "ROUTE_NOT_FOUND"
    METHOD_NOT_ALLOWED = "METHOD_NOT_ALLOWED"
    CONFLICT = "CONFLICT"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    UNSUPPORTED_MEDIA_TYPE = "UNSUPPORTED_MEDIA_TYPE"
    RATE_LIMITED = "RATE_LIMITED"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    TIMEOUT = "TIMEOUT"

    # ── Service-to-service auth ──────────────────────────────────────────────
    #: A `/v1` route called without a valid `X-Api-Key`.
    API_KEY_INVALID = "API_KEY_INVALID"

    # ── LLM (app.core.llm, shared by every module that calls a model) ───────
    #: The requested model alias is not in LLM_MODELS.
    LLM_MODEL_UNKNOWN = "LLM_MODEL_UNKNOWN"
    #: The provider is rate limiting or out of quota; retry later.
    LLM_RATE_LIMITED = "LLM_RATE_LIMITED"
    #: The provider is down, overloaded, unreachable or misconfigured.
    LLM_UNAVAILABLE = "LLM_UNAVAILABLE"
    #: The model did not answer within the configured timeout.
    LLM_TIMEOUT = "LLM_TIMEOUT"
    #: The conversation does not fit the model's context window.
    LLM_CONTEXT_TOO_LONG = "LLM_CONTEXT_TOO_LONG"
    #: The model's answer could not be validated (structured output).
    LLM_OUTPUT_INVALID = "LLM_OUTPUT_INVALID"
    # ── chat ─────────────────────────────────────────────────────────────────
    #: Empty conversation, last message not from the user, or an empty message.
    CHAT_CONVERSATION_INVALID = "CHAT_CONVERSATION_INVALID"
    #: Too many messages or characters (CHAT_MAX_MESSAGES / CHAT_MAX_INPUT_CHARS).
    CHAT_INPUT_TOO_LARGE = "CHAT_INPUT_TOO_LARGE"
    #: The model's structured answer broke a task rule (e.g. a label not offered).
    CHAT_TASK_OUTPUT_INVALID = "CHAT_TASK_OUTPUT_INVALID"
    # ── rag ──────────────────────────────────────────────────────────────────
    RAG_DOCUMENT_NOT_FOUND = "RAG_DOCUMENT_NOT_FOUND"
    #: Content over RAG_MAX_DOCUMENT_CHARS.
    RAG_DOCUMENT_TOO_LARGE = "RAG_DOCUMENT_TOO_LARGE"
    #: The embedding model returned vectors of another size than RAG_EMBEDDING_DIMENSIONS.
    RAG_EMBEDDING_MISMATCH = "RAG_EMBEDDING_MISMATCH"
    # ── inference ────────────────────────────────────────────────────────────
    #: The predictor's model is not loaded (missing, failed checksum or load).
    INFERENCE_MODEL_NOT_LOADED = "INFERENCE_MODEL_NOT_LOADED"
    #: A downloaded model file does not match the manifest SHA-256.
    INFERENCE_CHECKSUM_MISMATCH = "INFERENCE_CHECKSUM_MISMATCH"
    #: The model run exceeded INFERENCE_TIMEOUT_SECONDS.
    INFERENCE_TIMEOUT = "INFERENCE_TIMEOUT"
    #: Inputs do not fit the model (feature names, sequence length, ...).
    INFERENCE_INPUT_INVALID = "INFERENCE_INPUT_INVALID"
    #: The upload is not a readable image, or is too large.
    INFERENCE_IMAGE_INVALID = "INFERENCE_IMAGE_INVALID"
    # ── agents ───────────────────────────────────────────────────────────────
    AGENT_NOT_FOUND = "AGENT_NOT_FOUND"
    #: `state` is malformed, tampered with, from another agent, or too large.
    AGENT_STATE_INVALID = "AGENT_STATE_INVALID"
    #: A `context` key the agent requires (e.g. `namespace`) is missing.
    AGENT_CONTEXT_MISSING = "AGENT_CONTEXT_MISSING"
    #: `approvals` do not match the tool calls waiting for approval.
    AGENT_APPROVAL_INVALID = "AGENT_APPROVAL_INVALID"
    #: The run hit the agent's request / tool-call / token limits.
    AGENT_LIMIT_EXCEEDED = "AGENT_LIMIT_EXCEEDED"
    # generator:error-codes  # noqa: ERA001
