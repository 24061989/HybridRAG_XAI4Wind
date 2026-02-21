# Migration Guide: Abacus.AI to OpenAI

This document describes the migration from Abacus.AI API to OpenAI API in the NL2Cypher evaluation pipeline.

## Overview

The pipeline has been migrated from using Abacus.AI's LLM APIs to OpenAI's APIs. This migration maintains full backward compatibility in terms of functionality - the pipeline works exactly as before but with OpenAI instead of Abacus.AI.

## Key Changes

### 1. New LLM Client Wrapper

A new module `src/llm_client.py` was created to provide a clean wrapper around the OpenAI API:

```python
from src.llm_client import LLMClient

client = LLMClient()  # Uses OPENAI_API_KEY env var
response = client.chat_llm(
    messages=[{"role": "user", "content": "Hello"}],
    llm_name="gpt-4",
    temperature=0.0
)
print(response.content)
```

The `LLMClient` class provides:
- Automatic retry logic with exponential backoff
- Proper error handling for OpenAI-specific errors (rate limits, timeouts, etc.)
- A `chat_llm()` method that maintains compatibility with the previous API interface
- Support for all OpenAI chat models (gpt-4, gpt-4-turbo, gpt-4o, gpt-3.5-turbo)

### 2. Updated Environment Variables

**Before:**
```bash
export ABACUS_API_KEY="your_abacus_api_key"
```

**After:**
```bash
export OPENAI_API_KEY="your_openai_api_key"
```

### 3. Updated Dependencies

**Before (requirements.txt):**
```
abacusai>=1.4.0
```

**After (requirements.txt):**
```
openai>=1.0.0
```

### 4. Updated Source Files

The following source files were updated to use the new OpenAI client:

| File | Changes |
|------|---------|
| `src/llm_client.py` | **NEW** - OpenAI client wrapper with retry logic |
| `src/pipeline.py` | Uses `LLMClient` instead of `abacusai.ApiClient` |
| `src/cypher_generator.py` | Uses `LLMClient` for Cypher generation |
| `src/answer_generator.py` | Uses `LLMClient` for answer generation |
| `src/evaluator.py` | Uses `LLMClient` for LLM-as-judge evaluation |
| `scripts/compare_generators.py` | Uses `LLMClient` for generator comparison |

### 5. Updated Configuration

**configs/default.yaml:**
```yaml
# OpenAI LLM Configuration
# Supported models: gpt-4, gpt-4-turbo, gpt-4o, gpt-3.5-turbo
llm_model: "gpt-4"
temperature: 0.0
max_tokens: 2000

# OpenAI API Configuration (can also be set via OPENAI_API_KEY env var)
# openai_api_key: null
```

## Migration Steps

If you have an existing installation using Abacus.AI:

### Step 1: Update Dependencies

```bash
pip install -r requirements.txt
```

This will install the `openai` package and remove the `abacusai` dependency.

### Step 2: Set OpenAI API Key

```bash
export OPENAI_API_KEY="your_openai_api_key"
```

Get your API key from https://platform.openai.com/api-keys

### Step 3: Validate Setup

```bash
python validate_setup.py
```

This will verify that all modules import correctly and the OpenAI API is accessible.

### Step 4: Run Pipeline

```bash
python run_pipeline.py --input your_data.csv --outdir runs/test
```

## API Compatibility

The migration maintains backward compatibility. The `LLMClient` class exposes a `chat_llm()` method that matches the previous interface:

**Previous (Abacus.AI):**
```python
response = client.chat_llm(
    messages=[{"role": "user", "content": prompt}],
    llm_name="gpt-4",
    temperature=0.0
)
content = response.content
```

**New (OpenAI via LLMClient):**
```python
response = client.chat_llm(
    messages=[{"role": "user", "content": prompt}],
    llm_name="gpt-4",
    temperature=0.0
)
content = response.content
```

The interface is identical, ensuring minimal code changes throughout the codebase.

## Supported Models

The following OpenAI models are supported:

| Model | Description |
|-------|-------------|
| `gpt-4` | GPT-4 (recommended for best quality) |
| `gpt-4-turbo` | GPT-4 Turbo (faster, cheaper) |
| `gpt-4o` | GPT-4o (multimodal, latest) |
| `gpt-3.5-turbo` | GPT-3.5 Turbo (fastest, cheapest) |

## Error Handling

The new `LLMClient` provides improved error handling:

- **Rate Limits:** Automatic retry with exponential backoff
- **Timeouts:** Automatic retry with configurable timeout
- **Connection Errors:** Automatic retry with backoff
- **Server Errors (5xx):** Automatic retry with backoff
- **Client Errors (4xx):** Immediate failure with descriptive error

## Troubleshooting

### "OPENAI_API_KEY not found"

```bash
export OPENAI_API_KEY="your_openai_api_key"
```

### "Invalid API key"

Verify your API key is correct and active at https://platform.openai.com/api-keys

### "Rate limit exceeded"

The client automatically handles rate limits with exponential backoff. If you're consistently hitting rate limits:
- Reduce batch size
- Use a model with higher rate limits
- Request a rate limit increase from OpenAI

### "Model not found"

Ensure you're using a supported model name (gpt-4, gpt-4-turbo, gpt-4o, gpt-3.5-turbo).

## Files Changed Summary

| File | Status |
|------|--------|
| `src/llm_client.py` | **ADDED** |
| `src/pipeline.py` | MODIFIED |
| `src/cypher_generator.py` | MODIFIED |
| `src/answer_generator.py` | MODIFIED |
| `src/evaluator.py` | MODIFIED |
| `scripts/compare_generators.py` | MODIFIED |
| `configs/default.yaml` | MODIFIED |
| `requirements.txt` | MODIFIED |
| `.env.example` | MODIFIED |
| `validate_setup.py` | MODIFIED |
| `README.md` | MODIFIED |
| `QUICKSTART.md` | MODIFIED |
| `MIGRATION_GUIDE.md` | **ADDED** |

## Rollback

To rollback to Abacus.AI (not recommended):

1. Revert all file changes using git
2. Install abacusai: `pip install abacusai>=1.4.0`
3. Set ABACUS_API_KEY environment variable

---

*Migration completed: February 2026*
