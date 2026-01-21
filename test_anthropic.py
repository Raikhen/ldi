"""
Simple test script to verify Anthropic API connection and model availability.
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

try:
    import anthropic
except ImportError:
    print("ERROR: anthropic package not installed. Run: pip install anthropic")
    exit(1)

# Check API key
api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    print("ERROR: ANTHROPIC_API_KEY not found in environment variables")
    print("Set it with: export ANTHROPIC_API_KEY='your-key-here'")
    exit(1)

print(f"API key found: {api_key[:10]}...{api_key[-4:]}")

# Initialize client
client = anthropic.Anthropic(api_key=api_key)

# Test with different model names
models_to_try = [
    "claude-3-5-haiku-20241022",
    "claude-3-haiku-20240307",
    "claude-sonnet-4-20250514",
    "claude-haiku-4-5",
]

print("\nTesting API connection with different models...\n")

for model in models_to_try:
    try:
        response = client.messages.create(
            model=model,
            max_tokens=20,
            messages=[{"role": "user", "content": "Say 'hello' and nothing else."}]
        )
        result = response.content[0].text
        print(f"✓ {model}: SUCCESS - Response: '{result}'")
    except anthropic.NotFoundError as e:
        print(f"✗ {model}: NOT FOUND - Model doesn't exist")
    except anthropic.AuthenticationError as e:
        print(f"✗ {model}: AUTH ERROR - Invalid API key")
        break
    except Exception as e:
        print(f"✗ {model}: ERROR - {type(e).__name__}: {e}")

print("\nDone!")
