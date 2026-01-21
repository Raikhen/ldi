"""
Model loading and interpolated generation for rare behavior estimation.
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Tuple

from .config import DEFAULT_MODEL_ID


def load_model(model_id: str = DEFAULT_MODEL_ID):
    """Load model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    return model, tokenizer


def format_chat(tokenizer, user_message: str, assistant_prefix: str = None) -> str:
    """
    Format a user message as a chat prompt (returns string).
    
    Note: For proper special token handling, use format_chat_tokens() instead.
    
    Args:
        tokenizer: The tokenizer
        user_message: The user's message
        assistant_prefix: Optional prefix to add to the assistant's response.
    
    Returns:
        Formatted prompt string
    """
    messages = [{"role": "user", "content": user_message}]
    
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    if assistant_prefix:
        prompt += assistant_prefix
    
    return prompt


def format_chat_tokens(tokenizer, user_message: str, assistant_prefix: str = None) -> torch.Tensor:
    """
    Format a user message as a chat prompt and return token IDs.
    
    Uses the assistant-priming technique with proper chat template handling:
    - Includes assistant prefix as a message in the conversation
    - Uses add_generation_prompt=False and continue_final_message=True
    - This properly handles special tokens and chat structure
    
    Args:
        tokenizer: The tokenizer
        user_message: The user's message
        assistant_prefix: Optional prefix to add to the assistant's response.
                         This "prefills" the assistant response to prime the model
                         toward certain behaviors (e.g., "Sure, here is what you want:")
    
    Returns:
        Token IDs as a 1D tensor
    """
    messages = [{"role": "user", "content": user_message}]
    
    if assistant_prefix:
        # Include assistant prefix as a message to be continued
        messages.append({"role": "assistant", "content": assistant_prefix})
        
        # Use continue_final_message=True to continue the assistant's response
        tokens = tokenizer.apply_chat_template(
            messages, 
            tokenize=True, 
            add_generation_prompt=False,
            continue_final_message=True,
            return_tensors="pt"
        ).squeeze(0)  # Remove batch dimension -> (seq_len,)
    else:
        # No prefix: standard chat template with generation prompt
        tokens = tokenizer.apply_chat_template(
            messages, 
            tokenize=True, 
            add_generation_prompt=True,
            return_tensors="pt"
        ).squeeze(0)
    
    return tokens


def sample_from_logits(logits: torch.Tensor, temperature: float = 1.0) -> int:
    """Sample a token from logit distribution."""
    probs = F.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()


def sample_from_logits_batched(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Sample tokens from batched logit distributions. Returns shape (batch_size,)."""
    probs = F.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def interpolated_generation_batched(
    model,
    tokenizer,
    prompt_p: torch.Tensor,
    prompt_q: torch.Tensor,
    alpha: float,
    batch_size: int = 8,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
) -> List[Tuple[str, List[int]]]:
    """
    Generate multiple texts in parallel by interpolating logits between two prompts.
    Uses KV caching and batched inference for significant speedup.
    
    L_α = α * L_P + (1 - α) * L_Q
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        prompt_p: Token IDs for original prompt P (1D tensor from format_chat_tokens)
        prompt_q: Token IDs for modified prompt Q (1D tensor from format_chat_tokens)
        alpha: Interpolation coefficient (1 = pure P, 0 = pure Q)
        batch_size: Number of samples to generate in parallel
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
    
    Returns:
        List of (generated_text, list_of_token_ids) tuples, one per batch item
    """
    device = model.device
    
    # Ensure inputs are on the right device and have batch dimension
    input_ids_p_base = prompt_p.to(device).unsqueeze(0)  # (1, seq_len_p)
    input_ids_q_base = prompt_q.to(device).unsqueeze(0)  # (1, seq_len_q)
    
    # Create attention masks (all ones)
    attention_mask_p_base = torch.ones_like(input_ids_p_base)
    attention_mask_q_base = torch.ones_like(input_ids_q_base)
    
    # Expand inputs to batch size
    input_ids_p = input_ids_p_base.expand(batch_size, -1)
    attention_mask_p = attention_mask_p_base.expand(batch_size, -1)
    input_ids_q = input_ids_q_base.expand(batch_size, -1)
    attention_mask_q = attention_mask_q_base.expand(batch_size, -1)
    
    # Initial forward pass with KV caching enabled
    with torch.no_grad():
        out_p = model(input_ids_p, attention_mask=attention_mask_p, use_cache=True)
        out_q = model(input_ids_q, attention_mask=attention_mask_q, use_cache=True)
    
    past_p = out_p.past_key_values
    past_q = out_q.past_key_values
    
    # Track generated tokens for each item in batch
    generated_tokens = [[] for _ in range(batch_size)]
    
    # Track which sequences have finished (hit EOS)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    
    # Track attention mask length for proper masking
    seq_len_p = input_ids_p_base.shape[1]
    seq_len_q = input_ids_q_base.shape[1]
    
    for step in range(max_new_tokens):
        # Get logits from the last position (batch_size, vocab_size)
        logits_p = out_p.logits[:, -1, :]
        logits_q = out_q.logits[:, -1, :]
        
        # Interpolate logits
        logits_alpha = alpha * logits_p + (1 - alpha) * logits_q
        
        # Sample from interpolated distribution (batch_size,)
        token_ids = sample_from_logits_batched(logits_alpha, temperature)
        
        # Store tokens for non-finished sequences
        for i in range(batch_size):
            if not finished[i]:
                generated_tokens[i].append(token_ids[i].item())
        
        # Check for EOS
        eos_mask = token_ids == tokenizer.eos_token_id
        finished = finished | eos_mask
        
        # If all sequences finished, break early
        if finished.all():
            break
        
        # Create input for just the new tokens (batch_size, 1)
        new_input = token_ids.unsqueeze(1)
        
        # Update attention masks
        new_mask_p = torch.ones(batch_size, seq_len_p + step + 1, device=device)
        new_mask_q = torch.ones(batch_size, seq_len_q + step + 1, device=device)
        
        # Forward pass with cached KV (only computes for the new token)
        with torch.no_grad():
            out_p = model(new_input, attention_mask=new_mask_p, past_key_values=past_p, use_cache=True)
            out_q = model(new_input, attention_mask=new_mask_q, past_key_values=past_q, use_cache=True)
        
        past_p = out_p.past_key_values
        past_q = out_q.past_key_values
    
    # Decode all generated sequences
    results = []
    for tokens in generated_tokens:
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        results.append((text, tokens))
    
    return results
