from config import (
	DEFAULT_INPUT_COST_PER_1M,
	DEFAULT_OUTPUT_COST_PER_1M,
	RETRIEVAL_COST_PER_CALL_USD,
)


MODEL_PRICING_USD_PER_1M = {
	"llama-3.1-8b-instant": {
		"input": DEFAULT_INPUT_COST_PER_1M,
		"output": DEFAULT_OUTPUT_COST_PER_1M,
	},
	"llama-3.3-70b-versatile": {
		"input": DEFAULT_INPUT_COST_PER_1M,
		"output": DEFAULT_OUTPUT_COST_PER_1M,
	},
}


def get_model_pricing(model_name):
	return MODEL_PRICING_USD_PER_1M.get(
		model_name,
		{
			"input": DEFAULT_INPUT_COST_PER_1M,
			"output": DEFAULT_OUTPUT_COST_PER_1M,
		},
	)


def compute_query_cost(model_name, usage, retrieval_calls=0):
	pricing = get_model_pricing(model_name)

	prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
	completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
	total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))

	input_cost = (prompt_tokens / 1_000_000) * pricing["input"]
	output_cost = (completion_tokens / 1_000_000) * pricing["output"]
	retrieval_cost = retrieval_calls * RETRIEVAL_COST_PER_CALL_USD
	total_cost = input_cost + output_cost + retrieval_cost

	return {
		"model": model_name,
		"prompt_tokens": prompt_tokens,
		"completion_tokens": completion_tokens,
		"total_tokens": total_tokens,
		"input_cost_usd": round(input_cost, 6),
		"output_cost_usd": round(output_cost, 6),
		"retrieval_cost_usd": round(retrieval_cost, 6),
		"estimated_cost_usd": round(total_cost, 6),
	}
