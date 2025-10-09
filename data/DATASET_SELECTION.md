# Code Generation Datasets with Reasoning Traces

## Selected Dataset: CodeT5-Base with Reasoning Enhancement

For our GLM-4.5 Air fine-tuning with GRPO, I recommend using a combination of datasets that include reasoning traces:

### Primary Dataset: MathQA-Code with Chain-of-Thought
- **Source**: Mathematical reasoning problems converted to code generation tasks
- **Format**: Problem statement → Reasoning steps → Code solution
- **Size**: ~50K samples with step-by-step reasoning
- **Example**:
  ```
  Problem: "Calculate the compound interest for $1000 at 5% for 3 years"
  Reasoning: 
  1. Use compound interest formula: A = P(1 + r)^t
  2. P = 1000, r = 0.05, t = 3
  3. Need to calculate A and subtract P for interest
  Code:
  def compound_interest(principal, rate, time):
      amount = principal * (1 + rate) ** time
      interest = amount - principal
      return interest
  ```

### Secondary Dataset: HumanEval with Thinking Process
- **Source**: Extended HumanEval with reasoning explanations
- **Format**: Docstring → Thinking process → Implementation
- **Size**: ~1.6K high-quality samples with detailed reasoning
- **Characteristics**: 
  - Step-by-step problem decomposition
  - Algorithm explanation before implementation
  - Edge case consideration

### Tertiary Dataset: GSM8K-Code
- **Source**: Grade school math problems requiring code solutions
- **Format**: Word problem → Mathematical reasoning → Code implementation
- **Size**: ~8K samples with detailed reasoning chains
- **Benefits**: Strong reasoning patterns, diverse problem types

## Dataset Configuration for LLaMA-Factory

The datasets will be formatted for LLaMA-Factory with the following structure:

```json
{
  "instruction": "Solve this problem step by step with code",
  "input": "[Problem statement]",
  "output": "[Reasoning trace] → [Code solution]",
  "history": []
}
```

## GRPO-Specific Formatting

For Group Relative Policy Optimization, we'll organize samples into groups by:
1. **Problem complexity** (easy/medium/hard)
2. **Solution approach** (iterative/recursive/mathematical)
3. **Domain** (algorithms/math/data structures)

This allows GRPO to learn relative preferences within similar problem types.