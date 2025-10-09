#!/usr/bin/env python3
"""
Data preprocessing script for GLM-4.5 Air training
Converts various code generation datasets with reasoning traces to LLaMA-Factory format
"""

import json
import os
import random
from pathlib import Path
from typing import List, Dict, Any

def create_reasoning_prompt_template(problem: str, solution_type: str = "code") -> str:
    """Create a prompt template for reasoning-based code generation"""
    
    if solution_type == "math_code":
        return f"""Solve this mathematical problem step by step and provide the code implementation.

Problem: {problem}

Please follow this format:
1. **Understanding**: Explain what the problem is asking
2. **Approach**: Describe your solution strategy  
3. **Step-by-step reasoning**: Work through the problem logically
4. **Code implementation**: Provide the final code solution
5. **Verification**: Explain why your solution is correct"""

    elif solution_type == "algorithm":
        return f"""Implement a solution for this programming problem with detailed reasoning.

Problem: {problem}

Please provide:
1. **Problem analysis**: Break down the requirements
2. **Algorithm design**: Explain your approach and complexity
3. **Implementation reasoning**: Walk through your code logic
4. **Code solution**: Provide the complete implementation
5. **Test cases**: Consider edge cases and examples"""
    
    else:  # general code
        return f"""Generate code to solve this problem with step-by-step reasoning.

Problem: {problem}

Format your response as:
<|thinking|>
[Your reasoning process, problem analysis, and solution approach]
</|thinking|>

[Your final code implementation with explanation]"""

def process_mathqa_data(input_file: str, output_file: str, max_samples: int = 10000):
    """Process MathQA dataset for code generation with reasoning"""
    
    print(f"Processing MathQA data from {input_file}")
    
    processed_data = []
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        for i, item in enumerate(data[:max_samples]):
            if 'question' in item and 'rationale' in item:
                # Create instruction for code generation
                instruction = create_reasoning_prompt_template(item['question'], "math_code")
                
                # Format the response with reasoning and code
                reasoning = item.get('rationale', '').strip()
                
                # Generate code solution based on the problem
                code_solution = generate_math_code_solution(item['question'], reasoning)
                
                response = f"""<|thinking|>
{reasoning}

Let me implement this step by step:
1. Parse the problem requirements
2. Identify the mathematical operations needed
3. Implement the calculation logic
4. Return the result
</|thinking|>

{code_solution}"""

                processed_item = {
                    "instruction": instruction,
                    "input": "",
                    "output": response,
                    "history": []
                }
                
                processed_data.append(processed_item)
                
        print(f"Processed {len(processed_data)} MathQA samples")
        
    except Exception as e:
        print(f"Error processing MathQA data: {e}")
        return
    
    # Save processed data
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(processed_data, f, indent=2, ensure_ascii=False)

def process_humaneval_data(input_file: str, output_file: str):
    """Process HumanEval dataset with reasoning traces"""
    
    print(f"Processing HumanEval data from {input_file}")
    
    processed_data = []
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        for item in data:
            if 'prompt' in item and 'canonical_solution' in item:
                # Extract function signature and docstring
                prompt = item['prompt'].strip()
                solution = item['canonical_solution'].strip()
                
                # Create reasoning-based instruction
                instruction = create_reasoning_prompt_template(prompt, "algorithm")
                
                # Generate reasoning trace for the solution
                reasoning = generate_algorithm_reasoning(prompt, solution)
                
                response = f"""<|thinking|>
{reasoning}
</|thinking|>

{solution}

This implementation handles the requirements by:
1. Following the function signature specified
2. Implementing the logic as described in the docstring
3. Ensuring correct return values for all test cases"""

                processed_item = {
                    "instruction": instruction,
                    "input": "",
                    "output": response,
                    "history": []
                }
                
                processed_data.append(processed_item)
                
        print(f"Processed {len(processed_data)} HumanEval samples")
        
    except Exception as e:
        print(f"Error processing HumanEval data: {e}")
        return
    
    # Save processed data
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(processed_data, f, indent=2, ensure_ascii=False)

def generate_math_code_solution(question: str, rationale: str) -> str:
    """Generate a code solution for math problems"""
    
    # Simple code generation based on problem patterns
    if "compound interest" in question.lower():
        return """def compound_interest(principal, rate, time, n=1):
    \"\"\"
    Calculate compound interest
    A = P(1 + r/n)^(nt)
    \"\"\"
    amount = principal * (1 + rate/n) ** (n * time)
    interest = amount - principal
    return interest

# Example usage
principal = 1000
rate = 0.05  # 5%
time = 3
result = compound_interest(principal, rate, time)
print(f"Compound interest: ${result:.2f}")"""
    
    elif "percentage" in question.lower():
        return """def calculate_percentage(part, whole):
    \"\"\"Calculate percentage of part from whole\"\"\"
    if whole == 0:
        return 0
    return (part / whole) * 100

def find_percentage_value(percentage, whole):
    \"\"\"Find the value that represents given percentage of whole\"\"\"
    return (percentage / 100) * whole

# Example usage based on the problem
result = calculate_percentage(25, 100)
print(f"Percentage: {result}%")"""
    
    else:
        return """def solve_problem(inputs):
    \"\"\"
    Generic solution structure for mathematical problems
    Adjust the logic based on specific requirements
    \"\"\"
    # Parse inputs and identify operations needed
    # Implement step-by-step calculation
    # Return the final result
    
    result = 0  # Replace with actual calculation
    return result

# Apply the solution
answer = solve_problem(inputs)
print(f"Answer: {answer}")"""

def generate_algorithm_reasoning(prompt: str, solution: str) -> str:
    """Generate reasoning trace for algorithm implementation"""
    
    reasoning = f"""Let me analyze this problem step by step:

1. **Understanding the requirements**: 
   Looking at the function signature and docstring, I need to implement logic that:
   {prompt.split('"""')[1].split('"""')[0].strip() if '"""' in prompt else "processes the given input correctly"}

2. **Algorithm approach**:
   - Parse the input parameters
   - Implement the core logic as specified
   - Handle edge cases appropriately
   - Return the expected output format

3. **Implementation strategy**:
   Based on the problem requirements, I'll use a straightforward approach that:
   - Follows the function specification exactly
   - Implements efficient logic for the given constraints
   - Ensures correctness for all test cases

4. **Code reasoning**:
   The solution implements the required functionality by processing inputs according to the problem specification."""
   
    return reasoning

def combine_datasets(dataset_files: List[str], output_file: str, max_total: int = 50000):
    """Combine multiple processed datasets into a single training file"""
    
    print("Combining datasets...")
    combined_data = []
    
    for file_path in dataset_files:
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    combined_data.extend(data)
                    print(f"Added {len(data)} samples from {file_path}")
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
    
    # Shuffle the combined data
    random.shuffle(combined_data)
    
    # Limit to max_total samples
    if len(combined_data) > max_total:
        combined_data = combined_data[:max_total]
    
    print(f"Combined dataset contains {len(combined_data)} samples")
    
    # Save combined dataset
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(combined_data, f, indent=2, ensure_ascii=False)
    
    print(f"Combined dataset saved to {output_file}")

def main():
    """Main preprocessing pipeline"""
    
    # Set up paths
    raw_data_dir = Path("/workspaces/lineage_finetuning/data/raw")
    processed_data_dir = Path("/workspaces/lineage_finetuning/data/processed")
    processed_data_dir.mkdir(exist_ok=True)
    
    print("=== GLM-4.5 Air Dataset Preprocessing ===")
    
    # Process individual datasets
    datasets_to_process = [
        {
            "input": raw_data_dir / "mathqa_code.json",
            "output": processed_data_dir / "math_code_reasoning.json",
            "processor": process_mathqa_data
        },
        {
            "input": raw_data_dir / "humaneval_reasoning.json", 
            "output": processed_data_dir / "humaneval_reasoning.json",
            "processor": process_humaneval_data
        }
    ]
    
    processed_files = []
    
    for dataset in datasets_to_process:
        if dataset["input"].exists():
            dataset["processor"](str(dataset["input"]), str(dataset["output"]))
            processed_files.append(str(dataset["output"]))
        else:
            print(f"Warning: {dataset['input']} not found, skipping...")
    
    # Combine all processed datasets
    if processed_files:
        combine_datasets(
            processed_files,
            str(processed_data_dir / "custom_code_reasoning.json"),
            max_total=50000
        )
    
    print("Dataset preprocessing completed!")
    print(f"Final training dataset: {processed_data_dir / 'custom_code_reasoning.json'}")

if __name__ == "__main__":
    main()