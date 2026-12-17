"""
Example script for loading and inspecting Qwen-2.5 coding dataset samples.
"""
from src.utils import get_model_family, dataset_stats


def main() -> None:
    model_name = "Qwen/Qwen2.5-Coder-7B-Instruct"
    family = get_model_family(model_name)
    print(f"Model: {model_name}")
    print(f"Detected family: {family}")

    # Sample dataset records formatted for code instruction fine-tuning
    dataset_samples = [
        {
            "instruction": "Write a Python function to compute Fibonacci numbers using dynamic programming.",
            "response": "def fibonacci(n: int) -> int:\n    if n <= 0:\n        return 0\n    elif n == 1:\n        return 1\n    dp = [0] * (n + 1)\n    dp[1] = 1\n    for i in range(2, n + 1):\n        dp[i] = dp[i - 1] + dp[i - 2]\n    return dp[n]",
            "language": "python"
        },
        {
            "instruction": "Write a SQL query to find the top 5 highest-paid employees per department.",
            "response": "SELECT department_id, employee_id, salary\nFROM (\n    SELECT department_id, employee_id, salary,\n           DENSE_RANK() OVER (PARTITION BY department_id ORDER BY salary DESC) as rk\n    FROM employees\n) t\nWHERE rk <= 5;",
            "language": "sql"
        }
    ]

    print(f"\nLoaded {len(dataset_samples)} sample records.")
    for idx, sample in enumerate(dataset_samples, 1):
        print(f"\n--- Sample {idx} [{sample['language']}] ---")
        print(f"Instruction: {sample['instruction']}")
        print(f"Response:\n{sample['response']}")

    text_data = [{"text": f"{s['instruction']}\n{s['response']}"} for s in dataset_samples]
    stats = dataset_stats(text_data)
    print("\nDataset summary statistics:")
    print(stats)


if __name__ == "__main__":
    main()
