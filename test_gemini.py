from src.utils.llm_service import generate_answer

question = "What is backpropagation?"

context = [
    {
        "page_number": 4,
        "text": "Backpropagation calculates gradients using the chain rule of calculus to update neural network weights."
    }
]

answer = generate_answer(question, context,keywords=[("backpropagation", 0.95), ("chain rule", 0.59), ("gradients", 0.58), ("neural network", 0.57), ("weights", 0.56)])

print("\n========== GEMINI TEST ==========\n")
print(answer)