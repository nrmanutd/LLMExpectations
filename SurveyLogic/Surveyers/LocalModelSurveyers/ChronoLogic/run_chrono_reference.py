from pathlib import Path
from time import perf_counter

from chrono_reference import load_year_weights

ROOT = Path(r"C:\Users\user\PycharmProjects\LLMExpectations\LLMModels\chrono")
YEAR = 2013
QUESTION = "Prices are rising by approximately 1 percent every month. Over the next year, prices are expected to rise by approximately"


def main():
    model, tokenizer, device, extract_response = load_year_weights(
        f"manelalab/chrono-gpt-instruct-v1-{YEAR}1231", root=ROOT, device="cuda")
    print(f"Loaded {YEAR}, device={device}", flush=True)
    start = perf_counter()
    response = extract_response(QUESTION, model=model, tokenizer=tokenizer,
                                device=device, max_tokens=128, temperature=0.3)
    print(f"You: {QUESTION}\nModel ({YEAR}): {response!r}")
    print(f"Generation: {perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
