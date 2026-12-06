"""Run in PyCharm from the LLMExpectations project, after download_pit.py."""
import asyncio
import accelerate
import bitsandbytes
from datetime import date
from time import perf_counter

from download_pit import DEFAULT_ROOT
from SurveyLogic.Surveyers.LocalModelSurveyers.PITSurveyer import PITSurveyer


class ConsoleLogger:
    def logDebug(self, message):
        print(message, flush=True)


async def main():
    surveyer = PITSurveyer(DEFAULT_ROOT, ConsoleLogger())
    system = "Answer as a person living in Russia. Use only the supplied information."
    question = ("By what percentage do you expect prices for goods and services in general "
                "in Russia to change over the next 12 months? Use a negative number "
                "for a fall. Reply with one number followed by a percent sign.")
    contexts = ("In my area, grocery prices have been rising quickly.",
                "In my area, grocery prices have stayed roughly the same.")
    try:
        for index, context in enumerate(contexts, 1):
            start = perf_counter()
            try:
                result = await surveyer.askSurvey(system, context + "\n\n" + question,
                                                  f"demo-{index}", date(2014, 4, 1))
            except ValueError as error:
                print(f"demo-{index}: {error}", flush=True)
            else:
                print(result, flush=True)
            print(f"{perf_counter() - start:.2f} s (first call includes loading)")
    finally:
        await surveyer.aclose()


if __name__ == "__main__":
    asyncio.run(main())
