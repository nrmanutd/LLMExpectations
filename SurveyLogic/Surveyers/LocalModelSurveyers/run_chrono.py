"""First local run in PyCharm; requires the existing LocalVintageSurveyer."""
import asyncio
from datetime import date

from SurveyLogic.Surveyers.LocalModelSurveyers.ChronoGPTSurveyer import ChronoGPTSurveyer


class ConsoleLogger:
    def logDebug(self, message):
        print(message, flush=True)


async def main():
    surveyer = ChronoGPTSurveyer(r"C:\Users\user\PycharmProjects\LLMExpectations\LLMModels\chrono", ConsoleLogger())
    try:
        response = await surveyer.askSurvey(
            "Answer as a person living in Russia. Use only the supplied information.",
            "Food prices have risen. Your task: By what percentage do you expect prices for "
            "goods and services in general in Russia to change over the next 12 months? "
            "Give one signed number followed by a percent sign.",
            "test-001", date(2014, 4, 1))
        print(response)
    finally:
        await surveyer.aclose()


if __name__ == "__main__":
    asyncio.run(main())
