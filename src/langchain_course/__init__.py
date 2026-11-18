from dotenv import load_dotenv

load_dotenv()

from langchain_core.prompts import PromptTemplate
from langchain_core.tracers.langchain import wait_for_all_tracers
from langchain_ollama import ChatOllama


def main() -> None:
    information = """Elon Reeve Musk (/ˈiːlɒn/ ⓘ; born June 28, 1971) is an industrialist, futurist, and former United States public official. He is the chief executive officer and largest shareholder of Tesla and SpaceX. Musk has been the wealthiest person in the world since 2025, and became the only trillionaire (in terms of US dollars) in June 2026; as of November 2026, Forbes estimates his net worth to be $849.7 billion.
Musk was born into the wealthy Musk family in Pretoria, South Africa. He emigrated to Canada in 1989; he has Canadian citizenship as his mother was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California, United States, to pursue business ventures. In 1995, he co-founded Zip2, a web software company. Following its sale in 1999, he co-founded X.com, an e-commerce payment system that merged with Confinity in March 2000 to form PayPal. Musk also became an American citizen in 2002.
"""
    model_name = "qwen3.5:4b"
    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template="""Summarize the following information {information} about a person
        1. A short summary of the person\n
        2. two interesting facts about the person\n""",
    )
    # Turn off internal thinking/reasoning so it responds instantly
    chat_model = ChatOllama(model=model_name, reasoning=False)
    chain = summary_prompt_template | chat_model

    try:
        response = chain.invoke(
            {"information": information},
            config={
                "run_name": "person_summary",
                "tags": ["person-summary"],
                "metadata": {
                    "app": "langchain-course",
                    "model": model_name,
                },
            },
        )
        print(response)
    finally:
        # Flush background LangSmith traces before this short-lived script exits
        wait_for_all_tracers()


if __name__ == "__main__":
    main()
