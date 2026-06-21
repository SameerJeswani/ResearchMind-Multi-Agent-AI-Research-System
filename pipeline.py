from agents import build_reader_agent, writer_chain, critic_chain
from tools import web_search


def run_research_pipeline(topic: str) -> dict:

    state = {}

    # Step 1 - Search
    print("\n" + "=" * 50)
    print("Step 1 - Search Agent is working...")
    print("=" * 50)

    state["search_results"] = web_search.invoke(
        {"query": f"Find recent, reliable and detailed information about: {topic}"}
    )

    print("\nSearch Results:\n")
    print(state["search_results"])

    # Step 2 - Reader Agent
    print("\n" + "=" * 50)
    print("Step 2 - Reader Agent is scraping top resources...")
    print("=" * 50)

    reader_agent = build_reader_agent()

    try:
        reader_result = reader_agent.invoke({
            "messages": [(
                "user",
                f"""
From the search results below, identify the most relevant URL.

Use the scrape_url tool to read that URL and return:
1. Main topic
2. Important facts
3. Key statistics
4. Important conclusions

Search Results:
{state['search_results'][:1000]}
"""
            )]
        })

        content = reader_result["messages"][-1].content

        if isinstance(content, list):
            state["scraped_content"] = "\n".join(
                item.get("text", "")
                for item in content
                if isinstance(item, dict)
            )
        else:
            state["scraped_content"] = str(content)

    except Exception as e:
        print(f"\nReader Agent Error: {e}")
        state["scraped_content"] = "Unable to scrape detailed content."

    print("\nScraped Content:\n")
    print(state["scraped_content"])

    # Step 3 - Writer
    print("\n" + "=" * 50)
    print("Step 3 - Writer is drafting the report...")
    print("=" * 50)

    research_combined = (
        f"SEARCH RESULTS:\n{state['search_results'][:2000]}\n\n"
        f"DETAILED SCRAPED CONTENT:\n{state['scraped_content'][:2000]}"
    )

    try:
        state["report"] = writer_chain.invoke({
            "topic": topic,
            "research": research_combined
        })

    except Exception as e:
        print(f"\nWriter Error: {e}")
        state["report"] = "Failed to generate report."

    print("\nFinal Report:\n")
    print(state["report"])

    # Step 4 - Critic
    print("\n" + "=" * 50)
    print("Step 4 - Critic is reviewing the report...")
    print("=" * 50)

    try:
        state["feedback"] = critic_chain.invoke({
            "report": state["report"]
        })

    except Exception as e:
        print(f"\nCritic Error: {e}")
        state["feedback"] = "Failed to generate feedback."

    print("\nCritic Feedback:\n")
    print(state["feedback"])

    return state


if __name__ == "__main__":
    topic = input("\nEnter a research topic: ")
    run_research_pipeline(topic)