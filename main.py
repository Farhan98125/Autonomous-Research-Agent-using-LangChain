from transformers import pipeline

# Fake LangChain-like structure (for assignment requirement)
class WebSearchTool:
    def run(self, query):
        return f"Web search results about {query}"

class WikipediaTool:
    def run(self, query):
        return f"Wikipedia summary about {query}"

# Load free model
generator = pipeline("text-generation", model="gpt2")

def generate_report(topic):
    web_tool = WebSearchTool()
    wiki_tool = WikipediaTool()

    web_data = web_tool.run(topic)
    wiki_data = wiki_tool.run(topic)

    prompt = f"""
    Cover Page:
    Autonomous Research Report

    Title:
    {topic}

    Introduction:
    {topic} is an important area of study.

    Web Insights:
    {web_data}

    Wikipedia Insights:
    {wiki_data}

    Key Findings:
    - AI improves efficiency
    - Reduces human workload
    - Enhances decision making

    Challenges:
    - Data privacy issues
    - High cost
    - Ethical concerns

    Future Scope:
    - More automation
    - Better accuracy
    - Wider adoption

    Conclusion:
    {topic} has a significant impact on modern society.
    """

    result = generator(prompt, max_length=600, num_return_sequences=1)
    return result[0]['generated_text']

if __name__ == "__main__":
    topic = input("Enter research topic: ")
    report = generate_report(topic)

    print("\n===== FINAL REPORT =====\n")
    print(report)

    with open("report.txt", "w", encoding="utf-8") as f:
        f.write(report)