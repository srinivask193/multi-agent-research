# ============================================
# Project 3 - Multi-Agent Research Assistant
# ============================================

from crewai import Agent, Task, Crew, Process, LLM
from dotenv import load_dotenv
import os

# Set API keys
load_dotenv()
groq_llm = LLM(
    model="groq/llama-3.3-70b-versatile",
    api_key=os.environ.get("GROQ_API_KEY")
)

# Step 1 - Create Agents

# Agent 1 - Researcher
researcher = Agent(
    role="Research Specialist",
    goal="Research and gather comprehensive information about the given topic",
    backstory="""You are an expert researcher with years of experience
    in gathering accurate and relevant information from various sources.
    You always provide well-researched, factual information.""",
    verbose=True,
    allow_delegation=False,
    llm=groq_llm
)

# Agent 2 - Writer
writer = Agent(
    role="Content Writer",
    goal="Write clear and comprehensive research reports",
    backstory="""You are a professional content writer who specializes
    in creating well-structured research reports.
    You take research findings and turn them into clear readable content.""",
    verbose=True,
    allow_delegation=False,
    llm=groq_llm
)

# Agent 3 - Reviewer
reviewer = Agent(
    role="Quality Reviewer",
    goal="Review and improve research reports for accuracy and clarity",
    backstory="""You are a senior editor who reviews research reports
    for quality, accuracy, and completeness.
    You provide constructive feedback and improve the final output.""",
    verbose=True,
    allow_delegation=False,
    llm=groq_llm
)

# Step 2 - Create Tasks

def create_research_tasks(topic):

    # Task 1 - Research
    research_task = Task(
        description=f"""
        Research the following topic thoroughly: {topic}
        
        Gather information about:
        1. What it is and definition
        2. Why it is important
        3. Current trends and developments
        4. Real world applications
        5. Future prospects
        
        Provide comprehensive research findings!
        """,
        agent=researcher,
        expected_output="Detailed research findings with key points"
    )

    # Task 2 - Write Report
    writing_task = Task(
        description=f"""
        Using the research findings, write a comprehensive report about: {topic}
        
        Structure the report as:
        1. Executive Summary
        2. Introduction
        3. Key Findings
        4. Applications
        5. Future Outlook
        6. Conclusion
        
        Make it clear and professional!
        """,
        agent=writer,
        expected_output="Well structured research report"
    )

    # Task 3 - Review
    review_task = Task(
        description=f"""
        Review the research report about: {topic}
        
        Check for:
        1. Accuracy of information
        2. Clarity and readability
        3. Completeness
        4. Professional tone
        5. Logical flow
        
        Provide improved final version!
        """,
        agent=reviewer,
        expected_output="Reviewed and improved final report"
    )

    return [research_task, writing_task, review_task]

# Step 3 - Create Crew and Run
def research_topic(topic):
    print(f"\n{'='*50}")
    print(f"Researching: {topic}")
    print(f"{'='*50}\n")

    tasks = create_research_tasks(topic)

    crew = Crew(
        agents=[researcher, writer, reviewer],
        tasks=tasks,
        process=Process.sequential,
        verbose=True
    )

    result = crew.kickoff()
    return result

# Step 4 - Main
def main():
    print("=" * 50)
    print("  Multi-Agent Research Assistant")
    print("=" * 50)
    print("Type 'quit' to exit\n")

    while True:
        topic = input("\nEnter research topic: ").strip()

        if topic.lower() == "quit":
            print("Goodbye! 👋")
            break
        elif topic == "":
            print("Please enter a topic!")
        else:
            result = research_topic(topic)
            print(f"\n{'='*50}")
            print("FINAL RESEARCH REPORT:")
            print(f"{'='*50}")
            print(result)

if __name__ == "__main__":
    main()