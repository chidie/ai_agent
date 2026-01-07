from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain.tools import tool
from langchain.tools import ToolRuntime
from langchain_community.utilities import WikipediaAPIWrapper
from datetime import datetime

search = DuckDuckGoSearchRun()

@tool
def search_tool(query: str, runtime: ToolRuntime) -> str:
    """Search the web for information using DuckDuckGo"""
    writer = runtime.stream_writer
    writer(f"Searching the web for: {query}")
    result = search.run(query)
    writer(f"Search complete for: {query}")
    return result

@tool
def save_to_txt(data: str, filename: str = "result.txt", runtime: ToolRuntime = None):
    """
    Save the given data to a text file with a timestamp.
    Appends to the file if it already exists.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_text = f"----- Search Result ----\nTimestamp: {timestamp}\n\n{data}\n\n"

    if runtime:
        writer = runtime.stream_writer
        writer(f"Saving data to {filename}...")

    with open(filename, 'a', encoding="utf-8") as f:
        f.write(formatted_text)

    if runtime:
        writer(f"Data saved successfully!")

    return f"Data successfully saved to {filename}"


api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=50)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)