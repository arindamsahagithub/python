import argparse
import os
import sys
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.messages import SystemMessage, HumanMessage

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError(
        "OPENAI_API_KEY is not set. Please add it to a .env file or export it in your environment."
    )

parser = argparse.ArgumentParser(description="Ask OpenAI a prompt and print the response.")
parser.add_argument("prompt", nargs="?", help="The user prompt to send to the model.")
args = parser.parse_args()

if args.prompt:
    prompt = args.prompt.strip()
elif sys.stdin.isatty():
    prompt = input("Enter your prompt: ").strip()
else:
    raise SystemExit("No prompt provided. Use a command-line argument or run interactively.")

if not prompt:
    raise SystemExit("Prompt is empty. Exiting.")

model = ChatOpenAI(
    model="gpt-4.1-2025-04-14",
    openai_api_key=api_key,
    temperature=0.7,
)

chat_history = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=prompt),
]

response = model.invoke(chat_history)
print("\nAI response:")
print(response.content)
