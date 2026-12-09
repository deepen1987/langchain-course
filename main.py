from dotenv import load_dotenv
import os
load_dotenv()

def main():
    print("Hello from langchain-course with function calling")
    print(os.environ["LANGSMITH_PROJECT"])


if __name__ == "__main__":
    main()
