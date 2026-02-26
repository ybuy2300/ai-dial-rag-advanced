from task._constants import API_KEY
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from pydantic import SecretStr
from task.embeddings.text_processor import TextProcessor, SearchMode


from pathlib import Path


SYSTEM_PROMPT = """You are a RAG-powered assistant that assists users with their questions about microwave usage.
            
## Structure of User message:
`RAG CONTEXT` - Retrieved documents relevant to the query.
`USER QUESTION` - The user's actual question.

## Instructions:
- Use information from `RAG CONTEXT` as context when answering the `USER QUESTION`.
- Cite specific sources when using information from the context.
- Answer ONLY based on conversation history and RAG context.
- If no relevant information exists in `RAG CONTEXT` or conversation history, state that you cannot answer the question.
"""

USER_PROMPT = """##RAG CONTEXT:
{context}


##USER QUESTION: 
{query}"""


embeddings_client = OpenAIEmbeddings(
            model='text-embedding-3-small',
            openai_api_key=SecretStr(API_KEY),
            dimensions=1536
)
completion_client = ChatOpenAI(
            temperature=0.0,
            model='gpt-4o',
            openai_api_key=SecretStr(API_KEY)
)

text_processor = TextProcessor(
    embeddings_client=embeddings_client,
    db_config={
        'host': 'localhost',
        'port': 5433,
        'database': 'vectordb',
        'user': 'postgres',
        'password': 'postgres'
    }
)


def main():
    print("🎯 Microwave RAG Assistant")
    print("="*100)

    load_context = input("\nLoad context to VectorDB (y/n)? > ").strip()
    if load_context.lower().strip() in ['y', 'yes']:
        image_path = Path(__file__).parent / "embeddings/microwave_manual.txt"
        text_processor.process_text_file(str(image_path), chunk_size=150, overlap=40, dimensions=1536)
        print("="*100)

    conversation = [
        SystemMessage(content=SYSTEM_PROMPT),        
    ]

    while True:
        user_request = input("\n➡️ ").strip()

        if user_request.lower().strip() in ['quit', 'exit']:
            print("👋 Goodbye")
            break

        # Step 1: Retrieval
        print(f"{'=' * 100}\n🔍 STEP 1: RETRIEVAL\n{'-' * 100}")
        context = text_processor.search(search_mode=SearchMode.COSINE_DISTANCE, user_request=user_request, top_k=5, score_threshold=0.5, dimensions=1536)


        # Step 2: Augmentation
        print(f"\n{'=' * 100}\n🔗 STEP 2: AUGMENTATION\n{'-' * 100}")
        augmented_prompt = USER_PROMPT.format(
            context="\n\n".join(context),
            query=user_request
        )

        conversation.append(HumanMessage(content=augmented_prompt))

        print(f"Prompt:\n{augmented_prompt}")


        # Step 3: Generation
        print(f"\n{'=' * 100}\n🤖 STEP 3: GENERATION\n{'-' * 100}")
        ai_message = completion_client.invoke(input=conversation)
        conversation.append(AIMessage(content=ai_message.content))

        print(f"✅ RESPONSE:\n{ai_message.content}")
        print("=" * 100)

# TODO:
#  PAY ATTENTION THAT YOU NEED TO RUN Postgres DB ON THE 5433 WITH PGVECTOR EXTENSION!
#  RUN docker-compose.yml
#  Optional: Try to change `dimensions` parameter and check what impact it will have on the `score` while searching.
#            (You need to change it in the `init.sql` and on the chunk generations + retrieval step)

# APPLICATION ENTRY POINT
main()